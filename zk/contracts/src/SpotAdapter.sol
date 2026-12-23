// SPDX-License-Identifier: MIT
pragma solidity 0.8.28;

import {IProofAdapter} from "./erc8535/IProofAdapter.sol";
import {F, SHAPE, M33, M48, M16, M15, M49, K8} from "./F.sol";
import {Sh, Shape, BadProof, Unsupported} from "./Shape.sol";
import {ISpotAlgebra} from "./ISpotAlgebra.sol";

// Fixed memory of the adapter, above the shape
uint256 constant IM = 0x5fe0;                                             // length of the shape's image
uint256 constant CT = 0x6000;                                             // coefficients for a block of 32 cells: for every word of 8 cells and every coordinate, those of the odd and of the even cells
uint256 constant MK = 0x6400;                                             // which bytes of the block's 4 words belong to the column
uint256 constant NW = 0x6480;                                             // words of the block in use
uint256 constant BAD = 0x64a0;                                            // bit 32 of a lane: some number was not below p
uint256 constant TP = 0x64c0;                                             // next byte of the proof (calldata offset)
uint256 constant TL = 0x64e0;                                             // bytes that wait in the transcript
uint256 constant TS = 0x6500;                                             // transcript: state, then the waiting bytes
uint256 constant ME = 0x6840;                                             // 32 low bits of every lane
uint256 constant CC = 0x6860;                                             // 2^32 - p in every lane
uint256 constant CP = 0x6880;                                             // 2^24 - 1 in every 32 bits
uint256 constant BP = 0x68a0;                                             // top bit of some 32 bits: the same as BAD, for cells that were checked eight at a time
uint256 constant GB = 0x68c0;                                             // roots of unity: 24 of them, bit b of a position stands for the one of order 2^(b + 1)
uint256 constant RT = 0x6bc0;                                             // and products of them for 6 bits at a time: 3 x 64 + 4 words
uint256 constant X2 = 0x8480;                                             // two words of `_merkle2`
uint256 constant HEAP = 0x84c0;

/// @title SpotAdapter
/// @notice ERC-8535 adapter for spot-check proofs of integer language models: "the model behind this key, given the keys and values committed
/// for the earlier tokens, maps this token to that next token". `target` is a `SpotAlgebra`.
/// @dev `proof` = key || rotary row and its path || statement || native proof.
///   key: the model's public integers (4 bytes each) || root of the weight commitment || root of the rotary table; `vkHash` = keccak256(key)
///   statement: request commitment (32) || positions || opening number || position || token || is the next token an output? (4 bytes each);
///   the one commitment of the check is keccak256(statement), the one output the next token, 4 bytes, big-endian
/// Nothing is stored, no precompile is used. Steps and names follow PROTOCOL.md; the arithmetic of the claims is in `SpotAlgebra`.
contract SpotAdapter is IProofAdapter {
    uint256 private constant P = 0x7f000001;

    struct V {
        uint256 w; uint256 wn;                                            // words for the arithmetic, next free one
        uint256 ca; uint256 cb;                                           // the running claim is ca (public value of the batch + mask sum) + cb
        uint256 stmt; uint256 key; uint256 rot; uint256 msgs; uint256 trip;          // calldata: statement, key, rotary row, masked messages, messages about products of pads
        uint256 nd; uint256 lcD; uint256 kD;                              // request matrix: data rows, log2 of its row length, rounds over its rows
        uint256 er; uint256 erD;                                          // canonical weights of the main rows, of the request's rows
        uint256 xw; uint256 nw; uint256 yw;                               // opened weight positions: points, how many, sum of their values times powers of tau
        uint256 zeta; uint256 sm; uint256 tau; uint256 tauN;              // row masks; batching challenge, its power before the first weight position
        uint256 pt; uint256 np;                                           // final point
        uint256 sets; uint256 ns;                                         // positions opened at every level: 5 words each
        uint256 vv;                                                       // value of the last vector
    }

    function proofSystem() external pure returns (bytes32) { return keccak256("spot-check/koalabear4-keccak/1"); }

    function verify(address target, bytes32 vkHash, uint32 outputSize, bytes32[] calldata commitments, bytes calldata outputs, bytes calldata proof) external view returns (bool) {
        if (commitments.length != 1 || outputSize != 4 || outputs.length != 4) return false;
        return _verify(target, vkHash, commitments[0], uint32(bytes4(outputs)), proof);
    }

    function _verify(address target, bytes32 vkHash, bytes32 commitment, uint256 next, bytes calldata proof) private view returns (bool) {
        unchecked {
            uint256 o;
            assembly ("memory-safe") { o := proof.offset }
            uint256 nk = 4 * Shape.count(_u32(o + 4)) + 64;               // length of the key
            if (proof.length < nk + 308 || keccak256(proof[:nk]) != vkHash) return false;
            _shape(target, o, nk - 64);
            _constants();
            V memory v;
            Sh memory s;
            assembly ("memory-safe") { s := SHAPE }
            (v.key, v.rot) = (o, o + nk);
            v.stmt = o + nk + 256 + 32 * s.lT;
            if (proof.length < v.stmt - o + 52 || keccak256(proof[v.stmt - o:v.stmt - o + 52]) != commitment || !_statement(v, s, next)) return false;
            if (!_rotary(v, s, _word(o + nk - 32))) return false;
            _open(v, s, next, nk);
            if (!_pow(s.ga)) return false;
            _script(v, s);
            uint256 rA = v.stmt + 52;
            uint256 rA2 = _at(TP);
            _absorb(32);
            if (!_pow(s.gs) || !_weights(v, s, _word(o + nk - 64))) return false;
            _batch(v, s);
            if (!_levels(v, s, _word(rA), _word(rA2))) return false;
            if (_at(TP) != o + proof.length) return false;
            return _final(v, s, target);
        }
    }

    // ---------------------------------------------------------------- small things

    function _word(uint256 p) private pure returns (uint256 x) { assembly ("memory-safe") { x := calldataload(p) } }
    function _u32(uint256 p) private pure returns (uint256 x) { assembly ("memory-safe") { x := shr(224, calldataload(p)) } }
    function _at(uint256 p) private pure returns (uint256 x) { assembly ("memory-safe") { x := mload(p) } }

    /// @dev extension element at calldata p
    function _get(uint256 p) private pure returns (uint256 x) {
        assembly ("memory-safe") {
            x := calldataload(p)
            x := or(shr(192, x), and(x, 0x0000000000000000ffffffffffffffff00000000000000000000000000000000))
            x := or(and(shr(32, x), 0x00000000000000000000000000ffffffff000000000000000000000000ffffffff), shl(64, and(x, 0x00000000000000000000000000ffffffff000000000000000000000000ffffffff)))
            mstore(BAD, or(mload(BAD), add(x, mload(CC))))
        }
    }

    function _shape(address target, uint256 o, uint256 n) private view {
        F.init();
        bytes4 f = ISpotAlgebra.shape.selector;
        assembly ("memory-safe") {
            mstore(SHAPE, f)
            calldatacopy(add(SHAPE, 4), o, n)
            if iszero(staticcall(gas(), target, SHAPE, add(n, 4), 0, 0)) { returndatacopy(0, 0, returndatasize()) revert(0, returndatasize()) }
            if or(gt(returndatasize(), sub(IM, SHAPE)), lt(returndatasize(), 0x400)) { revert(0, 0) }
            returndatacopy(SHAPE, 0, returndatasize())
            mstore(IM, returndatasize())
            mstore(0x40, HEAP)
        }
    }

    function _constants() private pure {
        assembly ("memory-safe") {
            let ones := 0x0000000000000001000000000000000100000000000000010000000000000001
            mstore(ME, mul(ones, 0xffffffff))
            mstore(CC, mul(ones, 0x80ffffff))
            mstore(CP, mul(ones, 0x00ffffff00ffffff))
            let g := 1791270792                                           // 3^127 has order 2^24
            for { let p := add(GB, 0x2e0) } iszero(lt(p, GB)) { p := sub(p, 0x20) } { mstore(p, g) g := mulmod(g, g, P) }
            for { let k := 0 } lt(k, 4) { k := add(k, 1) } {
                let t := add(RT, mul(k, 0x800))
                mstore(t, 1)
                let b := add(GB, mul(k, 0xc0))
                for { let z := 0x20 } lt(z, add(0x80, mul(lt(k, 3), 0x780))) { z := shl(1, z) } {
                    g := mload(b)
                    b := add(b, 0x20)
                    for { let j := 0 } lt(j, z) { j := add(j, 0x20) } { mstore(add(add(t, z), j), mulmod(mload(add(t, j)), g, P)) }
                }
            }
        }
    }

    // ---------------------------------------------------------------- statement

    /// @dev request root || n || use || t || token || out
    function _statement(V memory v, Sh memory s, uint256 next) private pure returns (bool) {
        unchecked {
            uint256 p = v.stmt + 32;
            (uint256 n, uint256 use, uint256 t, uint256 tok, uint256 out) = (_u32(p), _u32(p + 4), _u32(p + 8), _u32(p + 12), _u32(p + 16));
            if (n > s.T || use >= s.mD || t == 0 || t >= n || t > 508 || tok >= s.V || next >= s.V || out > 1) return false;   // softmax sums: PROTOCOL.md 7.3
            (v.lcD, , v.nd) = Shape.request(s, n);
            if (v.lcD > s.lc || s.padU != 8) revert Unsupported();
            v.kD = F.clog2(v.nd + 1);
            uint256 w = F.alloc(7 + 3 + (s.n - 1) * (s.n + 4) / 2 + s.n1 + s.nb + s.ub + 2 * s.k3 + s.K0 + 6 + 64);
            v.w = w;
            F.st(w, 0); F.set(w, 1, t); F.set(w, 2, tok); F.set(w, 3, next); F.set(w, 4, out); F.set(w, 5, n);
            v.wn = w + 224;
            return v.kD <= s.K0;
        }
    }

    /// @dev the cosines and sines of position t belong to the model: 128 numbers of 2 bytes, one leaf of a tree over all positions
    function _rotary(V memory v, Sh memory s, uint256 root) private pure returns (bool ok) {
        uint256 p = v.rot;
        uint256 x = F.at(v.w, 1);
        uint256 n = s.lT;
        assembly ("memory-safe") {
            let m := mload(0x40)
            calldatacopy(m, p, 0x100)
            let h := keccak256(m, 0x100)
            p := add(p, 0x100)
            for { let e := add(p, shl(5, n)) } lt(p, e) { p := add(p, 0x20) } {
                let r := shl(5, and(x, 1))
                mstore(r, h)
                mstore(xor(r, 0x20), calldataload(p))
                h := keccak256(0, 0x40)
                x := shr(1, x)
            }
            ok := eq(h, root)
        }
    }

    // ---------------------------------------------------------------- transcript

    /// @dev everything both sides know, then the first commitment
    function _open(V memory v, Sh memory, uint256 next, uint256 nk) private pure {
        uint256 o = v.key;
        uint256 q = v.stmt;
        assembly ("memory-safe") {
            let m := mload(0x40)
            mstore(m, 0)
            mstore(add(m, 0x20), "spot-check proof v1")
            let p := add(m, 0x34)
            calldatacopy(p, o, sub(nk, 0x20))
            p := add(p, sub(nk, 0x20))
            mstore(p, 0x0000000100000001000000000000000000000000000000000000000000000000)            // one request, one column
            calldatacopy(add(p, 8), q, 0x28)
            p := add(p, 0x30)
            mstore(p, or(shr(32, and(calldataload(add(q, 0x28)), shl(192, 0xffffffffffffffff))), or(shl(128, next), shl(96, shr(224, calldataload(add(q, 0x30)))))))
            calldatacopy(add(p, 0x14), add(q, 0x34), 0x20)
            mstore(TS, keccak256(m, add(sub(p, m), 0x34)))
            mstore(TP, add(q, 0x54))
        }
    }

    function _absorb(uint256 n) private pure {
        assembly ("memory-safe") {
            let p := mload(TP)
            let l := mload(TL)
            calldatacopy(add(add(TS, 0x20), l), p, n)
            mstore(TP, add(p, n))
            mstore(TL, add(l, n))
        }
    }

    /// @dev n challenges, written from w on; nb bytes of the proof are absorbed before each
    function _chals(uint256 w, uint256 n, uint256 nb) private pure returns (uint256) {
        if (n == 0) return w;
        assembly ("memory-safe") {
            let p := mload(TP)
            let l := add(mload(TL), 0x20)
            for { let e := add(w, shl(5, n)) } lt(w, e) { w := add(w, 0x20) } {
                calldatacopy(add(TS, l), p, nb)
                p := add(p, nb)
                let h := keccak256(TS, add(l, nb))
                l := 0x20
                mstore(TS, h)
                mstore(w, or(or(mod(shr(192, h), P), shl(64, mod(and(shr(128, h), 0xffffffffffffffff), P))), or(shl(128, mod(and(shr(64, h), 0xffffffffffffffff), P)), shl(192, mod(and(h, 0xffffffffffffffff), P)))))
            }
            mstore(TP, p)
            mstore(TL, 0)
        }
        return w;
    }

    /// @dev proof of work: 8 bytes of the proof that make the next state start with `bits` zeros. The first one is checked before the
    /// first challenge, when nothing waits in the transcript but the state is not a digest yet
    function _pow(uint256 bits) private pure returns (bool ok) {
        if (bits == 0) revert Unsupported();
        assembly ("memory-safe") {
            if mload(TL) { mstore(TS, keccak256(TS, add(mload(TL), 0x20))) }
            let p := mload(TP)
            calldatacopy(add(TS, 0x20), p, 8)
            mstore(TP, add(p, 8))
            mstore(TL, 0)
            let h := keccak256(TS, 0x28)
            mstore(TS, h)
            ok := iszero(shr(sub(256, bits), h))
        }
    }

    /// @dev q positions below 2^ln, sorted, without repetition: an order-preserving hash table with 256 places and room to overflow
    function _indices(uint256 q, uint256 ln) private pure returns (uint256 ix, uint256 n) {
        ix = F.alloc(q + 1);
        assembly ("memory-safe") {
            let tb := mload(0x40)
            let te := add(tb, shl(5, and(add(q, 260), not(3))))
            calldatacopy(tb, calldatasize(), sub(te, tb))
            let h := 0
            for { let i := 0 } lt(i, q) { i := add(i, 1) } {
                if iszero(and(i, 7)) { h := keccak256(TS, 0x20) mstore(TS, h) }
                let x := and(shr(sub(224, shl(5, and(i, 7))), h), sub(shl(ln, 1), 1))
                let t := add(tb, shl(5, shr(sub(ln, 8), x)))
                x := add(x, 1)
                for {} 1 {} {
                    let c := mload(t)
                    if iszero(c) { mstore(t, x) break }
                    if eq(c, x) { break }
                    if gt(c, x) { mstore(t, x) x := c }
                    t := add(t, 0x20)
                }
            }
            n := ix
            for {} lt(tb, te) { tb := add(tb, 0x80) } {                   // an empty place is overwritten by what comes next
                h := mload(tb)
                mstore(n, sub(h, 1))
                n := add(n, shl(5, gt(h, 0)))
                h := mload(add(tb, 0x20))
                mstore(n, sub(h, 1))
                n := add(n, shl(5, gt(h, 0)))
                h := mload(add(tb, 0x40))
                mstore(n, sub(h, 1))
                n := add(n, shl(5, gt(h, 0)))
                h := mload(add(tb, 0x60))
                mstore(n, sub(h, 1))
                n := add(n, shl(5, gt(h, 0)))
            }
            n := shr(5, sub(n, ix))
        }
    }

    /// @dev all challenges from the lookup argument to the folding of the weights, in order. PROTOCOL.md, section 4
    function _script(V memory v, Sh memory s) private pure {
        unchecked {
            v.msgs = _at(TP);
            uint256 w = v.wn;
            w = _chals(w, 2, 0);                                          // entries of a lookup
            w = _chals(w, 1, 96);                                         // the root of the lookup tree and its two layers below; first line
            for (uint256 k = 1; k < s.n; k++) {
                w = _chals(w, 1, 0);
                w = _chals(w, k, 48);
                w = _chals(w, 1, 64);
            }
            w = _chals(w, 1, 0);
            _absorb(48);                                                  // public sum of the tables, two sums
            w = _chals(w, s.n1, 32);
            w = _chals(w, 1, 224);
            w = _chals(w, 1, 80);
            w = _chals(w, s.nb + s.ub, 64);
            w = _chals(w, 1, 480);
            v.wn = _chals(w, 1, 16);
        }
    }

    // ---------------------------------------------------------------- opened columns

    /// @dev Leaf hashes and linear combinations of n opened columns of nb cells: value k = sum over cells j of co[j] cell j. co: canonical, zeros up to a
    /// multiple of 32
    function _columns(uint256 co, uint256 nb, uint256 n) private pure returns (uint256 h, uint256 val) {
        unchecked {
            uint256 p = _at(TP);
            uint256 len = 4 * nb;
            h = F.alloc(n);
            val = F.alloc(n);
            _leaves(p, len, n, h);
            assembly ("memory-safe") { calldatacopy(val, calldatasize(), shl(5, n)) }
            for (uint256 b = 0; b < nb; b += 32) {
                _block(co + 32 * b, F.min(32, nb - b));
                _combine(p + 4 * b, len, n, val);
            }
            F.st(TP, p + n * len);
        }
    }

    function _leaves(uint256 p, uint256 len, uint256 n, uint256 h) private pure {
        assembly ("memory-safe") {
            let m := mload(0x40)
            for { let e := add(h, shl(5, n)) } lt(h, e) { h := add(h, 0x20) } {
                calldatacopy(m, p, len)
                mstore(h, and(keccak256(m, len), not(0xffffffffffff)))
                p := add(p, len)
            }
        }
    }

    /// @dev Loads the coefficients of a block of up to 32 cells. A cell times a coefficient has four coordinates; for one of them, the sum
    /// over four cells is the top lane of a product of two words, one with the cells, one with the coefficients in reverse order
    function _block(uint256 co, uint256 n) private pure {
        assembly ("memory-safe") {
            function turn(o, c) {                                         // 4 coefficients, 64 bytes apart: 4 x 4 lanes, transposed
                let a := mload(c)
                let b := mload(add(c, 0x40))
                let d := mload(add(c, 0x80))
                let e := mload(add(c, 0xc0))
                let lo := 0x000000000000000000000000000000000ffffffffffffffffffffffffffffffff
                let m := 0x0000000000000000ffffffffffffffff0000000000000000ffffffffffffffff
                let x := or(and(a, lo), shl(128, d))
                let y := or(and(b, lo), shl(128, e))
                mstore(o, or(and(x, m), shl(64, and(y, m))))
                mstore(add(o, 0x40), or(and(shr(64, x), m), and(y, not(m))))
                x := or(shr(128, a), and(d, not(lo)))
                y := or(shr(128, b), and(e, not(lo)))
                mstore(add(o, 0x80), or(and(x, m), shl(64, and(y, m))))
                mstore(add(o, 0xc0), or(and(shr(64, x), m), and(y, not(m))))
            }
            let k := shr(3, add(n, 7))
            mstore(NW, k)
            for { let i := 0 } lt(i, k) { i := add(i, 1) } {
                turn(add(CT, shl(8, i)), add(co, add(shl(8, i), 0x20)))
                turn(add(add(CT, 0x20), shl(8, i)), add(co, shl(8, i)))
                mstore(add(MK, shl(5, i)), not(0))
            }
            if and(n, 7) { mstore(add(MK, shl(5, sub(k, 1))), not(shr(shl(5, and(n, 7)), not(0)))) }
        }
    }

    /// @dev Values of one block in each of n columns that start `step` bytes apart, added to out[]
    function _combine(uint256 p, uint256 step, uint256 n, uint256 out) private pure {
        if (n == 0) return;                                               // an early exit keeps the compiler from copying the function into its callers
        assembly ("memory-safe") {
            function blk(q) -> r {
                let a := 0 let b := 0 let c := 0 let d := 0
                let z := 0
                let k := mload(NW)
                {
                    let x := and(calldataload(q), mload(MK))
                    let y := and(shr(32, x), mload(ME))
                    x := and(x, mload(ME))
                    z := or(add(x, mload(CC)), add(y, mload(CC)))
                    a := add(shr(192, mul(x, mload(CT))), shr(192, mul(y, mload(add(CT, 0x20)))))
                    b := add(shr(192, mul(x, mload(add(CT, 0x40)))), shr(192, mul(y, mload(add(CT, 0x60)))))
                    c := add(shr(192, mul(x, mload(add(CT, 0x80)))), shr(192, mul(y, mload(add(CT, 0xa0)))))
                    d := add(shr(192, mul(x, mload(add(CT, 0xc0)))), shr(192, mul(y, mload(add(CT, 0xe0)))))
                }
                if gt(k, 1) {
                    let x := and(calldataload(add(q, 0x20)), mload(add(MK, 0x20)))
                    let y := and(shr(32, x), mload(ME))
                    x := and(x, mload(ME))
                    z := or(z, or(add(x, mload(CC)), add(y, mload(CC))))
                    a := add(add(a, shr(192, mul(x, mload(add(CT, 0x100))))), shr(192, mul(y, mload(add(CT, 0x120)))))
                    b := add(add(b, shr(192, mul(x, mload(add(CT, 0x140))))), shr(192, mul(y, mload(add(CT, 0x160)))))
                    c := add(add(c, shr(192, mul(x, mload(add(CT, 0x180))))), shr(192, mul(y, mload(add(CT, 0x1a0)))))
                    d := add(add(d, shr(192, mul(x, mload(add(CT, 0x1c0))))), shr(192, mul(y, mload(add(CT, 0x1e0)))))
                    if gt(k, 2) {
                        x := and(calldataload(add(q, 0x40)), mload(add(MK, 0x40)))
                        y := and(shr(32, x), mload(ME))
                        x := and(x, mload(ME))
                        z := or(z, or(add(x, mload(CC)), add(y, mload(CC))))
                        a := add(add(a, shr(192, mul(x, mload(add(CT, 0x200))))), shr(192, mul(y, mload(add(CT, 0x220)))))
                        b := add(add(b, shr(192, mul(x, mload(add(CT, 0x240))))), shr(192, mul(y, mload(add(CT, 0x260)))))
                        c := add(add(c, shr(192, mul(x, mload(add(CT, 0x280))))), shr(192, mul(y, mload(add(CT, 0x2a0)))))
                        d := add(add(d, shr(192, mul(x, mload(add(CT, 0x2c0))))), shr(192, mul(y, mload(add(CT, 0x2e0)))))
                        if gt(k, 3) {
                            x := and(calldataload(add(q, 0x60)), mload(add(MK, 0x60)))
                            y := and(shr(32, x), mload(ME))
                            x := and(x, mload(ME))
                            z := or(z, or(add(x, mload(CC)), add(y, mload(CC))))
                            a := add(add(a, shr(192, mul(x, mload(add(CT, 0x300))))), shr(192, mul(y, mload(add(CT, 0x320)))))
                            b := add(add(b, shr(192, mul(x, mload(add(CT, 0x340))))), shr(192, mul(y, mload(add(CT, 0x360)))))
                            c := add(add(c, shr(192, mul(x, mload(add(CT, 0x380))))), shr(192, mul(y, mload(add(CT, 0x3a0)))))
                            d := add(add(d, shr(192, mul(x, mload(add(CT, 0x3c0))))), shr(192, mul(y, mload(add(CT, 0x3e0)))))
                        }
                    }
                }
                mstore(BAD, or(mload(BAD), z))
                r := or(or(mod(a, P), shl(64, mod(b, P))), or(shl(128, mod(c, P)), shl(192, mod(d, P))))
            }
            for { let e := add(out, shl(5, n)) } lt(out, e) { out := add(out, 0x20) } {
                mstore(out, add(mload(out), blk(p)))
                p := add(p, step)
            }
        }
    }

    /// @dev The same for columns of nb full blocks that share the coefficients: block sums times hi[block] (split table), summed
    function _tensor(uint256 p, uint256 step, uint256 n, uint256 out, uint256 hi, uint256 nb) private pure {
        if (n == 0) return;
        assembly ("memory-safe") {
            function rd(x) -> r { r := sub(x, mul(and(shr(31, mul(and(shr(31, x), mload(M33)), 2164392967)), mload(M33)), P)) }
            function blk(q) -> r {
                let a := 0 let b := 0 let c := 0 let d := 0
                let z := 0
                let x := calldataload(q)
                z := or(z, or(x, add(x, mload(CP))))
                let y := and(shr(32, x), mload(ME))
                x := and(x, mload(ME))
                a := add(shr(192, mul(x, mload(CT))), shr(192, mul(y, mload(add(CT, 0x20)))))
                b := add(shr(192, mul(x, mload(add(CT, 0x40)))), shr(192, mul(y, mload(add(CT, 0x60)))))
                c := add(shr(192, mul(x, mload(add(CT, 0x80)))), shr(192, mul(y, mload(add(CT, 0xa0)))))
                d := add(shr(192, mul(x, mload(add(CT, 0xc0)))), shr(192, mul(y, mload(add(CT, 0xe0)))))
                x := calldataload(add(q, 0x20))
                z := or(z, or(x, add(x, mload(CP))))
                y := and(shr(32, x), mload(ME))
                x := and(x, mload(ME))
                a := add(add(a, shr(192, mul(x, mload(add(CT, 0x100))))), shr(192, mul(y, mload(add(CT, 0x120)))))
                b := add(add(b, shr(192, mul(x, mload(add(CT, 0x140))))), shr(192, mul(y, mload(add(CT, 0x160)))))
                c := add(add(c, shr(192, mul(x, mload(add(CT, 0x180))))), shr(192, mul(y, mload(add(CT, 0x1a0)))))
                d := add(add(d, shr(192, mul(x, mload(add(CT, 0x1c0))))), shr(192, mul(y, mload(add(CT, 0x1e0)))))
                x := calldataload(add(q, 0x40))
                z := or(z, or(x, add(x, mload(CP))))
                y := and(shr(32, x), mload(ME))
                x := and(x, mload(ME))
                a := add(add(a, shr(192, mul(x, mload(add(CT, 0x200))))), shr(192, mul(y, mload(add(CT, 0x220)))))
                b := add(add(b, shr(192, mul(x, mload(add(CT, 0x240))))), shr(192, mul(y, mload(add(CT, 0x260)))))
                c := add(add(c, shr(192, mul(x, mload(add(CT, 0x280))))), shr(192, mul(y, mload(add(CT, 0x2a0)))))
                d := add(add(d, shr(192, mul(x, mload(add(CT, 0x2c0))))), shr(192, mul(y, mload(add(CT, 0x2e0)))))
                x := calldataload(add(q, 0x60))
                z := or(z, or(x, add(x, mload(CP))))
                y := and(shr(32, x), mload(ME))
                x := and(x, mload(ME))
                a := add(add(a, shr(192, mul(x, mload(add(CT, 0x300))))), shr(192, mul(y, mload(add(CT, 0x320)))))
                b := add(add(b, shr(192, mul(x, mload(add(CT, 0x340))))), shr(192, mul(y, mload(add(CT, 0x360)))))
                c := add(add(c, shr(192, mul(x, mload(add(CT, 0x380))))), shr(192, mul(y, mload(add(CT, 0x3a0)))))
                d := add(add(d, shr(192, mul(x, mload(add(CT, 0x3c0))))), shr(192, mul(y, mload(add(CT, 0x3e0)))))
                mstore(BP, or(mload(BP), z))
                r := or(or(mod(a, P), shl(64, mod(b, P))), or(shl(128, mod(c, P)), shl(192, mod(d, P))))
            }
            for { let e := add(out, shl(5, n)) } lt(out, e) { out := add(out, 0x20) } {
                let l := 0
                let h := 0
                let q := p
                for { let t := hi let f := add(hi, shl(6, nb)) } lt(t, f) { t := add(t, 0x40) } {
                    let x := blk(q)
                    l := add(l, mulmod(mload(t), x, not(2)))
                    h := add(h, mulmod(mload(add(t, 0x20)), x, not(2)))
                    q := add(q, 0x80)
                }
                mstore(out, rd(add(l, shl(16, rd(h)))))
                p := add(p, step)
            }
        }
    }

    /// @dev Checks n leaves of a tree with 2^ln of them. Leaf after leaf climbs until it meets the next one's path and waits there; a later
    /// one that comes up from the right takes it along. Siblings: 26 bytes each, in the order needed
    function _merkle(uint256 ix, uint256 n, uint256 ln, uint256 h, uint256 root) private pure returns (bool ok) {
        assembly ("memory-safe") {
            function up(c, x, p, e) -> r {                                // two levels at a time; x: position, five bits up
                if and(div(sub(e, p), 26), 1) {
                    r := and(x, 0x20)
                    mstore(r, c)
                    mstore(xor(r, 0x20), and(calldataload(p), not(0xffffffffffff)))
                    c := and(keccak256(0, 0x40), not(0xffffffffffff))
                    p := add(p, 26)
                    x := shr(1, x)
                }
                for {} lt(p, e) { p := add(p, 52) } {
                    r := and(x, 0x20)
                    mstore(r, c)
                    mstore(xor(r, 0x20), and(calldataload(p), not(0xffffffffffff)))
                    r := and(shr(1, x), 0x20)
                    mstore(r, and(keccak256(0, 0x40), not(0xffffffffffff)))
                    mstore(xor(r, 0x20), and(calldataload(add(p, 26)), not(0xffffffffffff)))
                    c := and(keccak256(0, 0x40), not(0xffffffffffff))
                    x := shr(2, x)
                }
                r := c
            }
            let p := mload(TP)
            let st := mload(0x40)                                         // those that wait: level, hash
            let top := st
            let c := 0
            for { let i := 0 } lt(i, n) { i := add(i, 1) } {
                let x := mload(add(ix, shl(5, i)))
                let b := ln                                               // level of the last node before the paths of this leaf and the next one meet
                if lt(add(i, 1), n) {
                    let y := xor(x, mload(add(ix, shl(5, add(i, 1)))))
                    b := shl(4, gt(y, 0xffff))
                    b := or(b, shl(3, gt(shr(b, y), 0xff)))
                    b := or(b, shl(2, gt(shr(b, y), 0xf)))
                    b := add(b, byte(shr(b, y), 0x0000010102020202030303030303030300000000000000000000000000000000))
                }
                c := mload(add(h, shl(5, i)))
                let v := 0
                for {} gt(top, st) {} {
                    let l := mload(sub(top, 0x40))
                    if iszero(lt(l, b)) { break }
                    let e := add(p, mul(26, sub(l, v)))
                    c := up(c, shr(v, shl(5, x)), p, e)
                    p := e
                    top := sub(top, 0x40)
                    mstore(0, mload(add(top, 0x20)))
                    mstore(0x20, c)
                    c := and(keccak256(0, 0x40), not(0xffffffffffff))
                    v := add(l, 1)
                }
                {
                    let e := add(p, mul(26, sub(b, v)))
                    c := up(c, shr(v, shl(5, x)), p, e)
                    p := e
                }
                mstore(top, b)
                mstore(add(top, 0x20), c)
                top := add(top, 0x40)
            }
            mstore(TP, p)
            ok := eq(c, root)
        }
    }

    /// @dev how many siblings `_merkle` reads: every leaf climbs to where the next one's path joins, and each junction saves one
    function _siblings(uint256 ix, uint256 n, uint256 ln) private pure returns (uint256 r) {
        assembly ("memory-safe") {
            r := add(sub(ln, n), 1)
            let x := mload(ix)
            for { let e := add(ix, shl(5, n)) ix := add(ix, 0x20) } lt(ix, e) { ix := add(ix, 0x20) } {
                let z := mload(ix)
                let y := xor(x, z)
                x := z
                let b := shl(4, gt(y, 0xffff))
                b := or(b, shl(3, gt(shr(b, y), 0xff)))
                b := or(b, shl(2, gt(shr(b, y), 0xf)))
                r := add(r, add(b, byte(shr(b, y), 0x0000010102020202030303030303030300000000000000000000000000000000)))
            }
        }
    }

    /// @dev `_merkle` for two trees opened at the same positions; siblings of the second one start d bytes after those of the first
    function _merkle2(uint256 ix, uint256 n, uint256 ln, uint256 h, uint256 h2, uint256 d, uint256 root, uint256 root2) private pure returns (bool ok) {
        assembly ("memory-safe") {
            function up(c, c2, x, p, e, dd) -> r, r2 {
                for {} lt(p, e) { p := add(p, 26) } {
                    r := and(x, 0x20)
                    r2 := xor(r, 0x20)
                    mstore(r, c)
                    mstore(r2, and(calldataload(p), not(0xffffffffffff)))
                    c := and(keccak256(0, 0x40), not(0xffffffffffff))
                    mstore(r, c2)
                    mstore(r2, and(calldataload(add(p, dd)), not(0xffffffffffff)))
                    c2 := and(keccak256(0, 0x40), not(0xffffffffffff))
                    x := shr(1, x)
                }
                r := c
                r2 := c2
            }
            mstore(X2, h2)                                                // kept off the stack
            let st := mload(0x40)
            mstore(add(X2, 0x20), st)
            let p := mload(TP)
            h2 := 0
            for { let i := 0 } lt(i, n) { i := add(i, 1) } {
                let x := mload(add(ix, shl(5, i)))
                let b := ln
                if lt(add(i, 1), n) {
                    let y := xor(x, mload(add(ix, shl(5, add(i, 1)))))
                    b := shl(4, gt(y, 0xffff))
                    b := or(b, shl(3, gt(shr(b, y), 0xff)))
                    b := or(b, shl(2, gt(shr(b, y), 0xf)))
                    b := add(b, byte(shr(b, y), 0x0000010102020202030303030303030300000000000000000000000000000000))
                }
                ok := mload(add(h, shl(5, i)))                            // hash of the first tree; h2: of the second
                h2 := mload(add(mload(X2), shl(5, i)))
                let v := 0
                for {} gt(st, mload(add(X2, 0x20))) {} {
                    let l := mload(sub(st, 0x60))
                    if iszero(lt(l, b)) { break }
                    let e := add(p, mul(26, sub(l, v)))
                    ok, h2 := up(ok, h2, shr(v, shl(5, x)), p, e, d)
                    p := e
                    st := sub(st, 0x60)
                    mstore(0, mload(add(st, 0x20)))
                    mstore(0x20, ok)
                    ok := and(keccak256(0, 0x40), not(0xffffffffffff))
                    mstore(0, mload(add(st, 0x40)))
                    mstore(0x20, h2)
                    h2 := and(keccak256(0, 0x40), not(0xffffffffffff))
                    v := add(l, 1)
                }
                {
                    let e := add(p, mul(26, sub(b, v)))
                    ok, h2 := up(ok, h2, shr(v, shl(5, x)), p, e, d)
                    p := e
                }
                mstore(st, b)
                mstore(add(st, 0x20), ok)
                mstore(add(st, 0x40), h2)
                st := add(st, 0x60)
            }
            mstore(TP, add(p, d))
            ok := and(eq(ok, root), eq(h2, root2))
        }
    }

    /// @dev the points of the code that positions stand for: position i of 2^ln is the product of one root of unity per bit, with the bits from lc on in
    /// reverse order. Base field, one word each
    function _points(uint256 ix, uint256 n, uint256 lc, uint256 ln) private pure returns (uint256 xs) {
        xs = F.alloc(n);
        uint256 t = F.alloc(1 << (ln - lc));
        assembly ("memory-safe") {
            mstore(t, 1)
            let b := add(GB, shl(5, sub(ln, 1)))
            for { let z := 0x20 } lt(z, shl(5, shl(sub(ln, lc), 1))) { z := shl(1, z) } {
                for { let j := 0 } lt(j, z) { j := add(j, 0x20) } { mstore(add(add(t, z), j), mulmod(mload(add(t, j)), mload(b), P)) }
                b := sub(b, 0x20)
            }
            let o := xs
            for { let e := add(ix, shl(5, n)) } lt(ix, e) { ix := add(ix, 0x20) } {
                let i := mload(ix)
                let x := mload(add(t, shl(5, shr(lc, i))))
                i := and(i, sub(shl(lc, 1), 1))
                x := mulmod(x, mload(add(RT, shl(5, and(i, 63)))), P)
                x := mulmod(x, mload(add(add(RT, 0x800), and(shr(1, i), 0x7e0))), P)
                x := mulmod(x, mload(add(add(RT, 0x1000), and(shr(7, i), 0x7e0))), P)
                x := mulmod(x, mload(add(add(RT, 0x1800), shl(5, shr(18, i)))), P)
                mstore(o, x)
                o := add(o, 0x20)
            }
        }
    }

    // ---------------------------------------------------------------- weights

    /// @dev Random positions of the committed weight matrix, combined over its rows with the weights of the cells of a lookup unit
    function _weights(V memory v, Sh memory s, uint256 root) private pure returns (bool) {
        unchecked {
            (uint256 ix, uint256 n) = _indices(s.qw, s.lnw);
            uint256 zl = v.wn - 32 * (s.nb + 2 * s.ub + 6 + s.n1);        // last ub coordinates of the lookups' point: they end before its first one, kappa, stage 1, omega, beta, stage 2, two more
            uint256 co = F.eqTable(zl + 32 * (s.ub - 5), 5, 1);
            _canon(co, 32);
            _block(co, 32);
            uint256 nh = 1 << (s.ub - 5);
            uint256 hi = F.split(F.eqTable(zl, s.ub - 5, 1), nh);
            uint256 p = _at(TP);
            uint256 len = 4 * s.u + 64;                                   // 16 rows of the matrix are random and belong to its registration
            uint256 h = F.alloc(n);
            uint256 y = F.alloc(n);
            _leaves(p, len, n, h);
            _tensor(p, len, n, y, hi, nh);
            _small(p + 4 * s.u, len, n);
            F.st(TP, p + n * len);
            if (!_merkle(ix, n, s.lnw, h, root)) return false;
            v.xw = _points(ix, n, F.min(20, s.lnw - 1), s.lnw);
            (v.nw, v.yw) = (n, y);
            F.st(v.w, n);
            return true;
        }
    }

    /// @dev the 16 cells at p, p + step, .. are below p
    function _small(uint256 p, uint256 step, uint256 n) private pure {
        assembly ("memory-safe") {
            let z := 0
            for {} n { n := sub(n, 1) } {
                let x := calldataload(p)
                let y := calldataload(add(p, 0x20))
                z := or(z, or(add(and(x, mload(ME)), mload(CC)), add(and(shr(32, x), mload(ME)), mload(CC))))
                z := or(z, or(add(and(y, mload(ME)), mload(CC)), add(and(shr(32, y), mload(ME)), mload(CC))))
                p := add(p, step)
            }
            mstore(BAD, or(mload(BAD), z))
        }
    }

    function _canon(uint256 t, uint256 n) private pure { unchecked { for (uint256 e = t + 32 * n; t < e; t += 32) F.st(t, F.canon(F.ld(t))); } }

    // ---------------------------------------------------------------- batching, sumcheck over the rows

    function _batch(V memory v, Sh memory s) private pure {
        unchecked {
            uint256 w = _chals(v.wn, s.k3, 0);
            v.trip = _at(TP);
            w = _chals(w, s.k3, 48);
            uint256 t = F.alloc(1);
            _absorb(48);
            _chals(t, 1, 0);
            v.zeta = F.ld(t);
            v.sm = _get(_at(TP));
            w = _chals(w, 1, 16);
            v.tau = F.ld(w - 32);
            (v.ca, v.cb) = (1, 0);
            v.wn = _rounds(v, w, s.K0);
            uint256 e = F.eqTable(w, s.K0 - 2, 1);
            uint256 part = F.eqTable(w + 32 * (s.K0 - 2), 2, 1);
            uint256 n = s.rowsA + s.rows2 + 1;
            uint256 er = F.alloc(n);
            for (uint256 i = 0; i < n; i++) {
                (uint256 a, uint256 b) = i < s.rcol ? (uint256(0), i) : i < s.rowsA ? (uint256(1), i - s.rcol) : (uint256(2), i - s.rowsA);
                F.set(er, i, F.canon(F.mul(F.at(e, b), F.at(part, a))));
            }
            v.er = er;
            v.erD = F.eqTable(w + 32 * (s.K0 - v.kD), v.kD, 1);
            _canon(v.erD, v.nd + 1);
            t = 1;                                                        // tau to the number of claims
            for (uint256 i = 60 + F.at(v.w, 4); i != 0; i--) t = F.mul(v.tau, t);
            v.tauN = t;
            v.sets = F.alloc(5 * 16);
            v.pt = v.wn;
        }
    }

    /// @dev k rounds of a sumcheck in the clear, messages: coefficients 0 and 2
    function _rounds(V memory v, uint256 w, uint256 k) private pure returns (uint256 e) {
        unchecked {
            uint256 p = _at(TP);
            e = _chals(w, k, 32);
            (uint256 a, uint256 b) = (v.ca, v.cb);
            for (; w < e; w += 32) {
                (uint256 r, uint256 c0, uint256 c2) = (F.ld(w), _get(p), _get(p + 16));
                a = F.mul(r, a);
                b = F.red(c0 + F.mul(r, F.sub(b + F.mul(r, c2), 2 * c0 + c2)));
                p += 32;
            }
            (v.ca, v.cb) = (a, b);
        }
    }

    // ---------------------------------------------------------------- inner levels

    /// @dev Leaf hashes and linear combinations of n opened columns of m elements of the extension: value k = sum of er[j] element j. Two elements
    /// share a word: the even 32-bit pieces are the first one's coefficients, the odd ones the second one's. One without a partner takes 16 bytes
    function _wideColumns(uint256 er, uint256 m, uint256 n) private pure returns (uint256 h, uint256 val) {
        unchecked {
            uint256 p = _at(TP);
            uint256 len = 16 * m;
            h = F.alloc(n);
            val = F.alloc(n);
            _leaves(p, len, n, h);
            _wide(p, len, n, val, F.split(er, m), m);
            F.st(TP, p + n * len);
        }
    }

    function _wide(uint256 p, uint256 step, uint256 n, uint256 out, uint256 s, uint256 m) private pure {
        if (n == 0) return;                                               // an early exit keeps the compiler from copying the function into its callers
        assembly ("memory-safe") {
            function rd(x) -> r { r := sub(x, mul(and(shr(31, mul(and(shr(31, x), mload(M33)), 2164392967)), mload(M33)), P)) }
            mstore(0, add(out, shl(5, n)))                                // kept off the stack: end of out, step
            mstore(0x20, step)
            n := add(s, shl(8, shr(2, m)))
            let z := 0
            for {} lt(out, mload(0)) { out := add(out, 0x20) } {
                let q := p
                let l := 0
                let h := 0
                let t := s
                for {} lt(t, n) {} {                                     // four elements
                    let x := calldataload(q)
                    let y := and(shr(32, x), mload(ME))
                    x := and(x, mload(ME))
                    z := or(or(z, add(x, mload(CC))), add(y, mload(CC)))
                    l := add(add(l, mulmod(mload(t), x, not(2))), mulmod(mload(add(t, 0x40)), y, not(2)))
                    h := add(add(h, mulmod(mload(add(t, 0x20)), x, not(2))), mulmod(mload(add(t, 0x60)), y, not(2)))
                    x := calldataload(add(q, 0x20))
                    y := and(shr(32, x), mload(ME))
                    x := and(x, mload(ME))
                    z := or(or(z, add(x, mload(CC))), add(y, mload(CC)))
                    l := add(add(l, mulmod(mload(add(t, 0x80)), x, not(2))), mulmod(mload(add(t, 0xc0)), y, not(2)))
                    h := add(add(h, mulmod(mload(add(t, 0xa0)), x, not(2))), mulmod(mload(add(t, 0xe0)), y, not(2)))
                    t := add(t, 0x100)
                    q := add(q, 0x40)
                }
                if and(m, 2) {
                    let x := calldataload(q)
                    let y := and(shr(32, x), mload(ME))
                    x := and(x, mload(ME))
                    z := or(or(z, add(x, mload(CC))), add(y, mload(CC)))
                    l := add(add(l, mulmod(mload(t), x, not(2))), mulmod(mload(add(t, 0x40)), y, not(2)))
                    h := add(add(h, mulmod(mload(add(t, 0x20)), x, not(2))), mulmod(mload(add(t, 0x60)), y, not(2)))
                    t := add(t, 0x80)
                    q := add(q, 0x20)
                }
                if and(m, 1) {
                    let x := shr(128, calldataload(q))
                    x := and(or(x, shl(64, x)), 0xffffffffffffffff0000000000000000ffffffffffffffff)
                    x := and(or(x, shl(32, x)), mload(ME))
                    z := or(z, add(x, mload(CC)))
                    l := add(l, mulmod(mload(t), x, not(2)))
                    h := add(h, mulmod(mload(add(t, 0x20)), x, not(2)))
                }
                mstore(out, rd(add(l, shl(16, rd(h)))))
                p := add(p, mload(0x20))
            }
            mstore(BAD, or(mload(BAD), z))
        }
    }

    function _zeroed(uint256 n) private pure returns (uint256 p) { p = F.alloc(n); assembly ("memory-safe") { calldatacopy(p, calldatasize(), shl(5, n)) } }

    /// @dev one more set of opened positions: points, how many, variables, challenge that combines them, values
    function _note(V memory v, uint256 xs, uint256 n, uint256 len, uint256 ka, uint256 val) private pure {
        unchecked {
            uint256 p = v.sets + 160 * v.ns++;
            F.st(p, xs); F.set(p, 1, n); F.set(p, 2, len); F.set(p, 3, ka); F.set(p, 4, val);
        }
    }

    /// @dev sum over i < n of k^(i + 1) val[i]
    function _horner(uint256 val, uint256 n, uint256 k) private pure returns (uint256 r) {
        unchecked { for (uint256 p = val + 32 * n; p > val;) { p -= 32; r = F.mul(k, r + F.ld(p)); } }
    }

    function _levels(V memory v, Sh memory s, uint256 rA, uint256 rA2) private pure returns (bool) {
        unchecked {
            uint256 m = s.m1;
            uint256 R = (1 << (s.lc - m)) + (1 << (v.lcD - m));
            uint256 w = v.wn;
            uint256 root = _word(_at(TP));                                // of the level's own matrix
            _absorb(32);
            if (!_pow(s.gs) || !_first(v, s, rA, rA2)) return false;
            for (;;) {
                w = _rounds(v, w, F.clog2(R));
                {
                    uint256 k = F.clog2(R);                               // the matrix committed at the level above: R rows over the extension, code of length 2^(m + li)
                    uint256 er = F.eqTable(w - 32 * k, k, 1);
                    _canon(er, R);
                    uint256 lq = m;
                    uint256 rq = R;
                    uint256 m2 = m <= s.mf ? m : F.max(s.mf, m - s.kf);
                    R = 1 << (m - m2);
                    m = m2;
                    bool last = m <= s.mf && R == 1;
                    uint256 fin = _at(TP);
                    uint256 rt = root;
                    if (last) _vector(fin, m); else { root = _word(fin); _absorb(32); }
                    if (!_pow(s.gi)) return false;
                    if (!_inner(v, s, er, rq, lq, rt)) return false;
                    if (last) {
                        v.wn = _rounds(v, w, m);
                        v.np = (v.wn - v.pt) >> 5;
                        v.vv = _last(fin, v.wn - 32 * m, m);
                        F.set(v.w, 6, v.np);
                        return v.np <= 64;
                    }
                }
            }
        }
    }

    /// @dev openings of the three matrices the claims are about, all at positions drawn together
    function _first(V memory v, Sh memory s, uint256 rA, uint256 rA2) private pure returns (bool) {
        unchecked {
            (uint256 ix, uint256 n) = _indices(s.qs, s.ln);
            (uint256 iD, uint256 nD) = _indices(s.qD, v.lcD + s.exD);
            uint256 nA = s.rowsA;
            uint256 co = _zeroed(nA + 31);
            uint256 er = v.er;
            assembly ("memory-safe") { mcopy(co, er, shl(5, nA)) }
            (uint256 h, uint256 val) = _columns(co, nA, n);
            uint256 val2;
            {                                                             // both trees are opened at the same positions, so they climb together
                uint256 p = _at(TP);
                uint256 d = 26 * _siblings(ix, n, s.ln) + 16 * (s.rows2 + 1) * n;
                F.st(TP, p + 26 * _siblings(ix, n, s.ln));
                uint256 h2;
                (h2, val2) = _wideColumns(er + 32 * nA, s.rows2 + 1, n);
                F.st(TP, p);
                if (!_merkle2(ix, n, s.ln, h, h2, d, rA, rA2)) return false;
            }
            for (uint256 i = 0; i < n; i++) F.set(val, i, F.at(val, i) + F.at(val2, i));
            nA = v.nd;
            co = _zeroed(nA + 4 * s.mD + 31);
            er = v.erD;
            assembly ("memory-safe") { mcopy(co, er, shl(5, nA)) }
            _powersOfX(co + 32 * (nA + 4 * _u32(v.stmt + 36)), F.at(er, nA));                      // the opening's own random row over the extension: four rows
            (h, val2) = _columns(co, nA + 4 * s.mD, nD);
            if (!_merkle(iD, nD, v.lcD + s.exD, h, _word(v.stmt))) return false;
            uint256 t = F.alloc(1);
            _chals(t, 1, 0);
            t = F.ld(t);
            _note(v, _points(ix, n, s.lc, s.ln), n, s.lc, t, val);
            _note(v, _points(iD, nD, v.lcD, v.lcD + s.exD), nD, v.lcD, t, val2);
            uint256 k = 1;
            for (uint256 i = 0; i < n; i++) k = F.mul(t, k);
            F.set(v.sets, 9, k);                                          // the request's positions come after the others; its values are not needed again
            v.cb = F.red(v.cb + _horner(val, n, t) + F.mul(k, _horner(val2, nD, t)));
            return true;
        }
    }

    /// @dev openings of an inner matrix of R rows over the extension, code of 2^lc coefficients
    function _inner(V memory v, Sh memory s, uint256 er, uint256 R, uint256 lc, uint256 root) private pure returns (bool) {
        unchecked {
            (uint256 ix, uint256 n) = _indices(s.qi, lc + s.li);
            (uint256 h, uint256 val) = _wideColumns(er, R, n);
            if (!_merkle(ix, n, lc + s.li, h, root)) return false;
            uint256 t = F.alloc(1);
            _chals(t, 1, 0);
            t = F.ld(t);
            _note(v, _points(ix, n, lc, lc + s.li), n, lc, t, val);
            v.cb = F.red(v.cb + _horner(val, n, t));
            return true;
        }
    }

    /// @dev the last vector goes to the transcript in one piece
    function _vector(uint256 p, uint256 m) private pure {
        assembly ("memory-safe") {
            let q := mload(0x40)
            let n := shl(m, 16)
            mstore(q, mload(TS))
            calldatacopy(add(q, 0x20), p, n)
            mstore(TS, keccak256(q, add(n, 0x20)))
            mstore(TP, add(p, n))
        }
    }

    /// @dev value of the last vector, 2^m elements at p, at the point r: blocks of 16 elements first
    function _last(uint256 p, uint256 r, uint256 m) private pure returns (uint256) {
        unchecked {
            uint256 n = 1 << (m - 4);
            uint256 out = F.alloc(n);
            _wide(p, 256, n, out, F.eqSplit(r + 32 * (m - 4), 4), 16);
            return F.dotp(F.eqTable(r, m - 4, 1), out, n);
        }
    }

    /// @dev x times 1, X, X^2, X^3, canonical
    function _powersOfX(uint256 co, uint256 x) private pure {
        assembly ("memory-safe") {
            for { let e := add(co, 0x80) } lt(co, e) { co := add(co, 0x20) } { mstore(co, x) x := or(shl(64, x), mod(mul(3, shr(192, x)), P)) }
        }
    }

    // ---------------------------------------------------------------- the end

    /// @dev Factors 1 - a + a x^(2^j), three at a time, as polynomials of degree 7 in x^(2^j): canonical coefficients, 8 words per triple, for n variables, the
    /// last of which is at `a`. The last triple may lack variables; that only makes coefficients zero
    function _triples(uint256 a, uint256 n) private pure returns (uint256 t) {
        unchecked {
            uint256 k = (n + 2) / 3;
            t = F.alloc(8 * k);
            for (uint256 i = 0; i < k; i++) {
                uint256 o = t + 256 * i;
                F.st(o, 1);
                for (uint256 j = 0; j < 3; j++) {
                    uint256 x = 3 * i + j < n ? F.ld(a - 32 * (3 * i + j)) : 0;
                    for (uint256 q = 0; q < 1 << j; q++) { uint256 y = F.at(o, q); uint256 z = F.mul(x, y); F.set(o, q + (1 << j), z); F.set(o, q, F.red(F.sub(y, z))); }
                }
            }
            _canon(t, 8 * k);
        }
    }

    /// @dev sum over i < n of k^(i + 1) times the product of the factors of np triples at xs[i]
    function _positions(uint256 xs, uint256 n, uint256 k, uint256 triples, uint256 np) private pure returns (uint256 acc) {
        if (n == 0) return 0;
        assembly ("memory-safe") {
            function rd(x) -> r { r := sub(x, mul(and(shr(31, mul(and(shr(31, x), mload(M33)), 2164392967)), mload(M33)), P)) }
            function times(a, b) -> r {
                let h := mulmod(and(shr(16, a), mload(M48)), b, not(2))
                r := rd(add(add(mulmod(and(a, mload(M16)), b, not(2)), shl(16, and(h, mload(M15)))), mul(and(shr(15, h), mload(M49)), 0xffffff)))
            }
            let e := add(triples, shl(8, np))
            for { let p := add(xs, shl(5, n)) } gt(p, xs) {} {
                p := sub(p, 0x20)
                let y := mload(p)
                let z := 1
                for { let t := triples } lt(t, e) { t := add(t, 0x100) } {
                    let y2 := mulmod(y, y, P)
                    let y4 := mulmod(y2, y2, P)
                    let u := rd(add(add(mload(t), mul(mload(add(t, 0x20)), y)), add(mul(mload(add(t, 0x40)), y2), mul(mload(add(t, 0x60)), mulmod(y2, y, P)))))
                    // the upper four: their polynomial in y, times y^4
                    u := add(u, rd(add(add(mul(mload(add(t, 0x80)), y4), mul(mload(add(t, 0xa0)), mulmod(y4, y, P))), add(mul(mload(add(t, 0xc0)), mulmod(y4, y2, P)), mul(mload(add(t, 0xe0)), mulmod(y4, mulmod(y2, y, P), P))))))
                    z := times(z, u)
                    y := mulmod(y4, y4, P)
                }
                acc := times(k, add(acc, z))
            }
        }
    }

    /// @dev eq of the first k coordinates of the final point and the bits of i
    function _top(uint256 pt, uint256 k, uint256 i) private pure returns (uint256 r) {
        unchecked { r = 1; for (uint256 j = 0; j < k; j++) { uint256 x = F.at(pt, j); r = F.mul((i >> (k - 1 - j)) & 1 == 1 ? x : F.red(F.sub(1, x)), r); } }
    }

    function _final(V memory v, Sh memory s, address target) private view returns (bool) {
        unchecked {
            uint256 total; uint256 a; uint256 d;
            {
                bool ok;
                (ok, total, a, d) = _arithmetic(v, s, target);
                if (!ok) return false;
            }
            uint256 end = v.pt + 32 * v.np;
            uint256 top = _top(v.pt, v.np - s.lc, 0);
            uint256 topD = _top(v.pt, v.np - v.lcD, 1 << (s.lc - v.lcD));
            // value of the weights of all claims at the final point
            a += F.mul(v.tauN, _weightPoints(v, s, end)) + _mask(v, s, end);
            uint256 f = F.mul(top, F.red(a)) + F.mul(F.smul(topD, F.pow2(-int256(s.K0 - v.kD))), d);
            uint256 q = v.sets;
            for (uint256 i = 0; i < v.ns; i++) {
                uint256 n = F.at(q, 2);
                uint256 x = _positions(F.ld(q), F.at(q, 1), F.at(q, 3), _triples(end - 32, n), (n + 2) / 3);
                f += i == 0 ? F.mul(top, x) : i == 1 ? F.mul(F.mul(topD, F.at(q, 4)), x) : x;
                q += 160;
            }
            total = F.red(total + v.sm + F.mul(v.tauN, _horner(v.yw, v.nw, v.tau)));
            uint256 bad = _at(BAD) & 0x0000000100000000000000010000000000000001000000000000000100000000;
            bad |= _at(BP) & 0x8000000080000000800000008000000080000000800000008000000080000000;
            return bad == 0 && F.canon(F.mul(v.ca, total) + v.cb) == F.canon(F.mul(F.red(f), v.vv));
        }
    }

    struct Q { uint256 lo; uint256 hi; uint256 nl; uint256 nh; uint256 all; uint256 er; uint256 n; uint256 one; }

    /// @dev Weight positions: weight x^j on cell j of the folded weights, rows2 rows of DU units. Within a row the sum over cells is a product
    /// over their bits, less the block of 8 units at the end that holds random cells
    function _weightPoints(V memory v, Sh memory s, uint256 end) private pure returns (uint256 acc) {
        unchecked {
            Q memory q;
            (q.nl, q.nh) = (s.ub + 3, s.lc - s.ub - 3);
            (q.lo, q.hi) = (_triples(end - 32, q.nl), _triples(end - 32 - 32 * q.nl, q.nh));
            uint256 a = 1;                                                // all high bits set
            for (uint256 j = 0; j < q.nh; j++) a = F.mul(F.ld(end - 32 * (s.lc - j)), a);
            (q.all, q.er, q.n, q.one) = (F.canon(a), v.er + 32 * s.rowsA, s.rows2, F.alloc(1));
            uint256 tau = v.tau;
            for (uint256 p = v.xw + 32 * v.nw; p > v.xw;) { p -= 32; acc = F.mul(tau, acc + _weightPoint(q, F.ld(p))); }
        }
    }

    function _weightPoint(Q memory q, uint256 x) private pure returns (uint256) {
        unchecked {
            uint256 one = q.one;
            F.st(one, x);
            uint256 z = _positions(one, 1, 1, q.lo, (q.nl + 2) / 3);
            uint256 g = 1;                                                // x^(cells of a row)
            {
                uint256 y;
                (uint256 nl, uint256 nh) = (q.nl, q.nh);
                assembly ("memory-safe") {
                    for {} nl { nl := sub(nl, 1) } { x := mulmod(x, x, P) }
                    y := x
                    for {} nh { nh := sub(nh, 1) } { g := mulmod(g, y, P) y := mulmod(y, y, P) }
                }
            }
            F.st(one, x);
            z = F.mul(z, F.sub(_positions(one, 1, 1, q.hi, (q.nh + 2) / 3), F.red(q.all * g)));
            return F.mul(z, _powers(q.er, q.n, g));
        }
    }

    /// @dev sum over r < n of er[r] g^r, er canonical
    function _powers(uint256 er, uint256 n, uint256 g) private pure returns (uint256 r) {
        unchecked {
            uint256 g2 = mulmod(g, g, P);
            if (n & 1 == 1) { n--; r = F.at(er, n); }
            for (; n != 0; n -= 2) r = F.red(r * g2 + F.at(er, n - 1) * g + F.at(er, n - 2));
        }
    }

    /// @dev the first 16 random cells of every row enter with weights that are powers of zeta
    function _mask(V memory v, Sh memory s, uint256 end) private pure returns (uint256 r) {
        unchecked {
            uint256 n = s.rowsA + s.rows2 + 1;
            uint256 e = F.eqTable(end - 128, 2, 1);                       // cells of 4 elements
            uint256 k = 1;
            for (uint256 m = 0; m < 4; m++) { k = F.mul(v.zeta, k); r += F.mul(F.at(e, m), _horner(v.er, n, k)); }
            e = F.eqTable(end - 64, 2, 1);
            uint256 x = F.red(F.times_x(F.at(e, 3)) + F.at(e, 2));
            x = F.red(F.times_x(x) + F.at(e, 1));
            x = F.red(F.times_x(x) + F.ld(e));
            r = F.mul(F.mul(x, F.red(r)), F.zeros(end - 32 * s.ub, s.ub - 4));
            r = F.mul(_top(end - 32 * s.lc, s.lc - s.ub, s.DU), r);
        }
    }

    /// @dev the call to `target`
    function _arithmetic(V memory v, Sh memory s, address target) private view returns (bool ok, uint256 total, uint256 a, uint256 d) {
        unchecked {
            uint256 m = 16 * (6 + (s.n - 1) * (3 * s.n + 8) / 2 + 21 + 2 * s.n1 + 4 * (s.nb + s.ub) + 31 + 1);    // bytes before the second commitment
            uint256 o = _at(0x40);
            F.st(o, uint256(bytes32(ISpotAlgebra.eval.selector)));
            uint256 q = o + 4;
            uint256 p = q + 96;
            uint256 len = _at(IM);
            F.st(q, 96); F.st(p, len);
            assembly ("memory-safe") { mcopy(add(p, 0x20), SHAPE, len) }
            p += 32 + len;
            F.set(q, 1, p - q);
            len = v.wn - v.w;
            F.st(p, len >> 5);
            { uint256 w = v.w; assembly ("memory-safe") { mcopy(add(p, 0x20), w, len) } }
            p += 32 + len;
            F.set(q, 2, p - q);
            uint256 ni = 4 * Shape.count(s.L);
            len = ni + 256 + m + 16 * (3 * s.k3 + 3);
            F.st(p, len);
            p += 32;
            {
                (uint256 key, uint256 rot, uint256 msgs, uint256 trip) = (v.key, v.rot, v.msgs, v.trip);
                assembly ("memory-safe") {
                    calldatacopy(p, key, ni)
                    calldatacopy(add(p, ni), rot, 0x100)
                    p := add(p, add(ni, 0x100))
                    calldatacopy(p, msgs, m)
                    calldatacopy(add(p, m), trip, sub(len, add(ni, add(m, 0x100))))
                    p := add(p, sub(len, add(ni, 0x100)))
                }
            }
            bytes4 no = BadProof.selector;
            assembly ("memory-safe") {
                ok := staticcall(gas(), target, o, sub(p, o), 0, 0x40)
                switch ok
                case 0 {
                    returndatacopy(0, 0, returndatasize())
                    if iszero(and(eq(returndatasize(), 4), eq(shr(224, mload(0)), shr(224, no)))) { revert(0, returndatasize()) }
                }
                default { if iszero(eq(returndatasize(), 0x60)) { revert(0, 0) } total := mload(0) a := mload(0x20) }
            }
            if (ok) assembly ("memory-safe") { returndatacopy(0, 0x40, 0x20) d := mload(0) }
        }
    }
}
