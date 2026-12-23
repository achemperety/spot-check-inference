// SPDX-License-Identifier: MIT
pragma solidity 0.8.28;

/// @title StepVM
/// @notice Recomputes one element of one tape tensor from Merkle-opened operands. Stateless and model-agnostic: what
/// to compute comes from a 96-byte directory entry that the model root commits to.
/// @dev proof = traceRoot | tapeRoot | tokenRoot | ctx | leafHash            (preimage of the input commitment)
///            | dirRoot | params                                             (preimage of the model root)
///            | entry index (2) | entry (96) | directory path                (which rule applies to the slot)
///            | disputed leaf | operand leaves, each followed by its path    (in the order the rule reads them)
/// ctx = unit(8) layer(8) group(8) .. t(32) n(32) slot(32) lane(32). Lane 0xffffffff asks for the
/// length in bytes that the leaf must have (0 for a slot this unit does not use).
/// Every definite defect of a proof reverts with `BadProof`, so the adapter can tell it from running out of gas.
contract StepVM {
    error BadProof();

    uint256 internal constant LENGTH = 0xffffffff;
    uint256 internal constant KV = 1;
    uint256 internal constant AO = 2;
    uint256 internal constant HF = 4;
    uint256 internal constant OUT = 8;
    uint256 internal constant COL = 7;

    struct E {
        uint256 kind; uint256 mask; uint256 layer; uint256 bits; uint256 lg; uint256 base; uint256 leaves; uint256 n;
        int256 s0; int256 s1; uint256 p0; uint256 p1; uint256 dep; uint256 cb; uint256 cl;
        uint256 aBase; uint256 aBits; uint256 aLg; uint256 bBase; uint256 bBits; uint256 bLg; bytes32 croot;
    }

    struct S {
        uint256 cur; bytes32 traceRoot; bytes32 tapeRoot; bytes32 tokenRoot;
        uint256 unit; uint256 layer; uint256 g; uint256 t; uint256 n; uint256 slot;
        uint256 own; uint256 lastSlot; uint256 lastPtr;
        uint256 L; uint256 kv; uint256 lam; uint256 D; uint256 d; uint256 gd; uint256 hd; uint256 tau;
    }

    /// @return v the true value of the element that `commitment` names, sign-extended
    function exec(bytes32 vk, bytes32 commitment, bytes calldata pf) external pure returns (int256 v) {
        unchecked {
            if (pf.length < 322) revert BadProof();
            if (keccak256(pf[0:160]) != commitment || keccak256(pf[160:224]) != vk) revert BadProof();
            S memory s;
            E memory e;
            uint256 lane;
            bytes32 leafHash;
            {
                uint256 o;
                uint256 ctx;
                uint256 pr;
                assembly ("memory-safe") { o := pf.offset ctx := calldataload(add(o, 96)) pr := calldataload(add(o, 192)) }
                s.traceRoot = _cd(o);
                s.tapeRoot = _cd(o + 32);
                s.tokenRoot = _cd(o + 64);
                leafHash = _cd(o + 128);
                s.unit = ctx >> 248;
                s.layer = (ctx >> 240) & 0xff;
                s.g = (ctx >> 232) & 0xff;
                s.t = (ctx >> 96) & 0xffffffff;
                s.n = (ctx >> 64) & 0xffffffff;
                s.slot = (ctx >> 32) & 0xffffffff;
                lane = ctx & 0xffffffff;
                s.hd = (pr >> 32) & 0xffff;
                s.gd = (pr >> 48) & 0xffffffff;
                s.d = (pr >> 80) & 0xffffffff;
                s.D = (pr >> 120) & 0xff;
                s.lam = (pr >> 128) & 0xff;
                s.kv = (pr >> 136) & 0xff;
                s.L = (pr >> 144) & 0xff;
                s.tau = 1;
                while (4 ** s.tau < s.n) ++s.tau;
                s.lastSlot = type(uint256).max;
                s.cur = o + 224;
                _entry(s, e, _cd(o + 160), (pr >> 112) & 0xff);
            }
            bool used = _covers(s, e);
            bool wide = e.lg == 0 && e.bits == 10;
            uint256 len = wide ? _wideLen(s) : (e.bits << e.lg) >> 3;
            if (lane == LENGTH) {
                if (s.cur != _end(pf)) revert BadProof();
                return used ? int256(len) : int256(0);
            }
            if (!used || lane >= (wide ? s.gd + 4 : 1 << e.lg)) revert BadProof();
            s.own = _take(s, len);
            if (_hash(s.own, len) != leafHash) revert BadProof();
            uint256 k = s.slot - e.base;
            if (wide || (k << e.lg) + lane < e.n) v = _value(s, e, k, lane, (k << e.lg) + lane);
            if (s.cur != _end(pf)) revert BadProof();
        }
    }

    // ------------------------------------------------------------------ directory

    function _entry(S memory s, E memory e, bytes32 dirRoot, uint256 depth) private pure {
        unchecked {
            uint256 idx = uint256(_cd(s.cur)) >> 240;
            s.cur += 2;
            uint256 p = _take(s, 96);
            if (_fold2(s, _hash(p, 96), idx, depth) != dirRoot) revert BadProof();
            uint256 w;
            uint256 o;
            bytes32 r;
            assembly ("memory-safe") { w := mload(p) o := mload(add(p, 32)) r := mload(add(p, 64)) }
            e.kind = w >> 248;
            e.mask = (w >> 240) & 0xff;
            e.layer = (w >> 232) & 0xff;
            e.bits = (w >> 224) & 0xff;
            e.lg = (w >> 216) & 0xff;
            e.base = (w >> 184) & 0xffffffff;
            e.leaves = (w >> 152) & 0xffffffff;
            e.n = (w >> 120) & 0xffffffff;
            e.s0 = int256(int16(uint16(w >> 104)));
            e.s1 = int256(int16(uint16(w >> 88)));
            e.p0 = (w >> 56) & 0xffffffff;
            e.p1 = (w >> 24) & 0xffffffff;
            e.dep = (w >> 16) & 0xff;
            e.cb = (w >> 8) & 0xff;
            e.cl = w & 0xff;
            e.aBase = o >> 224;
            e.aBits = (o >> 216) & 0xff;
            e.aLg = (o >> 208) & 0xff;
            e.bBase = (o >> 176) & 0xffffffff;
            e.bBits = (o >> 168) & 0xff;
            e.bLg = (o >> 160) & 0xff;
            e.croot = r;
        }
    }

    /// @dev Rejects an entry that does not describe the slot for this unit; says whether the slot is in use.
    function _covers(S memory s, E memory e) private pure returns (bool) {
        unchecked {
            if (s.slot < e.base || s.slot >= e.base + e.leaves) revert BadProof();
            if (e.mask == COL) return s.unit != OUT && (s.unit == HF || e.layer <= s.layer);
            if (e.mask & s.unit == 0) revert BadProof();
            if (e.layer != 255 && e.layer != (s.unit <= AO ? s.layer : 0)) revert BadProof();
            return e.kind != 27;
        }
    }

    // ------------------------------------------------------------------ the rules

    function _value(S memory s, E memory e, uint256 k, uint256 ln, uint256 i) private pure returns (int256) {
        unchecked {
            uint256 kd = e.kind;
            if (kd == 3) return _dot(s, e, ln, i);
            if (kd == 4) { // REQ: saturating shift of a final accumulator
                int256 acc = _a(s, e, (i << e.p0) + e.p1 - 1);
                int256 sh = _b(s, e, uint256(e.s1));
                uint256 ci = i + (e.s0 != 0 ? s.g * s.hd : 0);
                return _sat(_rs(acc, _const(s, e, ci) - sh), e.bits);
            }
            if (kd == 5) return _sat(_rs(_a(s, e, i), e.s0) + _b(s, e, i), e.bits); // ADD
            if (kd == 9) return _map(s, e, k, ln, i);
            if (kd == 6) return _minmax(s, e, i);
            if (kd == 10) { // LUT: table[a] * b
                uint256 j = uint256(_a(s, e, i) + 512);
                int256 u = _b(s, e, i);
                return _sat(_const(s, e, j) * u, 20);
            }
            if (kd == 11 || kd == 12) return _had(s, e, kd, i);
            if (kd == 1) return _copyO(s, e, i);
            if (kd == 2) { // EMB
                uint256 p = _take(s, 128);
                if (_fold4(s, _hash(p, 128), s.t >> 5, _tokDepth(s.n + 1)) != s.tokenRoot) revert BadProof();
                return _const(s, e, uint256(_lane(p, 32, s.t & 31)) * s.d + i);
            }
            if (kd == 7) { // SQ: running sum of squares of the truncated row
                uint256 x = _aLeaf(s, e, i);
                int256 sh = _minshift(_b(s, e, 2 * e.p0 - 2), _b(s, e, 2 * e.p0 - 1), 10);
                int256 acc = i == 0 ? int256(0) : _self(s, e, i - 1);
                uint256 bits = e.aBits;
                uint256 end = bits << e.aLg;
                int256 half = sh > 0 ? int256(1 << uint256(sh - 1)) : int256(0);
                assembly ("memory-safe") {
                    let r := sub(256, bits)
                    for { let o := 0 } lt(o, end) { o := add(o, bits) } {
                        let q := sar(sh, add(half, sar(r, shl(and(o, 7), mload(add(x, shr(3, o)))))))
                        acc := add(acc, mul(q, q))
                    }
                }
                return acc;
            }
            if (kd == 8) return _normPar(s, e, i);
            if (kd == 13) return _minshift(_a(s, e, 2 * e.p0 * (i + 1) - 2), _a(s, e, 2 * e.p0 * (i + 1) - 1), 10); // SH
            if (kd == 14) { // ROPE
                uint256 j = i & 63;
                int256 y0 = _a(s, e, i);
                int256 y1 = _a(s, e, i ^ 32);
                uint256 c = _constLeaf(s, e, s.t);
                return _sat(_rs(y0 * _lane(c, 12, j) + (j >= 32 ? y1 : -y1) * _lane(c, 12, 64 + j), e.s0), 12);
            }
            return _value2(s, e, k, ln, i);
        }
    }

    function _value2(S memory s, E memory e, uint256 k, uint256 ln, uint256 i) private pure returns (int256 v) {
        unchecked {
            uint256 kd = e.kind;
            uint256 lo = i & ((1 << e.p0) - 1);
            if (kd == 15) { // SCORE: query row times one committed key
                if (lo > s.t) return 0;
                uint256 x = _aLeaf(s, e, i >> e.p0);
                uint256 len = s.hd * 12 / 8;
                uint256 p = _take(s, len);
                _trace(s, _hash(p, len), _slotKV(s, 0, (i >> e.p0) / e.p1, lo));
                for (uint256 j; j < 64; ++j) v += _lane(x, 12, j) * _lane(p, 12, j);
                return v;
            }
            if (kd == 16) { // MX: running maximum over the keys s <= t
                v = type(int256).min;
                if (lo != 0) v = _self(s, e, i - 1);
                if (32 * lo <= s.t) {
                    uint256 x = _aLeaf(s, e, i);
                    for (uint256 j; j < 32 && 32 * lo + j <= s.t; ++j) { int256 q = _lane(x, 32, j); if (q > v) v = q; }
                }
                return v;
            }
            if (kd == 17) { // EXP
                if (lo > s.t) return 0;
                int256 A = _a(s, e, i);
                int256 M = _b(s, e, ((i >> e.p0) + 1) * _perHead(e) - 1);
                int256 j = _rs(A - M, e.s0);
                j = j < -4095 ? int256(-4095) : j > 0 ? int256(0) : j;
                return _const(s, e, uint256(j + 4095));
            }
            if (kd == 18) { // TT: running sum
                uint256 x = _aLeaf(s, e, i);
                for (uint256 j; j < 64; ++j) v += _lane(x, 16, j);
                if (lo != 0) v += _self(s, e, i - 1);
                return v;
            }
            if (kd == 19) { // PROB
                int256 x = _a(s, e, i);
                int256 tot = _b(s, e, ((i >> e.p0) + 1) * (_perHead(e) >> 1) - 1);
                if (tot <= 0) revert BadProof();
                return (8192 * x + tot) / (2 * tot);
            }
            if (kd == 20) return _mix(s, e, i, lo);
            if (kd == 21) return _a(s, e, ((i + 1) << e.p0) - 1); // LAST
            if (kd == 22) { // SOG: largest group shift and the first group that needs it
                uint256 x = _aLeaf(s, e, 0);
                uint256 at;
                v = _lane(x, 32, 0);
                for (uint256 j = 1; j < e.p0; ++j) { int256 q = _lane(x, 32, j); if (q > v) { v = q; at = j; } }
                return i == 0 ? v : int256(at);
            }
            if (kd == 23) { // OUTO: attention output leaf in the trace's format
                if (ln >= s.gd + 2) return 0;
                if (ln >= s.gd) return _b(s, e, ln - s.gd);
                int256 x = _a(s, e, k * s.gd + ln);
                return _sat(_rs(x, _b(s, e, 0)), 10);
            }
            if (kd == 24) { // LMSH
                int256 acc = _a(s, e, (i << e.p0) + e.p1 - 1);
                return acc << uint256(_const(s, e, i));
            }
            if (kd == 25) return _argmax(s, e, i);
            if (kd == 26) return _a(s, e, 2 * e.p0 - 1); // TOK
            revert BadProof();
        }
    }

    /// @dev Lanes per head of the running maximum (32 keys each): 2^(p0 - 5).
    function _perHead(E memory e) private pure returns (uint256) { unchecked { return 1 << (e.p0 - 5); } }

    function _dot(S memory s, E memory e, uint256 ln, uint256 i) private pure returns (int256 v) {
        unchecked {
            uint256 c = i & ((1 << e.p0) - 1);
            if (c >= e.p1) return 0;
            uint256 r = (i >> e.p0) + (e.s0 != 0 ? s.g * s.hd : 0);
            uint256 w = _constLeaf(s, e, (r << e.p0) + c);
            uint256 x = _aLeaf(s, e, c);
            // 10-bit lanes: 24 of them fill 30 bytes, so one word load per operand serves 24 terms
            uint256 cnt = 1 << e.cl;
            assembly ("memory-safe") {
                for {} gt(cnt, 23) { cnt := sub(cnt, 24) } {
                    let a := mload(w)
                    let b := mload(x)
                    for { let h := 0 } lt(h, 240) { h := add(h, 40) } {
                        v := add(v, mul(sar(246, shl(h, a)), sar(246, shl(h, b))))
                        let h1 := add(h, 10)
                        v := add(v, mul(sar(246, shl(h1, a)), sar(246, shl(h1, b))))
                        h1 := add(h, 20)
                        v := add(v, mul(sar(246, shl(h1, a)), sar(246, shl(h1, b))))
                        h1 := add(h, 30)
                        v := add(v, mul(sar(246, shl(h1, a)), sar(246, shl(h1, b))))
                    }
                    w := add(w, 30)
                    x := add(x, 30)
                }
                let a := mload(w)
                let b := mload(x)
                for { let o := 0 } cnt { cnt := sub(cnt, 1) o := add(o, 10) } { v := add(v, mul(sar(246, shl(o, a)), sar(246, shl(o, b)))) }
            }
            if (c != 0) v += _lane(s.own, 32, ln - 1);
        }
    }

    function _map(S memory s, E memory e, uint256 k, uint256 ln, uint256 i) private pure returns (int256) {
        unchecked {
            if (e.s0 == 2) {
                if (ln >= s.gd) return 0;
                i = k * s.gd + ln;
            }
            int256 x = _a(s, e, i);
            if (e.s0 == 1) return _sat(_rs(x, _b(s, e, 0)), 10);
            x *= _b(s, e, 0);
            return _sat(_rs(x, _b(s, e, 1)), 10);
        }
    }

    function _minmax(S memory s, E memory e, uint256 i) private pure returns (int256 v) {
        unchecked {
            uint256 x = _aLeaf(s, e, i >> 1);
            uint256 bits = e.aBits;
            uint256 end = bits << e.aLg;
            bool isMin = i & 1 == 1;
            v = _lane(x, bits, 0);
            assembly ("memory-safe") {
                let r := sub(256, bits)
                for { let o := bits } lt(o, end) { o := add(o, bits) } {
                    let q := sar(r, shl(and(o, 7), mload(add(x, shr(3, o)))))
                    if xor(isMin, sgt(q, v)) { v := q } // for the minimum, an equal value may replace itself
                }
            }
            if ((i >> 1) % e.p0 != 0) {
                int256 p = _self(s, e, i - 2);
                if (isMin ? p < v : p > v) v = p;
            }
        }
    }

    /// @dev (mantissa, shift, exponent) of the RMS normalisation. mant = round(sqrt(d / S) * 2^(8 - j)), exact.
    function _normPar(S memory s, E memory e, uint256 i) private pure returns (int256) {
        unchecked {
            int256 mx = _a(s, e, 2 * e.p0 - 2);
            int256 mn = _a(s, e, 2 * e.p0 - 1);
            int256 q = _b(s, e, e.p0 - 1);
            uint256 sq = q < 1 ? 1 : uint256(q);
            uint256 up; // 4^up * sq <= d
            uint256 dn; // sq <= d * 4^dn
            while ((sq << (2 * (up + 1))) <= s.d) ++up;
            while (sq > (s.d << (2 * dn))) ++dn;
            uint256 P4 = s.d << (2 * (9 + dn) - 2 * up);
            uint256 lo = 256;
            uint256 hi = 512;
            while (lo < hi) {
                uint256 m = (lo + hi + 1) >> 1;
                if ((2 * m - 1) * (2 * m - 1) * sq <= P4) lo = m;
                else hi = m - 1;
            }
            if (i == 0) return int256(lo);
            int256 sh = _minshift(mx * int256(lo), mn * int256(lo), 10);
            if (i == 1) return sh;
            return int256(up) - int256(dn) - 8 - _minshift(mx, mn, 10) + sh;
        }
    }

    /// @dev The 2^p0-point Hadamard transform as two stages of 32 and 2^(p0-5) signed terms.
    function _had(S memory s, E memory e, uint256 kd, uint256 i) private pure returns (int256 v) {
        unchecked {
            uint256 hb = e.p0 - 5;
            uint256 blk = (i >> e.p0) << e.p0;
            uint256 r = i & ((1 << e.p0) - 1);
            uint256 j;
            uint256 cnt;
            if (kd == 11) { j = r >> hb; cnt = 32; blk += (r & ((1 << hb) - 1)) << 5; }
            else { j = r >> 5; cnt = 1 << hb; blk += (r & 31) << hb; }
            uint256 x = _aLeaf(s, e, blk >> e.aLg);
            uint256 at = blk & ((1 << e.aLg) - 1);
            for (uint256 q; q < cnt; ++q) {
                uint256 a = q & j;
                int256 w = _lane(x, e.aBits, at + q);
                v += ((0x6996 >> (a & 15)) ^ (a >> 4)) & 1 == 1 ? -w : w;
            }
        }
    }

    function _copyO(S memory s, E memory e, uint256 i) private pure returns (int256) {
        unchecked {
            uint256 part = e.s0 != 0 ? 0 : i / s.gd;
            uint256 ln = e.s0 != 0 ? s.gd : i % s.gd;
            uint256 len = _wideLen(s);
            uint256 p = _take(s, len);
            _trace(s, _hash(p, len), ((e.p0 * 4 + 2) << (2 * s.tau + 2)) + 4 * s.t + part);
            return _lane(p, 10, ln);
        }
    }

    /// @dev Four keys' contribution to one element of the mix. Values are opened only where the probability is not 0.
    function _mix(S memory s, E memory e, uint256 i, uint256 c) private pure returns (int256 v) {
        unchecked {
            uint256 el = i >> e.p0;
            uint256 at = ((el >> 6) << (e.p0 + 2)) + 4 * c;
            uint256 x = _aLeaf(s, e, at >> 6);
            at &= 63;
            int256[4] memory p;
            int256 any;
            for (uint256 q; q < 4; ++q) { p[q] = _lane(x, 16, at + q); any |= p[q]; }
            if (any != 0) {
                bytes32[4] memory h;
                uint256 len = s.hd * 10 / 8;
                for (uint256 q; q < 4; ++q) {
                    if (p[q] != 0) {
                        uint256 vp = _take(s, len);
                        h[q] = _hash(vp, len);
                        v += p[q] * _lane(vp, 10, el & 63);
                    } else {
                        h[q] = _cd(s.cur);
                        s.cur += 32;
                    }
                }
                bytes32 node;
                assembly ("memory-safe") { node := keccak256(h, 128) }
                if (_fold4(s, node, _slotKV(s, 1, (el >> 6) / e.p1, 4 * c) >> 2, s.lam + s.tau + 1) != s.traceRoot) revert BadProof();
            }
            if (c != 0) v += _self(s, e, i - 1);
        }
    }

    function _argmax(S memory s, E memory e, uint256 i) private pure returns (int256) {
        unchecked {
            uint256 c = i >> 1;
            uint256 x = _aLeaf(s, e, c);
            uint256 cnt = e.p0 - 16 * c;
            if (cnt > 16) cnt = 16;
            int256 mx = _lane(x, 64, 0);
            uint256 at;
            for (uint256 j = 1; j < cnt; ++j) { int256 q = _lane(x, 64, j); if (q > mx) { mx = q; at = j; } }
            int256 ix = int256(16 * c + at);
            if (c != 0) {
                int256 pm = _self(s, e, 2 * c - 2);
                int256 pi = _self(s, e, 2 * c - 1);
                if (pm >= mx) { mx = pm; ix = pi; }
            }
            return i & 1 == 1 ? ix : mx;
        }
    }

    // ------------------------------------------------------------------ operands

    function _a(S memory s, E memory e, uint256 i) private pure returns (int256) {
        unchecked { return _lane(_aLeaf(s, e, i >> e.aLg), e.aBits, i & ((1 << e.aLg) - 1)); }
    }
    function _b(S memory s, E memory e, uint256 i) private pure returns (int256) {
        unchecked { return _lane(_leaf(s, e.bBase + (i >> e.bLg), (e.bBits << e.bLg) >> 3), e.bBits, i & ((1 << e.bLg) - 1)); }
    }
    function _self(S memory s, E memory e, uint256 i) private pure returns (int256) {
        unchecked { return _lane(_leaf(s, e.base + (i >> e.lg), (e.bits << e.lg) >> 3), e.bits, i & ((1 << e.lg) - 1)); }
    }
    function _aLeaf(S memory s, E memory e, uint256 k) private pure returns (uint256) {
        unchecked { return _leaf(s, e.aBase + k, (e.aBits << e.aLg) >> 3); }
    }

    /// @dev Contents of a tape leaf: the disputed one, the one opened last, or the next one in the proof.
    function _leaf(S memory s, uint256 slot, uint256 len) private pure returns (uint256 p) {
        if (slot == s.slot) return s.own;
        if (slot == s.lastSlot) return s.lastPtr;
        p = _take(s, len);
        if (_fold2(s, _hash(p, len), slot, s.D) != s.tapeRoot) revert BadProof();
        s.lastSlot = slot;
        s.lastPtr = p;
    }
    function _const(S memory s, E memory e, uint256 i) private pure returns (int256) {
        unchecked { return _lane(_constLeaf(s, e, i >> e.cl), e.cb, i & ((1 << e.cl) - 1)); }
    }
    function _constLeaf(S memory s, E memory e, uint256 slot) private pure returns (uint256 p) {
        unchecked {
            uint256 len = (e.cb << e.cl) >> 3;
            p = _take(s, len);
            if (slot >> e.dep != 0 || _fold2(s, _hash(p, len), slot, e.dep) != e.croot) revert BadProof();
        }
    }
    function _trace(S memory s, bytes32 h, uint256 slot) private pure {
        unchecked { if (_fold4(s, h, slot, s.lam + s.tau + 2) != s.traceRoot) revert BadProof(); }
    }
    function _slotKV(S memory s, uint256 w, uint256 g, uint256 key) private pure returns (uint256) {
        unchecked { return (((s.layer * 4 + w) * 4 + g) << (2 * s.tau)) + key; }
    }
    function _wideLen(S memory s) private pure returns (uint256) { unchecked { return s.gd * 10 / 8 + 5; } }
    function _tokDepth(uint256 tokens) private pure returns (uint256 k) {
        unchecked { while ((32 << (2 * k)) < tokens) ++k; }
    }

    // ------------------------------------------------------------------ arithmetic, hashing, calldata

    function _rs(int256 v, int256 k) private pure returns (int256) {
        unchecked { return k > 0 ? (v + int256(1 << uint256(k - 1))) >> uint256(k) : v << uint256(-k); }
    }
    function _sat(int256 v, uint256 bits) private pure returns (int256) {
        unchecked {
            int256 hi = int256(1 << (bits - 1)) - 1;
            return v > hi ? hi : v < -hi - 1 ? -hi - 1 : v;
        }
    }
    function _minshift(int256 mx, int256 mn, uint256 bits) private pure returns (int256 k) {
        unchecked {
            int256 hi = int256(1 << (bits - 1)) - 1;
            while (_rs(mx, k) > hi || _rs(mn, k) < -hi - 1) ++k;
        }
    }
    /// @dev Signed big-endian field `i` of `bits` bits at memory pointer `p`.
    function _lane(uint256 p, uint256 bits, uint256 i) private pure returns (int256 v) {
        assembly ("memory-safe") {
            let o := mul(bits, i)
            v := sar(sub(256, bits), shl(and(o, 7), mload(add(p, shr(3, o)))))
        }
    }
    function _cd(uint256 o) private pure returns (bytes32 r) { assembly ("memory-safe") { r := calldataload(o) } }
    function _end(bytes calldata pf) private pure returns (uint256 e) { assembly ("memory-safe") { e := add(pf.offset, pf.length) } }
    function _hash(uint256 p, uint256 len) private pure returns (bytes32 h) { assembly ("memory-safe") { h := keccak256(p, len) } }
    /// @dev Copy the next `len` proof bytes to fresh memory. Bytes past the calldata read as zero and fail their hash.
    function _take(S memory s, uint256 len) private pure returns (uint256 p) {
        uint256 c = s.cur;
        assembly ("memory-safe") {
            p := mload(0x40)
            calldatacopy(p, c, len)
            mstore(0x40, and(add(add(p, len), 63), not(31)))
        }
        unchecked { s.cur = c + len; }
    }
    function _fold2(S memory s, bytes32 h, uint256 slot, uint256 depth) private pure returns (bytes32) {
        uint256 c = s.cur;
        assembly ("memory-safe") {
            for { let e := add(c, shl(5, depth)) } lt(c, e) { c := add(c, 32) } {
                let j := shl(5, and(slot, 1))
                mstore(j, h)
                mstore(xor(j, 32), calldataload(c))
                h := keccak256(0, 64)
                slot := shr(1, slot)
            }
        }
        s.cur = c;
        if (slot != 0) revert BadProof();
        return h;
    }
    function _fold4(S memory s, bytes32 h, uint256 slot, uint256 depth) private pure returns (bytes32) {
        uint256 c = s.cur;
        assembly ("memory-safe") {
            let m := mload(0x40)
            for { let e := add(c, mul(96, depth)) } lt(c, e) { c := add(c, 96) } {
                let j := shl(5, and(slot, 3))
                calldatacopy(m, c, j)
                mstore(add(m, j), h)
                calldatacopy(add(m, add(j, 32)), add(c, j), sub(96, j))
                h := keccak256(m, 128)
                slot := shr(2, slot)
            }
        }
        s.cur = c;
        if (slot != 0) revert BadProof();
        return h;
    }
}
