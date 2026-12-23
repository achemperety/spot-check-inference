// SPDX-License-Identifier: MIT
pragma solidity 0.8.28;

import {F, BASE, SHAPE} from "./F.sol";
import {Sh, Shape, BadProof, Unsupported} from "./Shape.sol";
import {ISpotAlgebra} from "./ISpotAlgebra.sol";
import {AlgebraBase} from "./AlgebraBase.sol";

/// @title SpotAlgebra
/// @notice The arithmetic half of the verifier for one column of an integer LLM: from the challenges and the masked messages it computes
/// what the batched linear claim about the committed matrices is worth, and what its weights are at one random point.
/// @dev Pure apart from one call to `second`, a contract without state whose address is part of this code. `SpotAdapter` does the hashing,
/// the openings and the final comparison. All sums run over tables that are tensor products of two small ones, so nothing of the size of
/// the witness is ever written down. Claims and equations are numbered as in PROTOCOL.md, section 5. This half: input, tables, the claims
/// that come from the lookups (1, 2) and those about the request (26, 27, 58).
contract SpotAlgebra is AlgebraBase, ISpotAlgebra {
    address public immutable first;
    address public immutable second;

    constructor(address first_, address second_) { first = first_; second = second_; }

    function shape() external view {
        address to = first;
        assembly ("memory-safe") {
            calldatacopy(0, 4, calldatasize())
            let ok := staticcall(gas(), to, 0, sub(calldatasize(), 4), 0, 0)
            returndatacopy(0, 0, returndatasize())
            switch ok case 0 { revert(0, returndatasize()) } default { return(0, returndatasize()) }
        }
    }

    function eval(bytes calldata image, uint256[] calldata w, bytes calldata b) external view returns (uint256 total, uint256 a, uint256 d) {
        _first(image, w, b);
        address to = second;
        assembly ("memory-safe") {
            let p := mload(0x40)
            if iszero(staticcall(gas(), to, BASE, sub(p, BASE), p, 0x60)) { returndatacopy(0, 0, returndatasize()) revert(0, returndatasize()) }
            if iszero(eq(returndatasize(), 0x60)) { revert(0, 0) }
            total := mload(p) a := mload(add(p, 0x20)) d := mload(add(p, 0x40))
        }
    }

    function _first(bytes calldata image, uint256[] calldata w, bytes calldata b) internal pure returns (G memory g) {
        g = _start(image, b);
        _load(g, w, b.length, _offset(b));
        _tables(g);
        uint256 p;
        assembly ("memory-safe") { p := mload(0x40) }
        _lookups(g);
        _request(g);
        assembly ("memory-safe") { mstore(0x40, p) }                       // the second half needs none of what these two allocated
    }

    function _offset(bytes calldata b) private pure returns (uint256 o) { assembly ("memory-safe") { o := b.offset } }

    /// @dev the state is the first thing in memory from BASE on, the shape sits at SHAPE, everything else comes after it
    function _start(bytes calldata image, bytes calldata b) internal pure returns (G memory g) {
        F.init();
        G memory q;
        assembly ("memory-safe") {
            if or(iszero(eq(q, BASE)), gt(mload(0x40), SHAPE)) { revert(0, 0) }
            g := BASE
            calldatacopy(SHAPE, image.offset, image.length)
            mstore(0x40, add(SHAPE, and(add(image.length, 31), not(31))))
        }
        Sh memory s = g.s;
        assembly ("memory-safe") { s := SHAPE }
        g.s = s;
        _shifts(g, _offset(b));
    }

    function _shifts(G memory g, uint256 o) private pure {
        unchecked {
            uint256 L = g.s.L;
            uint256 p = F.alloc(7 * L);
            (g.half, g.rq, g.rk, g.pa, g.pos) = (p, p + 32 * L, p + 64 * L, p + 96 * L, p + 160 * L);
            for (uint256 l = 0; l < L; l++) {
                F.set(g.half, l, F.pow2(Shape.int_(o, Shape.FIX + 4 * L + l) - 1)); F.set(g.rq, l, F.pow2(Shape.int_(o, Shape.FIX + 2 * L + l))); F.set(g.rk, l, F.pow2(Shape.int_(o, Shape.FIX + 3 * L + l)));
            }
            for (uint256 m = 0; m < 2 * L; m++) { int256 v = Shape.int_(o, Shape.FIX + m); F.set(g.pa, m, F.pow2(v > 0 ? v : -v)); if (v > 0) F.set(g.pos, m, 1); }
        }
    }

    // ---------------------------------------------------------------- input

    function _load(G memory g, uint256[] calldata w, uint256 len, uint256 o) internal pure {
        unchecked {
            Sh memory s = g.s; assembly ("memory-safe") { s := SHAPE }
            (g.nw, g.t, g.tok, g.next, g.out, g.np, g.nF) = (w[0], w[1], w[2], w[3], w[4], w[5], w[6]);
            uint256 n = s.n;
            uint256 n2 = s.nb + s.ub;
            uint256 nc = 3 + (n - 1) * (n + 4) / 2 + 1 + s.n1 + 2 + n2 + 2 + 2 * s.k3 + 1 + s.K0;
            if (w.length != 7 + nc + g.nF) revert BadProof();
            uint256 p = F.alloc(nc + g.nF);
            assembly ("memory-safe") { calldatacopy(p, add(w.offset, 0xe0), shl(5, sub(w.length, 7))) }
            (g.al, g.g1, g.c) = (F.at(p, 0), F.at(p, 1), p + 64);
            g.g2 = F.mul(g.g1, g.g1); g.g3 = F.mul(g.g2, g.g1); g.g4 = F.mul(g.g3, g.g1);
            uint256 q = p + 32 * (3 + (n - 1) * (n + 4) / 2);
            {                                                             // point of the lookup argument: the last line challenge, then the last layer's point
                uint256 z = F.alloc(n);
                F.st(z, F.ld(q - 32));
                for (uint256 i = 1; i < n; i++) F.set(z, i, F.ld(q - 32 * (n + 1 - i)));
                g.z = z; g.zl = z + 32 * (n - s.ub);
            }
            g.kap = F.ld(q); g.s1 = q + 32; q += 32 * (1 + s.n1);
            g.om = F.ld(q);
            g.be = F.alloc(9);
            F.st(g.be, 1);
            for (uint256 i = 1; i < 9; i++) F.set(g.be, i, F.mul(F.ld(q + 32), F.at(g.be, i - 1)));
            g.s2 = q + 64; g.s2l = g.s2 + 32 * s.nb; q = g.s2 + 32 * n2;
            (g.ch, g.th, g.zt) = (F.ld(q), F.at(q, 1), q + 64);
            g.rt = g.zt + 32 * s.k3; q = g.rt + 32 * s.k3;
            g.rho = q + 32; g.fin = g.rho + 32 * s.K0;
            g.sl = g.fin + 32 * (g.nF - s.ub);
            g.NC = 60 + g.out;
            // powers of tau: claims, then (after one for every opened weight position) equations
            uint256 tau = F.ld(q);
            uint256 ne = n + 12;
            g.tp = F.alloc(g.NC + 1 + ne);
            uint256 v = 1;
            for (uint256 i = 0; i <= g.NC; i++) { F.set(g.tp, i, v); v = F.mul(tau, v); }
            for (uint256 i = 0; i < g.nw; i++) v = F.mul(tau, v);
            for (uint256 i = 0; i < ne; i++) { F.set(g.tp, g.NC + 1 + i, v); v = F.mul(tau, v); }
            g.A = F.alloc(62); g.D = F.alloc(62); g.V = F.alloc(62); g.X = F.alloc(s.NP);
            g.id1 = 6 + (n - 1) * (3 * n + 8) / 2;
            g.id2 = g.id1 + 21 + 2 * s.n1 + 4 * n2;
            _messages(g, len, o);
        }
    }

    function _messages(G memory g, uint256 len, uint256 o) private pure {
        unchecked {
            Sh memory s = g.s; assembly ("memory-safe") { s := SHAPE }
            uint256 b = o + 4 * Shape.count(s.L);
            g.rot = b;
            b += 256;
            uint256 m = g.id2 + 31;                                       // messages before the second commitment
            if (len != 4 * Shape.count(s.L) + 256 + 16 * (m + 1 + 3 * s.k3 + 3)) revert BadProof();
            uint256 bad = _unpack(b, g.X, g.id1);
            b += 16 * g.id1;
            uint256 kt = F.alloc(1);
            bad |= _unpack(b, kt, 1);
            g.Kt = F.ld(kt);
            bad |= _unpack(b + 16, g.X + 32 * g.id1, m - g.id1);
            b += 16 * (m + 1 - g.id1);
            bad |= _unpack(b, g.X + 32 * (m + 6), 3 * s.k3);
            g.v3 = F.alloc(3);
            bad |= _unpack(b + 48 * s.k3, g.v3, 3);
            if (bad & 0x0000000100000000000000010000000000000001000000000000000100000000 != 0) revert BadProof();
        }
    }

    /// @dev n elements of 16 bytes to words; bit 32 of a lane of the result tells that some coefficient was not below p
    function _unpack(uint256 o, uint256 p, uint256 n) private pure returns (uint256 bad) {
        assembly ("memory-safe") {
            for { let e := add(p, shl(5, n)) } lt(p, e) { p := add(p, 0x20) } {
                let x := calldataload(o)
                x := or(shr(192, x), and(x, 0x0000000000000000ffffffffffffffff00000000000000000000000000000000))
                x := or(and(shr(32, x), 0x00000000000000000000000000ffffffff000000000000000000000000ffffffff), shl(64, and(x, 0x00000000000000000000000000ffffffff000000000000000000000000ffffffff)))
                mstore(p, x)
                bad := or(bad, add(x, 0x0000000080ffffff0000000080ffffff0000000080ffffff0000000080ffffff))
                o := add(o, 0x10)
            }
        }
    }

    // ---------------------------------------------------------------- tables

    function _tables(G memory g) internal pure {
        unchecked {
            Sh memory s = g.s; assembly ("memory-safe") { s := SHAPE }
            uint256 nu = s.n - s.ub;
            uint256 t5 = F.eqTable(g.s2 + 32 * (s.nb - 5), 5, 1);          // low table shared by the arrays of stage 2
            {                                                             // weights of the lookup units
                uint256 hi = F.eqTable(g.z, nu - 5, 1);
                uint256 lo = F.eqTable(g.z + 32 * (nu - 5), 5, 1);
                (g.W.hi, g.W.lo, g.W.lb) = (hi, lo, 5);
                (g.Ws.er, g.Ws.s, g.Ws.w) = (hi, F.split(lo, 32), 32);
                g.PA = _sums(hi, 1 << (nu - 5)); g.PB = _sums(lo, 32);
                uint256 c = (_l(g, LX1) | _l(g, LG1)) & 31 == 0 ? 1 : 4;           // shifted tables only for families too small to start at a multiple of 32
                (g.TW.pt, g.TW.hi, g.TW.w) = (_cuts(t5, lo, c), hi, 1 << 64);
            }
            _matrices(g);
            (g.one.er, g.one.s, g.one.w) = (F.eqTable(g.sl, s.ub - 5, 1), F.eqSplit(g.sl + 32 * (s.ub - 5), 5), 32);                       // cells of one unit
            g.Ez = F.eqn(g.zl, g.sl, s.ub);
            g.Es = F.eqn(g.s2l, g.sl, s.ub);
            uint256 pm = g.s1 + 32 * (s.n1 - s.n1m);                      // point of the instance number
            g.em = F.eqTable(pm, s.n1m, 1);
            g.T = F.alloc(9);
            for (uint256 i = 0; i < 9; i++) {
                uint256 k = F.at(s.kb, i);
                Ten memory q = k < 5 ? Ten(0, F.eqTable(g.s2 + 32 * (s.nb - k), k, 1), k) : Ten(F.eqTable(g.s2 + 32 * (s.nb - k), k - 5, 1), t5, 5);
                uint256 a; assembly ("memory-safe") { a := q }
                F.set(g.T, i, a);
            }
            // sums over instances in closed form; attention: even m, MLP: odd m, both below 2 L
            uint256 k1 = s.n1m - 1;
            uint256 ps = g.sl + 32 * (s.ub - s.n1m);
            uint256 zero = F.zeros(g.sl, s.ub - s.n1m);
            uint256 half = F.mul(zero, F.prefix2(pm, ps, k1, s.L));
            (uint256 x, uint256 y) = (F.at(pm, k1), F.at(ps, k1));
            uint256 xy = F.mul(x, y);
            g.S0 = F.mul(half, F.sub(1 + xy, x + y)); g.S1 = F.mul(half, xy);
            g.SM = F.mul(zero, F.prefix2(pm, ps, s.n1m, s.M));
            half = F.prefix(pm, k1, s.L);
            y = F.mul(half, x); x = F.red(F.sub(half, y)); xy = F.prefix(pm, s.n1m, s.M);
            uint256 v = g.V;                                              // values of the claims "unit vector sums to 1"
            F.set(v, 40, xy); F.set(v, 41, xy); F.set(v, 45, xy); F.set(v, 46, xy); F.set(v, 50, x); F.set(v, 51, x); F.set(v, 55, y); F.set(v, 56, y);
        }
    }

    /// @dev rows and units of the main matrices and of the request matrix
    function _matrices(G memory g) private pure {
        unchecked {
            Sh memory s = g.s; assembly ("memory-safe") { s := SHAPE }
            uint256 hb = s.lc - s.ub;
            uint256 kt = s.K0 - 2;
            uint256 e = F.eqTable(g.rho, kt, 1);
            uint256 part = F.eqTable(g.rho + 32 * kt, 2, 1);
            uint256 er = F.alloc(s.rowsA + s.rows2);
            for (uint256 i = 0; i < s.rowsA + s.rows2; i++) {
                (uint256 p, uint256 q) = i < s.rcol ? (uint256(0), i) : i < s.rowsA ? (uint256(1), i - s.rcol) : (uint256(2), i - s.rowsA);
                F.set(er, i, F.mul(F.at(e, q), F.at(part, p)));
            }
            uint256 v = g.fin + 32 * (g.nF - s.lc);
            uint256 eh = F.eqSplit(v, hb);
            (g.E.er, g.E.s, g.E.w) = (er, eh, s.DU);
            (g.E2.er, g.E2.s, g.E2.w) = (er + 32 * s.rowsA, eh, s.DU);
            uint256 lo = F.eqTable(v + 32 * (hb - 5), 5, 1);
            uint256 hi = F.eqTable(v, hb - 5, 1);
            (g.el, g.hb) = (lo, hb);
            uint256 kd = F.clog2(s.du);
            (g.Eg.er, g.Eg.s, g.Eg.w) = (er, F.eqSplit(v, hb - kd), s.DU / s.du);
            g.eg = F.eqTable(v + 32 * (hb - kd), kd, 1);
            uint256 b = F.alloc(8 * s.rowsA);                              // blocks of 32 units, eight places per row
            for (uint256 i = 0; i < s.rowsA; i++) for (uint256 j = 0; j < 1 << (hb - 5); j++) F.set(b, 8 * i + j, F.mul(F.at(er, i), F.at(hi, j)));
            (g.WE.pt, g.WE.hi, g.WE.w) = (_cuts(g.W.lo, lo, 4), b, s.DU);
            (g.TE.pt, g.TE.hi, g.TE.w) = (_steps(g.s2 + 32 * (s.nb - 5), v + 32 * (hb - 5)), b, s.DU);
            (uint256 lcD, uint256 pr, uint256 rows) = Shape.request(s, g.np);
            kt = F.clog2(rows + 1);
            hb = lcD - s.ub;
            (g.ED.er, g.ED.s, g.ED.w) = (F.eqTable(g.rho + 32 * (s.K0 - kt), kt, 1), F.eqSplit(g.fin + 32 * (g.nF - lcD), hb), pr * s.L * s.kvu);
        }
    }

    // ---------------------------------------------------------------- claims 1 and 2: the lookups' last claim, read back into cells

    /// @dev sum of the weights of the first n units of lookup family f. Called once per family, so that wl becomes the weight of all lookups
    function _fs(G memory g, uint256 f, uint256 n) private pure returns (uint256 v) { unchecked { v = _sw(g, _l(g, f), n); g.wl += v; } }

    function _lookups(G memory g) internal pure {
        unchecked {
            Sh memory s = g.s; assembly ("memory-safe") { s := SHAPE }
            F.set(g.A, 1, F.mul(g.Ez, _one(g.WE, g.W.hi, s.UL, s.UA, s.UT)));
            uint256 r = _attention(g) + _norms(g) + _projections(g) + _outputs(g) + _scalars(g);
            r += F.mul(g.g1, _column(g, 4, 2, (s.L * 1024 + s.u - 1) / s.u));     // exponentials and the bounds of the root table are public
            F.set(g.A, 2, F.red(F.at(g.A, 2) + F.mul(g.Ez, F.red(r))));
            g.K = F.red(g.K); g.Nn = F.red(g.Nn); g.wl = F.red(g.wl);
            F.set(g.V, 1, g.Nn);
        }
    }

    /// @dev a column of table f that comes from model vector m, n units
    function _column(G memory g, uint256 f, uint256 m, uint256 n) private pure returns (uint256) {
        unchecked { Sh memory s = g.s; assembly ("memory-safe") { s := SHAPE } return _s(g.W, s.UL + F.at(s.t, f), g.E, s.aMV + F.at(s.m, m), n); }
    }

    /// @dev adds v to the part of claim 2 whose cells do not carry the weights ez
    function _direct(G memory g, uint256 v) private pure { unchecked { F.set(g.A, 2, F.red(F.at(g.A, 2) + v)); } }

    function _attention(G memory g) private pure returns (uint256 r) {
        unchecked {
            Sh memory s = g.s; assembly ("memory-safe") { s := SHAPE }
            uint256 n = s.L * s.au;
            uint256 SR = F.pow2(int256(s.SR));
            r = F.mul(g.g1, _wa(g, LA1, FI, n) + _wa(g, LA2, FI, n)) + _wa(g, LA2, JJ, n);
            r += F.neg(_wr(g, LA1, JJ, s.au, s.au, s.L, g.half, 32));
            g.K += F.mul(g.g2, _sws(g, _l(g, LA1), s.au, s.au, s.L, g.half, 32));
            r += F.mul(g.g2, _wa(g, LA2, EX, n)) + F.smul(F.red(F.sub(_wa(g, LA3, EX, n), _wa(g, LA4, EX, n))), 8192);
            r += F.neg(F.smul(F.red(_wa(g, LA3, QH, n) + _wa(g, LA4, QK, n)), SR)) + _wa(g, LA5, QH, n) + F.mul(g.g1, _wa(g, LA5, QK, n));
            uint256 gS = F.smul(g.g1, SR);
            r += _wa(g, LA7, PP, n);                                      // softmax numerators below 2^13
            {
                (uint256 w1, uint256 w2, uint256 w3, uint256 w4, uint256 w5) = (_fs(g, LA1, n), _fs(g, LA2, n), _fs(g, LA3, n), _fs(g, LA4, n), _fs(g, LA5, n));
                uint256 w7 = _fs(g, LA7, n);
                g.K += F.mul(g.g4, F.red(6 * w1 + 5 * w2 + 7 * w5)) + F.mul(gS, w3 + w4) + F.neg(w4) + F.mul(F.smul(g.g1, 8192), w7);
                g.Nn += F.mul(F.prefix(g.z + 32 * (s.n - s.lT), s.lT, g.t + 1), F.red(w1 + w2 + w3 + w4 + w5 + w7));
            }
            // the maximum of every head: one position of the finer sums. Heads per unit: 2^hp
            uint256 hp = s.ub - s.lT;
            uint256 x6; uint256 n6; uint256 mx; uint256 x89; uint256 n8; uint256 n9;
            Ten memory q = Ten(F.eqTable(g.zl, s.lT - 5, 1), F.eqTable(g.zl + 32 * (s.lT - 5), 5, 1), 5);
            Ten memory p = Ten(F.eqTable(g.sl, s.lT - 5, 1), F.eqTable(g.sl + 32 * (s.lT - 5), 5, 1), 5);
            for (uint256 k = 0; k < s.lhu; k++) {
                uint256 c = F.min(s.T, n - k * s.T);
                uint256 wk = _w(g, _l(g, LA6) + k);
                x6 += F.mul(wk, _s(q, 0, g.E, _a(g, FI) + k * s.T, c));
                n6 += F.mul(wk, F.prefix(g.zl, s.lT, c));
                mx += F.mul(_e(g.E, _a(g, MX) + k), _s(p, 0, g.Ws, _l(g, LA1) + k * s.T, c));
                g.K += F.mul(gS, wk);
                g.wl += wk;
                {   // the two sides of 2 sum P - 8192 + t in [0, 2 t + 1], per head
                    uint256 w8 = _w(g, _l(g, LA8) + k); uint256 w9 = _w(g, _l(g, LA9) + k);
                    x89 += F.mul(F.red(w8 + F.neg(w9)), _s(q, 0, g.E, _a(g, PP) + k * s.T, c));
                    uint256 pz = F.prefix(g.zl, s.lT, c);
                    n8 += F.mul(w8, pz); n9 += F.mul(w9, pz);
                    g.K += F.mul(F.smul(g.g1, 1024), F.red(w8 + w9));
                    g.wl += w8 + w9;
                }
            }
            n8 = F.red(n8); n9 = F.red(n9);
            g.K += F.smul(n8, F.P + g.t - 8192) + F.smul(n9, 8193 + g.t);
            g.Nn += n8 + n9;
            x89 = F.mul(F.prefix(g.sl + 32 * hp, s.lT, g.t + 1), F.red(x89));
            _direct(g, F.smul(F.mul(F.eqn(g.zl + 32 * s.lT, g.sl, hp), x89), 2));
            n6 = F.red(n6);
            g.K += F.neg(n6);
            g.Nn += n6;
            x6 = F.mul(F.prefix(g.sl + 32 * hp, s.lT, g.t + 1), F.red(x6));
            _direct(g, F.mul(F.eqn(g.zl + 32 * s.lT, g.sl, hp), x6) + F.mul(F.eqn(g.zl, g.sl + 32 * s.lT, hp), F.red(mx)));
        }
    }

    function _norms(G memory g) private pure returns (uint256 r) {
        unchecked {
            Sh memory s = g.s; assembly ("memory-safe") { s := SHAPE }
            uint256 n = s.M * s.du;
            r = _wa(g, LN1, XS, n) + F.mul(g.kap, _wa(g, LN1, XS, s.du)) + _wa(g, LN2, XT, n) + _wa(g, LN3, HLO, n) + _wa(g, LN5, HH, n) + F.neg(F.smul(_wa(g, LN4, HLO, n), F.pow2(-int256(s.kN))));
            (uint256 w1, uint256 w2, uint256 w3, uint256 w4, uint256 w5) = (_fs(g, LN1, n), _fs(g, LN2, n), _fs(g, LN3, n), _fs(g, LN4, n), _fs(g, LN5, n));
            g.K += F.smul(F.red(w2 + w5), 512) + F.mul(g.g4, w2) + F.mul(g.g1, F.smul(w3, F.pow2(int256(s.kN))) + F.smul(w5, 1024));
            g.Nn += w1 + w2 + w3 + w4 + w5;
        }
    }

    function _projections(G memory g) private pure returns (uint256 r) {
        unchecked {
            Sh memory s = g.s; assembly ("memory-safe") { s := SHAPE }
            (uint256 L, uint256 du, uint256 fu, uint256 pu) = (s.L, s.du, s.fu, s.pu);
            uint256 n = L * pu;
            uint256 nk = du + s.kvu;
            r = _wa(g, LP1, PLO, n) + F.neg(F.smul(_wa(g, LP2, PLO, n), F.pow2(-int256(s.kP)))) + _wa(g, LP3, PY, n) + _wa(g, LR2, RP, L * nk);
            r += _sum(g.W, _l(g, LP4), fu, g.E, _a(g, Py) + nk, pu, fu, L, 0, 0) + F.neg(_wr(g, LR1, RP, nk, du, L, g.rq, 32));
            r += F.mul(g.g1, F.red(_wa(g, LP3, Py, n) + _wa(g, LP4, SIL, L * fu) + _sum(g.W, _l(g, LR2), nk, g.E, _a(g, RQ), du, du, L, 0, 0)));
            {
                (uint256 w1, uint256 w3, uint256 w4, uint256 w6) = (_fs(g, LP1, n), _fs(g, LP3, n), _fs(g, LP4, L * fu), _fs(g, LR2, L * nk));
                g.K += F.mul(g.g1, F.smul(w1, F.pow2(int256(s.kP)))) + F.mul(g.g4, F.red(2 * w3 + 3 * w6 + 4 * w4));
                g.Nn += w1 + _fs(g, LP2, n) + w3 + w4 + _fs(g, LR1, L * nk) + w6;
            }
            uint256 v;                                                    // the number of the layer is part of an entry of the activation table
            for (uint256 i = 1; i < L; i++) v += _sw(g, _l(g, LP4) + i * fu, (L - i) * fu);
            g.K += F.mul(_gh(g), _sws(g, _l(g, LR1), nk, du, L, g.rq, 32)) + F.mul(g.g2, F.red(v));
            _rotary(g);
        }
    }

    /// @dev queries and keys are rotated by public angles before they are compared; values are not. Unit r of a layer's keys and values
    function _rotary(G memory g) private pure {
        unchecked {
            Sh memory s = g.s; assembly ("memory-safe") { s := SHAPE }
            uint256 nk = s.du + s.kvu;
            uint256 a = F.ld(g.zl);
            uint256 e1 = F.mul(a, F.ld(g.sl));                            // both top bits of a cell number 1, both 0
            uint256 e0 = F.red(F.sub(1 + e1, a + F.ld(g.sl)));
            uint256 c = _angles(g);
            if (s.ub > 6) c = F.mul(F.eqn(g.zl + 32, g.sl + 32, s.ub - 7), c);
            uint256 rz = s.ub > 6 ? F.mul(c, e0 + e1) : c;
            uint256 acc = F.mul(rz, _sum(g.W, _l(g, LR1), nk, g.E, _a(g, Py), s.pu, s.du, s.L, 0, 0));
            uint256 rest = s.kvu == 1 ? F.eqn(g.zl + 32, g.sl + 32, s.ub - 1) : 0;
            uint256 k;
            for (uint256 r = 0; r < s.kvu; r++) {
                uint256 ar; uint256 ek; uint256 ev; uint256 sk;           // rotated keys and plain values; keys; values; sum of ez over the keys
                if (s.kvu == 1) { (ek, ev, sk) = (F.mul(e0, rest), F.mul(e1, rest), F.red(F.sub(1, a))); ar = F.red(F.mul(e0, c) + ev); }
                else if (2 * r < s.kvu) (ar, ek, ev, sk) = (rz, g.Ez, 0, 1);
                else (ar, ek, ev, sk) = (g.Ez, 0, g.Ez, 0);
                uint256 x = _l(g, LR1) + s.du + r;
                uint256 u = _a(g, RP) + s.du + r;
                acc += F.mul(ar, _sum(g.W, x, nk, g.E, _a(g, Py) + s.du + r, s.pu, 1, s.L, 0, 0));
                if (ek != 0) acc += F.neg(F.mul(ek, _fast(g.WE, g.W.hi, x, nk, u, nk, 1, s.L, g.rk, 32)));
                if (ev != 0) acc += F.neg(F.mul(ev, _fast(g.WE, g.W.hi, x, nk, u, nk, 1, s.L, 0, 0)));
                uint256 wk; uint256 wv;
                for (uint256 i = 0; i < s.L; i++) { uint256 w = _w(g, x + i * nk); wk += F.smul(w, F.at(g.rk, i)); wv += w; }
                k += F.mul(sk, F.red(wk)) + F.mul(F.red(F.sub(1, sk)), F.red(wv));
            }
            _direct(g, acc);
            g.K += F.mul(_gh(g), F.red(k));
        }
    }

    /// @dev sum over the 64 cells e of a head of eq(s, e) times the rotated ez: cos[e] ez[e] + sin[e + 32] ez[e + 32] for e < 32, cos[e] ez[e] - sin[e - 32] ez[e - 32] above
    function _angles(G memory g) private pure returns (uint256) {
        unchecked {
            uint256 k = g.s.ub - 6;
            uint256 pz = g.zl + 32 * k;
            uint256 ps = g.sl + 32 * k;
            uint256 t = F.alloc(32);                                      // eq(z, e) eq(s, e) for the low five bits
            F.st(t, 1);
            for (uint256 i = 0; i < 5; i++) {
                uint256 x = F.at(pz, 5 - i); uint256 y = F.at(ps, 5 - i); uint256 e1 = F.mul(x, y); uint256 e0 = F.red(F.sub(1 + e1, x + y));
                for (uint256 j = 0; j < 1 << i; j++) { uint256 v = F.at(t, j); F.set(t, j + (1 << i), F.mul(e1, v)); F.set(t, j, F.mul(e0, v)); }
            }
            uint256[4] memory q; uint256 all;
            uint256 o = g.rot;
            for (uint256 e = 0; e < 32; e++) {
                uint256 v = F.at(t, e);
                all += v;
                q[0] += v * _u16(o, e); q[1] += v * _u16(o, e + 32); q[2] += v * _u16(o, 64 + e + 32); q[3] += v * _u16(o, 64 + e);
            }
            uint256 off = F.smul(F.red(all), F.P - 32768);                // numbers were read with 2^15 added
            uint256 a = F.ld(pz); uint256 b = F.ld(ps); uint256 ab = F.mul(a, b);
            return F.red(F.mul(F.red(F.sub(1 + ab, a + b)), F.red(q[0] + off)) + F.mul(ab, F.red(q[1] + off))
                + F.mul(F.red(F.sub(a, ab)), F.red(q[2] + off)) + F.neg(F.mul(F.red(F.sub(b, ab)), F.red(q[3] + off))));
        }
    }

    function _u16(uint256 o, uint256 i) private pure returns (uint256 v) { assembly ("memory-safe") { v := xor(shr(240, calldataload(add(o, shl(1, i)))), 0x8000) } }

    function _outputs(G memory g) private pure returns (uint256 r) {
        unchecked {
            Sh memory s = g.s; assembly ("memory-safe") { s := SHAPE }
            uint256 nO = s.L * s.du;
            uint256 nG = s.L * s.fu;
            r = F.mul(F.red(F.sub(1, g.kap)), _wa(g, LO1, ORM, nO) + _wa(g, LG1, PRM, nG)) + _wa(g, LO2, OO, nO) + _wa(g, LG2, PQ, nG);
            (uint256 w1, uint256 w2) = (_fs(g, LO2, nO), _fs(g, LG2, nG));
            uint256 v = F.red(w1 + w2);
            g.K += F.smul(v, 512) + F.mul(g.g1, F.smul(v, 1024));
            uint256 x1 = _fs(g, LX1, 2 * nO);
            g.Nn += v + _fs(g, LO1, nO) + _fs(g, LG1, nG) + x1 + _fs(g, LX2, s.nA * s.du);
            {   // XSP + 2^19 = 2^10 XSH + low limb, both below 2^10
                uint256 nx = s.nA * s.du;
                (uint256 w3, uint256 w4) = (_fs(g, LX3, nx), _fs(g, LX4, nx));
                r += _wa(g, LX3, XSH, nx) + _wa(g, LX4, XSP, nx) + F.neg(F.smul(_wa(g, LX4, XSH, nx), 1024));
                g.K += F.mul(F.smul(g.g1, 1024), F.red(w3 + w4)) + F.smul(w4, 1 << 19);
                g.Nn += w3 + w4;
            }
            g.K += F.mul(g.g4, F.smul(x1, 12));                           // residual steps look up their own table, tag 12
            uint256 c = F.alloc(s.nA);                                    // residual sums that round: their shifts
            uint256 i;
            for (uint256 m = 0; m < 2 * s.L; m++) if (F.at(g.pos, m) != 0) { r += _s(g.W, _l(g, LX2) + i * s.du, g.E, _a(g, XS) + m * s.du, s.du); F.set(c, i++, F.at(g.pa, m)); }
            r += F.neg(_wr(g, LX2, XSP, s.du, s.du, s.nA, c, 32));
            g.K += F.mul(_gh(g), _sws(g, _l(g, LX2), s.du, s.du, s.nA, c, 32));
            _logits(g);
        }
    }

    function _logits(G memory g) private pure {
        unchecked {
            Sh memory s = g.s; assembly ("memory-safe") { s := SHAPE }
            uint256 SR = F.pow2(int256(s.SR));
            uint256 l1 = F.at(s.l, LL1); uint256 l2 = F.at(s.l, LL2);
            uint256 x = _wa(g, LL1, DLO, s.Vu);
            uint256 y = _wa(g, LL2, DHI, s.Vu);
            (uint256 w1, uint256 w2) = (_fs(g, LL1, s.Vu), _fs(g, LL2, s.Vu));
            g.K += F.mul(g.g1, F.red(F.smul(w1, SR) + F.smul(w2, 8192)));
            // the last unit may be cut: cells beyond the vocabulary have no lookup
            uint256 cut = F.red(F.sub(1, F.prefix(g.zl, s.ub, s.V - (s.Vu - 1) * s.u)));
            uint256 e1 = F.red(F.sub(w1, F.mul(cut, _w(g, l1 + s.Vu - 1))));
            g.Nn += e1 + F.red(F.sub(w2, F.mul(cut, _w(g, l2 + s.Vu - 1))));
            if (g.out == 1) {
                x = F.red(x + F.mul(g.kap, x));
                y = F.red(y + F.mul(g.kap, F.smul(_wa(g, LL1, DHI, s.Vu), SR)));
                uint256 j = g.next >> s.ub;
                g.K += F.mul(g.kap, F.red(_sw(g, l1, j) + F.mul(_w(g, l1 + j), F.prefix(g.zl, s.ub, g.next & (s.u - 1)))));
                _direct(g, F.neg(F.mul(F.mul(g.kap, e1), F.mul(_e(g.E, _a(g, SC + LU)), _cell(g, 0)))));
            }
            uint256 n = F.at(s.l, LSEL + 1) - F.at(s.l, LSEL);
            uint256 v = _fs(g, LSEL, n);
            g.K += F.mul(g.g1, F.red(2 * v));
            g.Nn += v;
            _direct(g, F.mul(g.Ez, F.red(x + y + _wa(g, LSEL, E1A, n))));
        }
    }

    function _scalars(G memory g) private pure returns (uint256) {
        unchecked {
            Sh memory s = g.s; assembly ("memory-safe") { s := SHAPE }
            uint256 p = F.alloc(29);
            uint256 v = F.alloc(16);
            for (uint256 i = 0; i < 16; i++) { uint256 q = _w(g, _l(g, C1 + i)); F.set(v, i, q); g.wl += q; }
            _quad(g, p, F.at(v, 0), SH, PWSH, SGA, THA);
            _quad(g, p, F.at(v, 1), SS, PWS, SGB, THB);
            _quad(g, p, F.at(v, 3), MANT, JX, SLO, SHI);
            _quad(g, p, F.at(v, 12), SP, PWSP, SGO, THO);
            uint256 x = F.at(v, 2);
            _put(p, JX, x); _put(p, SH, x); _put(p, SS, F.neg(x)); _put(p, EH, F.mul(g.g1, x));
            uint256 SR = F.P - F.pow2(int256(s.SR));
            x = F.at(v, 4); _put(p, SUM, x); _put(p, SLO, F.neg(x)); _put(p, DLH, F.smul(x, SR)); _put(p, DLH, F.at(v, 5));
            x = F.at(v, 6); _put(p, SHI, x); _put(p, SUM, F.neg(x)); _put(p, DHH, F.smul(x, SR)); _put(p, DHH, F.at(v, 7));
            x = F.at(v, 8); _put(p, SXA, x); _put(p, THA, F.neg(x)); _put(p, HIA, F.smul(x, SR)); _put(p, HIA, F.at(v, 9));
            x = F.at(v, 10); _put(p, THB, F.neg(x)); _put(p, HIB, F.smul(x, SR)); _put(p, HIB, F.at(v, 11));
            x = F.at(v, 13); _put(p, SP, F.neg(x)); _put(p, ES, F.mul(g.g1, x));
            x = F.at(v, 14); _put(p, SREM, x); _put(p, THO, F.neg(x)); _put(p, HIO, F.smul(x, SR)); _put(p, HIO, F.at(v, 15));
            // constants and active cells
            uint256 eM = F.prefix(g.zl, s.ub, s.M);
            uint256 eL = F.prefix(g.zl, s.ub, 2 * s.L);
            uint256 a; uint256 b;
            for (uint256 i = 0; i < 12; i++) a += F.at(v, i);
            for (uint256 i = 12; i < 16; i++) b += F.at(v, i);
            g.Nn += F.mul(eM, F.red(a)) + F.mul(eL, F.red(b));
            {   // normalisation shift - kN - 1 in [0, 32)
                uint256 v11 = _w(g, _l(g, C11)); g.wl += v11; _put(p, SS, v11);
                g.K += F.smul(v11, F.P - s.kN - 1) + F.mul(F.smul(g.g1, 32), v11);
                g.Nn += F.mul(eM, v11);
            }
            g.K += F.mul(g.g4, F.red(9 * (F.at(v, 0) + F.at(v, 1)) + 11 * (F.at(v, 2) + F.at(v, 13)) + 8 * F.at(v, 3) + 10 * F.at(v, 12))) + 10 * F.mul(eM, F.at(v, 2));
            a = F.at(v, 14) + F.at(v, 15);
            for (uint256 i = 4; i < 12; i++) a += F.at(v, i);
            g.K += F.mul(g.g1, F.smul(F.red(a), F.P - SR));
            a = 0;
            for (uint256 i = 0; i < 29; i++) a += F.mul(F.at(p, i), _e(g.E, _a(g, SC + i)));
            return F.red(a);
        }
    }

    function _put(uint256 p, uint256 i, uint256 v) private pure { unchecked { F.set(p, i, F.red(F.at(p, i) + v)); } }

    function _quad(G memory g, uint256 p, uint256 v, uint256 a, uint256 b, uint256 c, uint256 d) private pure {
        _put(p, a, v); _put(p, b, F.mul(g.g1, v)); _put(p, c, F.mul(g.g2, v)); _put(p, d, F.mul(g.g3, v));
    }

    // ---------------------------------------------------------------- the committed keys and values: claims 2 (row t), 26, 27 (the whole prefix), 58 (position 0)

    /// @dev Unit r of layer l of position i is number i L kvu + l kvu + r, and a row holds pr positions
    function _request(G memory g) internal pure {
        unchecked {
            Sh memory s = g.s; assembly ("memory-safe") { s := SHAPE }
            uint256 lk = s.L * s.kvu;
            Mat memory m = g.ED;
            uint256 pr = m.w / lk;
            uint256 p = F.alloc(lk);
            {                                                             // claim 2: the column's own keys and values
                uint256 x = _l(g, LR2) + s.du;
                for (uint256 l = 0; l < s.L; l++) for (uint256 r = 0; r < s.kvu; r++) F.set(p, l * s.kvu + r, _w(g, x + l * (s.du + s.kvu) + r));
                F.set(g.D, 2, F.mul(F.mul(F.mul(g.g1, g.Ez), F.at(m.er, g.t / pr)), F.dot(m.s + 64 * (g.t % pr) * lk, p, lk)));
            }
            {                                                             // claim 58: those of position 0 are part of the model
                uint256 c = 1;
                for (uint256 i = 0; i < lk; i++) { F.set(p, i, c); c = F.mul(g.ch, c); }
                F.set(g.D, 58, F.mul(F.mul(g.Es, F.ld(m.er)), F.dot(m.s, p, lk)));
                F.set(g.A, 58, F.neg(F.mul(g.Es, _s(Ten(0, p, 31), 0, g.E, s.aMV + F.at(s.m, 3), lk))));
            }
            // claims 26, 27, the whole prefix: weights of the units of a position, of the positions of a row, then the rows
            uint256 xk = F.alloc(pr);
            uint256 xv = F.alloc(pr);
            {
                uint256 ck = _prefixWeights(g, 0);
                uint256 cv = _prefixWeights(g, 1);
                for (uint256 i = 0; i < pr; i++) { (uint256 a, uint256 b) = F.dot2(m.s + 64 * i * lk, ck, cv, lk); F.set(xk, i, a); F.set(xv, i, b); }
            }
            uint256 sk = F.eqTable(g.z + 32 * (s.n - s.lT), s.lT, 1);
            uint256 sv = F.eqTable(g.s2 + 32 * (s.nb + s.ub - s.lT), s.lT, 1);
            uint256 yk; uint256 yv;
            uint256 o = m.er;
            for (uint256 i = 0; i < g.np; i += pr) {
                uint256 n = F.min(pr, g.np - i);
                uint256 e = F.ld(o);
                yk += F.mul(e, F.dotp(sk + 32 * i, xk, n)); yv += F.mul(e, F.dotp(sv + 32 * i, xv, n));
                o += 32;
            }
            F.set(g.D, 26, F.red(yk)); F.set(g.D, 27, F.red(yv));
        }
    }

    /// @dev kv = 0: keys, group 3 of stage 2; 1: values, group 2. The bits of a cell number within one layer's keys and values: value?, head group, dimension
    function _prefixWeights(G memory g, uint256 kv) private pure returns (uint256 c) {
        unchecked {
            Sh memory s = g.s; assembly ("memory-safe") { s := SHAPE }
            uint256 lKV = F.clog2(s.KV);
            uint256 tail = kv == 1 ? s.lT : 6;
            uint256 ng = F.at(s.kb, 3 - kv) + s.ub;
            uint256 p = g.s2 + 32 * (s.nb + s.ub - ng);                   // coordinates: layer, head group, head in the group, then `tail` more
            uint256 kl = ng - tail - s.lH;
            uint256 el = F.eqTable(p, kl, 1);
            uint256 e6 = kv == 1 ? g.z + 32 * (s.n - 6) : g.s2 + 32 * (s.nb + s.ub - 6);
            uint256 lx = 7 + lKV;
            uint256 hr = lx - s.ub;                                       // bits that number the unit
            c = F.alloc(s.L * s.kvu);
            for (uint256 r = 0; r < s.kvu; r++) {
                uint256 v = 1;
                for (uint256 j = 0; j < lx; j++) {
                    uint256 f1 = j == 0 ? kv : j <= lKV ? F.at(p, kl + j - 1) : F.at(e6, j - 1 - lKV);
                    if (j < hr) v = (r >> (hr - 1 - j)) & 1 == 1 ? F.mul(f1, v) : F.mul(F.red(F.sub(1, f1)), v);
                    else v = F.mul(F.eq1(f1, F.at(g.sl, j - hr)), v);
                }
                for (uint256 i = 0; i < s.L; i++) F.set(c, i * s.kvu + r, F.mul(v, F.at(el, i)));
            }
        }
    }
}
