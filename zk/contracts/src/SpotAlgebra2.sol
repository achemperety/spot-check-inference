// SPDX-License-Identifier: MIT
pragma solidity 0.8.28;

import {F, BASE, SHAPE, M33, M48, M16, M15, M49, K8} from "./F.sol";
import {Sh, Shape, BadProof} from "./Shape.sol";
import {AlgebraBase} from "./AlgebraBase.sol";

/// @title SpotAlgebra2
/// @notice Second half of `SpotAlgebra`, split off because of the limit on contract size: claims 3 to 25, 28 to 57 and 59 to 61, the equations
/// between messages, the pads, and the final sums. Takes the caller's memory from BASE on as calldata. No state.
contract SpotAlgebra2 is AlgebraBase {
    fallback(bytes calldata) external virtual returns (bytes memory) {
        G memory g = _second();
        (uint256 total, uint256 a, uint256 d) = _finish(g);
        assembly ("memory-safe") { mstore(0, total) mstore(0x20, a) let p := mload(0x40) mstore(p, total) mstore(add(p, 0x20), a) mstore(add(p, 0x40), d) return(p, 0x60) }
    }

    function _second() internal pure returns (G memory g) {
        F.init();
        assembly ("memory-safe") { calldatacopy(BASE, 0, calldatasize()) mstore(0x40, add(BASE, calldatasize())) g := BASE }
        g.C = F.alloc(g.s.NP + g.s.K3);
        _stage1(g);
        _stage2(g);
        _selections(g);
        _vectors(g);
        _equations(g);
    }

    function _finish(G memory g) internal pure returns (uint256 total, uint256 a, uint256 d) {
        unchecked {
            uint256 f = g.tp + 32;
            a = F.red(F.dotp(f, g.A + 32, g.NC) + _pads(g));
            total = F.red(F.dotp(f, g.V + 32, g.NC) + g.sum);
            d = F.red(F.mul(F.at(g.tp, 2), F.at(g.D, 2)) + F.mul(F.at(g.tp, 26), F.at(g.D, 26)) + F.mul(F.at(g.tp, 27), F.at(g.D, 27)) + F.mul(F.at(g.tp, 58), F.at(g.D, 58)));
        }
    }

    // ---------------------------------------------------------------- claims 3 to 20: products of a scalar per instance with a linear form

    function _stage1(G memory g) internal pure {
        unchecked {
            Sh memory s = g.s; assembly ("memory-safe") { s := SHAPE }
            uint256 a = g.A;
            bytes6 fam = hex"010503041615";                               // PWSH, MANT, PWS, EH, ES, PWSP
            for (uint256 k = 0; k < 6; k++) F.set(a, 3 + k, F.mul(g.SM, _scalar(g, uint8(fam[k]))));
            F.set(a, 16, F.mul(g.SM, _scalar(g, SUM)));
            F.set(a, 17, F.mul(g.SM, _scalar(g, SXA)));
            uint256 xb = _scalar(g, SXB);
            F.set(a, 18, F.mul(g.SM, xb));
            uint256 so = _scalar(g, SOUT);
            uint256 x = so + F.mul(g.om, _scalar(g, SREM));
            F.set(a, 19, F.mul(g.S0, x)); F.set(a, 20, F.mul(g.S1, x));
            _heads(g);
            _forms(g, xb, so);
        }
    }

    function _scalar(G memory g, uint256 i) private pure returns (uint256) { unchecked { return _e(g.E, _a(g, SC + i)); } }

    /// @dev claims 11 to 14: the linear forms U1, U2, U3, U6 and their constants
    function _forms(G memory g, uint256 xb, uint256 so) private pure {
        unchecked {
            Sh memory s = g.s; assembly ("memory-safe") { s := SHAPE }
            (uint256 du, uint256 fu, uint256 L, uint256 M) = (s.du, s.fu, s.L, s.M);
            uint256 a = g.A;
            uint256 iN = F.pow2(-int256(s.kN));
            // sums over instances of em[m] eq(z, m) eq(s, m): all of them, those below 2 L
            uint256 pm = g.s1 + 32 * (s.n1 - s.n1m);
            uint256 j = s.ub - s.n1m;
            uint256 zero = F.mul(F.zeros(g.zl, j), F.zeros(g.sl, j));
            // instance m has du units, a group: products of the weights of a group come out as one factor, ce for lookups x witness, cw for lookups alone
            uint256 kd = F.clog2(du);
            uint256 ce = F.eqn(g.zl - 32 * kd, g.fin + 32 * (g.nF - s.ub - kd), kd);
            uint256 lo = F.eqTable(g.zl - 160, 5 - kd, 1);
            (uint256 o, uint256 w1) = _instances(g, lo, _l(g, LN1), g.em, 32, M);
            F.set(a, 11, F.neg(F.mul(F.mul(ce, g.Ez), _s(Ten(0, o, 31), 0, g.Eg, _a(g, XT) / du, M))));
            uint256 x = F.mul(F.mul(xb, _w(g, _l(g, C1 + 10))), F.mul(zero, F.prefix3(pm, g.zl + 32 * j, g.sl + 32 * j, s.n1m, M)));
            uint256 w4;
            (o, w4) = _instances(g, lo, _l(g, LN4), g.em, 32, M);
            uint256 f = F.smul(F.mul(ce, g.Ez), iN);
            F.set(a, 12, F.red(F.mul(f, _s(Ten(0, o, 31), 0, g.Eg, _a(g, XS) / du, M)) + x));
            F.set(a, 13, F.neg(F.mul(f, _s(Ten(0, o, 31), 0, g.Eg, _a(g, HH) / du, M))));
            x = F.mul(F.mul(so, _w(g, _l(g, C1 + 14))), F.mul(zero, F.prefix3(pm, g.zl + 32 * j, g.sl + 32 * j, s.n1m, 2 * L)));
            (o, f) = _instances(g, lo, _l(g, LO1), g.em, 64, L);
            uint256 y = F.mul(ce, _s(Ten(0, o, 31), 0, g.Eg, _a(g, OO) / du, L)) + _wr(g, LG1, PQ, fu, fu, L, g.em + 32, 64);
            F.set(a, 14, F.red(F.neg(F.mul(F.mul(g.kap, g.Ez), y)) + x));
            uint256 gh = _gh(g);
            (, uint256 w2) = _instances(g, lo, _l(g, LN2), g.em, 32, M);
            F.set(g.V, 11, F.neg(F.red(F.mul(gh, w1) + F.mul(g.g1, w2))));
            F.set(g.V, 13, F.neg(F.mul(gh, F.smul(w4, iN))));
            F.set(g.V, 14, F.neg(F.mul(F.red(g.g1 + F.smul(g.kap, 0x3f800001)), f + _sws(g, _l(g, LG1), fu, fu, L, g.em + 32, 64))));
        }
    }

    /// @dev em[m] times the weight of lookup group x / du + m, for m < n; and their sum. lo: table of the group's place in a block of 32 units.
    /// A group's units have weights that sum to the group's own
    function _instances(G memory g, uint256 lo, uint256 x, uint256 em, uint256 es, uint256 n) private pure returns (uint256 o, uint256 sum) {
        unchecked {
            Ten memory t = Ten(g.W.hi, lo, 5 - F.clog2(g.s.du));
            x /= g.s.du;
            o = F.alloc(n);
            for (uint256 m = 0; m < n; m++) { uint256 v = F.mul(F.ld(em), _tens(t, x + m)); F.set(o, m, v); sum += v; em += es; }
            sum = F.red(sum);
        }
    }

    /// @dev claims 9, 10, 15: sums over all heads. Head x = 2^hp j + q, j: unit of the attention families. Units in blocks of 8: the weights within a block
    /// are products over three bits, so they contribute one factor
    function _heads(G memory g) private pure {
        unchecked {
            Sh memory s = g.s; assembly ("memory-safe") { s := SHAPE }
            uint256 hp = s.ub - s.lT;
            uint256 n = s.L * s.au / 8;
            if (n * 8 != s.L * s.au) revert BadProof();
            uint256 p = g.s1 + 32 * (s.n1 - s.n1h);                       // point of the head number
            uint256 bot = p + 32 * (s.n1h - hp);
            uint256 x;
            {
                uint256 k = F.min(s.n1h, s.ub);
                uint256 hi = F.eqTable(p, s.n1h - k, 1);
                for (uint256 q = 0; q < s.lhu; q++) x += F.mul(F.mul(F.at(hi, q), _e(g.E, _a(g, TOT) + q)), F.prefix2(p + 32 * (s.n1h - k), g.sl + 32 * (s.ub - k), k, F.min(s.u, s.L * s.H - q * s.u)));
                x = F.mul(F.zeros(g.sl, s.ub - k), F.red(x));
            }
            F.set(g.A, 9, x);
            uint256 e1 = F.eqTable(p, s.n1h - hp - 3, 1);
            uint256 v = g.fin + 32 * (g.nF - s.ub);                       // the three bits: of the head number (bot - 96), of the witness unit (v - 96), of the lookup unit (zl - 96)
            Mat memory m = Mat(g.E.er, F.split(F.eqTable(v - 32 * g.hb, g.hb - 3, 1), 1 << (g.hb - 3)), s.DU / 8);
            uint256 y = F.mul(F.eqn(bot - 96, v - 96, 3), _s(Ten(0, e1, 31), 0, m, _a(g, EX) / 8, n));
            F.set(g.A, 10, F.red(F.sub(x, F.mul(F.mul(F.prefix(g.sl + 32 * hp, s.lT, g.t + 1), F.eqn(bot, g.sl, hp)), y))));
            uint256 z;
            {
                Ten memory t = Ten(g.W.hi, F.eqTable(g.zl - 160, 2, 1), 2);
                (uint256 l3, uint256 l4, uint256 u0) = (_l(g, LA3) / 8, _l(g, LA4) / 8, _a(g, PP) / 8);
                y = 0;
                for (uint256 j = 0; j < n; j++) {
                    (uint256 a, uint256 b) = (_tens(t, l3 + j), _tens(t, l4 + j));
                    y += F.mul(F.mul(F.at(e1, j), _e(m, u0 + j)), F.sub(b, a));
                    z += F.mul(F.at(e1, j), a + b);
                }
            }
            v = F.mul(F.prefix3(bot - 96, g.zl - 96, v - 96, 3, 8), F.prefix3(bot, g.zl, g.sl, hp, 1 << hp));
            F.set(g.A, 15, F.mul(F.mul(F.eqn(g.z + 32 * (s.n - s.lT), g.sl + 32 * hp, s.lT), v), F.red(2 * y)));
            F.set(g.V, 15, F.neg(F.mul(F.mul(F.eqn(bot, g.zl, hp), F.eqn(bot - 96, g.zl - 96, 3)), F.red(z))));
        }
    }

    // ---------------------------------------------------------------- claims 21 to 37: values of the arrays of stage 2

    /// @dev runs of array k of stage 2 against witness units, or against lookup units; starts agree modulo 8
    function _te(G memory g, uint256 k, uint256 x, uint256 y, uint256 n) private pure returns (uint256) {
        Ten memory t = _tn(g, k);
        return t.lb != 5 ? _s(t, x, g.E, y, n) : _coarse(g.TE.pt, g.TE.hi, g.TE.w, t.hi, x, y, n);
    }

    function _tw(G memory g, uint256 k, uint256 x, uint256 y, uint256 step, uint256 n, uint256 rep, uint256 c, uint256 cs) private pure returns (uint256) {
        Ten memory t = _tn(g, k);
        return t.lb != 5 ? _sum(t, x, step, g.Ws, y, step, n, rep, c, cs) : c == 0 ? _one(g.TW, t.hi, x, y, n) : _fast(g.TW, t.hi, x, step, y, step, n, rep, c, cs);
    }

    /// @dev claim c: n values of array k of stage 2 against units u ..
    function _array(G memory g, uint256 c, uint256 k, uint256 u, uint256 n) private pure { _es(g, c, _te(g, k, 0, u, n)); }
    function _es(G memory g, uint256 c, uint256 v) private pure { F.set(g.A, c, F.mul(g.Es, v)); }

    function _stage2(G memory g) internal pure {
        unchecked {
            Sh memory s = g.s; assembly ("memory-safe") { s := SHAPE }
            (uint256 L, uint256 du, uint256 fu, uint256 pu) = (s.L, s.du, s.fu, s.pu);
            uint256 st = s.st;
            Ten memory t = _tn(g, 0);
            uint256 kd = F.clog2(du);
            uint256 y = _te(g, 0, L * st, _a(g, HH) + 2 * L * du, du);
            for (uint256 l = 0; l < L; l++) y += _te(g, 0, l * st, _a(g, HH) + 2 * du * l, 2 * du);
            _es(g, 21, y + F.mul(F.dotp(t.lo + 64 * du, g.eg, du), _s(Ten(0, t.hi, 31), 0, g.Eg, _a(g, OO) / du, L))
                + _sum(t, 3 * du, st, g.E, _a(g, PQ), fu, fu, L, 0, 0));
            F.set(g.V, 21, F.neg(F.mul(_tens(t, L * st + du + (g.tok >> s.ub)), _bits(g.s2l, s.ub, g.tok & (s.u - 1)))));
            _array(g, 22, 1, _a(g, SIL), L * fu);
            _es(g, 23, _sum(_tn(g, 1), 0, fu, g.E, _a(g, Py) + du + s.kvu + fu, pu, fu, L, 0, 0));
            _array(g, 24, 2, _a(g, PP), L * s.au); _array(g, 25, 3, _a(g, RQ), L * du);
            _array(g, 28, 4, s.aMV, L * pu); _array(g, 29, 5, s.aMV + F.at(s.m, 1), 2 * L * du); _array(g, 30, 4, _a(g, PY), L * pu);
            {                                                             // residual sums: 2 L groups; those that round come from their own family
                uint256 kt = F.at(s.kb, 5);
                uint256 o = F.eqTable(g.s2 + 32 * (s.nb - kt), kt - kd, 1);
                uint256 k; uint256 y;
                for (uint256 m = 0; m < 2 * L; m++) {
                    if (F.at(g.pos, m) != 0) { y += F.mul(F.at(o, m), _e(g.Eg, _a(g, XSP) / du + k++)); F.set(o, m, 0); }
                    else F.set(o, m, F.smul(F.at(o, m), F.at(g.pa, m)));
                }
                y += _s(Ten(0, o, 31), 0, g.Eg, _a(g, XS) / du, 2 * L);
                t = _tn(g, 5);
                _es(g, 31, F.sub(_s(t, 0, g.E, _a(g, XS) + du, 2 * L * du), F.mul(F.eqn(g.s2 + 32 * (s.nb - kd), g.fin + 32 * (g.nF - s.ub - kd), kd), F.red(y))));
            }
            _array(g, 32, 6, _a(g, XT), s.M * du); _array(g, 33, 6, _a(g, XS), s.M * du); _array(g, 34, 7, _a(g, OO), L * du);
            _array(g, 35, 7, _a(g, ORM), L * du); _array(g, 36, 8, _a(g, PQ), L * fu); _array(g, 37, 8, _a(g, PRM), L * fu);
        }
    }

    // ---------------------------------------------------------------- claims 38 to 57: the four selections. Unit vectors with a sign: instance i has
    // 2 2^kc blocks of u / 32 cells (first the half with sign +, one block per unit of the vector it selects from) and one block of 32 cells

    function _selections(G memory g) internal pure {
        unchecked {
            Sh memory s = g.s; assembly ("memory-safe") { s := SHAPE }
            uint256 k5 = s.ub - 5;
            uint256 hi = F.eqn(g.s2l, g.sl + 160, k5);
            uint256 lo = F.eqn(g.s2l + 32 * k5, g.sl + 32 * k5, 5);
            uint256 pm = g.s1 + 32 * (s.n1 - s.n1m);                      // point of the instance number
            g.l8 = _layers8(g);
            for (uint256 k = 0; k < 4; k++) {
                uint256 n = k < 2 ? s.M : s.L;
                uint256 kc = F.clog2(k == 3 ? s.fu : s.du);
                uint256 kt = F.at(s.kb, k < 2 ? 6 : 7);
                uint256 p = g.s2 + 32 * (s.nb - kt);                      // point of the array it selects from: instance, then unit
                kt -= kc;
                uint256 f = _units(g, _a(g, E1A + 2 * k), 4 - kc, n);     // all blocks of an instance together, 2^(4 - kc) instances to a unit
                uint256 e = _units(g, _a(g, E1A + 1 + 2 * k), k5, n);     // its block of 32 cells
                uint256 sg = F.at(g.sl, 4 - kc);                          // the bit that tells the halves apart
                uint256 pj = g.sl + 32 * (5 - kc);                        // and those that number the blocks of a half
                uint256 nm = k < 2 ? s.n1m : s.n1m - 1;                   // attention has the even instances, the MLP the odd ones
                uint256 z = _over(g, pm, nm, f, 4 - kc, n);
                uint256 w = _over(g, pm, nm, e, k5, n);
                if (k >= 2) { uint256 c = F.at(pm, nm); if (k == 2) c = F.red(F.sub(1, c)); z = F.mul(c, z); w = F.mul(c, w); }
                uint256 x; uint256 y;
                if (k < 3) (x, y) = (F.mul(F.eqn(p + 32 * kt, pj, kc), _over(g, p, kt, f, 4 - kc, n)), _over(g, p, kt, e, k5, n));
                else {                                                    // the MLP's width is no power of two
                    x = _sum(_tn(g, 8), 0, s.fu, Mat(0, F.split(F.eqTable(pj, kc, 1), 1 << kc), 1 << 30), 0, 0, s.fu, n, f, 32);
                    uint256 t = F.eqTable(g.sl, k5, 1);
                    for (uint256 i = 0; i < n; i += 1 << k5) y += F.mul(F.at(e, i >> k5), F.dotp(t, g.l8 + 32 * i, F.min(n - i, 1 << k5)));
                    z = F.mul(F.prefix(pj, kc, s.fu), z);
                }
                uint256 q = 38 + 5 * k;
                F.set(g.A, q, F.mul(F.mul(hi, x), F.sub(1, 2 * sg))); F.set(g.A, q + 1, F.mul(lo, y)); F.set(g.A, q + 2, F.red(z)); F.set(g.A, q + 3, F.red(w));
                F.set(g.A, q + 4, F.red(F.sub(F.mul(k < 2 ? g.SM : k == 2 ? g.S0 : g.S1, _scalar(g, k == 0 ? SGA : k == 1 ? SGB : SGO)), F.mul(sg, z))));
            }
        }
    }

    /// @dev weights of the units from u on that hold n instances, 2^k to a unit
    function _units(G memory g, uint256 u, uint256 k, uint256 n) private pure returns (uint256 o) {
        unchecked { n = (n + (1 << k) - 1) >> k; o = F.alloc(n); for (uint256 i = 0; i < n; i++) F.set(o, i, _e(g.E, u + i)); }
    }

    /// @dev sum over i < n of eq(p, i), np variables, times o[i >> k] times eq(first k cell variables, i mod 2^k)
    function _over(G memory g, uint256 p, uint256 np, uint256 o, uint256 k, uint256 n) private pure returns (uint256 r) {
        unchecked {
            if (np < k) return F.mul(F.mul(F.ld(o), F.zeros(g.sl, k - np)), F.prefix2(p, g.sl + 32 * (k - np), np, n));     // all of them in one unit
            uint256 t = F.eqTable(p, np - k, 1);
            p += 32 * (np - k);
            uint256 m = n >> k;
            r = F.mul(F.eqn(p, g.sl, k), F.dotp(t, o, m));
            n -= m << k;
            if (n != 0) r = F.red(r + F.mul(F.mul(F.at(t, m), F.at(o, m)), F.prefix2(p, g.sl, k, n)));
        }
    }

    /// @dev sums of the last array of stage 2 over the fu units of every layer
    function _layers8(G memory g) private pure returns (uint256 p) {
        unchecked {
            Ten memory t = _tn(g, 8);
            (uint256 fu, uint256 L) = (g.s.fu, g.s.L);
            uint256 a = _sums(t.hi, (L * fu + 31) >> 5);
            uint256 b = _sums(t.lo, 32);
            p = F.alloc(L);
            uint256 v;
            for (uint256 l = 0; l < L; l++) {
                uint256 i = (l + 1) * fu;
                uint256 w = F.red(F.at(a, i >> 5) + (i & 31 == 0 ? 0 : F.mul(F.at(t.hi, i >> 5), F.at(b, i & 31))));
                F.set(p, l, F.red(F.sub(w, v)));
                v = w;
            }
        }
    }

    // ---------------------------------------------------------------- claims 59 to 61: served token, model vectors, tiles of the weight matrices

    function _vectors(G memory g) internal pure {
        unchecked {
            Sh memory s = g.s; assembly ("memory-safe") { s := SHAPE }
            uint256 k = 1;
            for (uint256 i = s.L * s.kvu; i != 0; i--) k = F.mul(g.ch, k);
            if (g.out == 1) {
                uint256 u = g.next >> s.ub;
                F.set(g.A, 59, F.mul(F.mul(k, _cell(g, g.next & (s.u - 1))), _e(g.E, _a(g, DLO) + u) + F.mul(g.ch, _e(g.E, _a(g, DHI) + u))));
                k = F.mul(g.ch, F.mul(g.ch, k));
            }
            uint256 cf = F.alloc(s.nmv);
            uint256 hz = F.eqTable(g.zl, s.ub - 5, 1);
            uint256 nh = 1 << (s.ub - 5);
            uint256 hi = F.alloc(s.nmv * nh);
            for (uint256 i = 0; i < s.nmv; i++) { F.set(cf, i, k); for (uint256 j = 0; j < nh; j++) F.set(hi, i * nh + j, F.mul(k, F.at(hz, j))); k = F.mul(g.ch, k); }
            _es(g, g.NC - 1, _coarse(_steps(g.zl + 32 * (s.ub - 5), g.fin + 32 * (g.nF - s.ub - 5)), g.WE.hi, s.DU, hi, 0, s.aMV, s.UM));
            _tiles(g, cf);
        }
    }

    /// @dev A weight matrix of R x C tiles counts as the sum over tiles of row weight (from the lookups) times column weight (stage 2). Tiles come in
    /// groups of du, column number or row number last, whichever counts du: the group's own sum is a small dot product, the rest a run over groups
    function _tiles(G memory g, uint256 cf) private pure {
        unchecked {
            Sh memory s = g.s; assembly ("memory-safe") { s := SHAPE }
            (uint256 L, uint256 du, uint256 fu, uint256 pu) = (s.L, s.du, s.fu, s.pu);
            Ten memory t = _tn(g, 0);
            Mat memory m = Mat(g.E2.er, g.Eg.s, s.DU / du);               // groups of tiles
            uint256 e = g.eg;                                             // tiles of a group
            uint256 v;
            uint256 per = s.per / du;
            uint256 nk = du + s.kvu;
            uint256[3] memory c;                                          // columns of the attention, MLP and output matrices
            for (uint256 k = 0; k < 3; k++) c[k] = F.dotp(t.lo + 32 * k * du, e, du);
            uint256 x = F.mul(c[0], _sum(g.W, _l(g, LP2), pu, m, 0, per, nk, L, t.hi, 32)) + F.mul(c[1], _sum(g.W, _l(g, LP2) + nk, pu, m, nk, per, 2 * fu, L, t.hi, 32));
            x = F.smul(F.red(x), F.pow2(-int256(s.kP))) + F.mul(c[2], _sum(g.W, _l(g, LX1), 2 * du, m, pu, per, du, L, t.hi, 32));
            uint256 w = F.alloc(32 / du);                                  // rows of the second MLP matrix and of the embedding: lookup units in groups of du
            for (uint256 k = 0; k < 32 / du; k++) F.set(w, k, F.dotp(g.W.lo + 32 * k * du, e, du));
            uint256 q = F.alloc(L);
            for (uint256 l = 0; l < L; l++) F.set(q, l, F.mul(F.at(t.hi, l), _group(g, w, _l(g, LX1) + (2 * l + 1) * du)));
            x += _sum(Ten(0, t.lo, 31), 3 * du, 0, m, pu + du, per, fu, L, q, 32);
            v = F.neg(F.mul(_group(g, w, _l(g, LN1)), _s(t, L * s.st + du, m, (L * s.per + s.nlm) / du, s.Vu)));
            if (g.out == 1) v += F.mul(F.mul(F.at(t.hi, L), c[0]), _s(g.W, _l(g, LL1), m, L * per, s.Vu));
            x += F.mul(g.kap, F.red(v));
            v = 0;
            for (uint256 i = 0; i < s.nmv; i++) v += F.mul(F.at(cf, i), _e(g.E2, s.NI + i));
            x = F.mul(g.Es, F.red(x + F.mul(g.th, F.red(v))));
            uint256 th2 = F.mul(g.th, g.th);
            F.set(g.A, g.NC, F.red(x + F.mul(th2, _stored(g))));
            F.set(g.V, g.NC, F.mul(th2, g.Kt));
        }
    }

    function _group(G memory g, uint256 w, uint256 i) private pure returns (uint256) { unchecked { return F.mul(F.at(g.W.hi, i >> 5), F.at(w, (i & 31) / g.s.du)); } }

    /// @dev the public lookup tables are stored with the weights, five columns of nq tiles, one unit per row
    function _stored(G memory g) private pure returns (uint256 r) {
        unchecked {
            Sh memory s = g.s; assembly ("memory-safe") { s := SHAPE }
            uint256 tb = s.NI + s.nmv;
            uint256[5] memory gp = [uint256(1), g.g1, g.g2, g.g3, g.g4];
            for (uint256 q = 0; q < s.nq; q++) {
                uint256 x;
                for (uint256 f = 0; f < Shape.NTF; f++) {
                    uint256 a = F.at(s.ts, f);
                    uint256 e = a + F.at(s.t, f + 1) - F.at(s.t, f);
                    uint256 b = F.max(a, q * s.u);
                    e = F.min(e, (q + 1) * s.u);
                    if (b < e) x += _s(g.W, s.UL + F.at(s.t, f) + b - a, g.one, b - q * s.u, e - b);
                }
                uint256 y;
                for (uint256 j = 0; j < 5; j++) y += F.mul(gp[j], _e(g.E2, tb + j * s.nq + q));
                r += F.mul(F.red(x), F.red(y));
            }
            r = F.red(r);
        }
    }

    // ---------------------------------------------------------------- equations between messages. A message is value + pad; `C[i]` collects the weight of pad i.
    // A claim enters with factor f, an equation with -f (written m below): then message i adds m coef X[i] to the public value and m coef to C[i].

    struct Q { uint256 pr; uint256 k; uint256 e; }                         // pairs of multiplied pads; products so far; equations so far

    function _fac(G memory g, Q memory q) private pure returns (uint256) { unchecked { return F.at(g.tp, g.NC + 1 + q.e++); } }
    function _add(G memory g, uint256 i, uint256 v) private pure { unchecked { F.set(g.C, i, F.red(F.at(g.C, i) + v)); } }

    /// @dev y times the product of messages a and b
    function _mul(G memory g, Q memory q, uint256 y, uint256 a, uint256 b) private pure {
        unchecked {
            uint256 ya = F.mul(y, F.at(g.X, a));
            _add(g, b, ya);
            _add(g, a, F.mul(y, F.at(g.X, b)));
            F.set(g.C, g.s.NP + q.k, F.neg(y));
            g.sum += F.neg(F.mul(ya, F.at(g.X, b)));
            F.set(q.pr, q.k++, a << 128 | b);
        }
    }

    /// @dev n rounds of a sumcheck, last one first: weight w of the final claim -> weight of the first one. Messages: coefficients 0, 2, .., deg
    function _rounds(G memory g, uint256 w, uint256 pt, uint256 n, uint256 id, uint256 deg) private pure returns (uint256 r) {
        uint256 c = g.C;
        assembly ("memory-safe") {
            function times(a, h, b) -> q {                                // a: low 16 bits of a factor, h: the rest
                h := mulmod(h, b, not(2))
                q := add(add(mulmod(a, b, not(2)), shl(16, and(h, mload(M15)))),
                    mul(and(shr(15, h), mload(M49)), 0xffffff))
                q := sub(q, mul(and(shr(31, mul(and(shr(31, q), mload(M33)), 2164392967)), mload(M33)), 0x7f000001))
            }
            let k := mload(K8)
            c := add(c, shl(5, add(id, mul(n, deg))))
            for { let p := add(pt, shl(5, n)) } gt(p, pt) {} {
                p := sub(p, 0x20)
                let x := mload(p)
                let h := and(shr(16, x), mload(M48))
                x := and(x, mload(M16))
                let e := c
                c := sub(c, shl(5, deg))
                let v := times(x, h, w)
                mstore(c, sub(add(w, k), shl(1, v)))
                w := v
                for { let o := add(c, 0x20) } lt(o, e) { o := add(o, 0x20) } {
                    v := times(x, h, v)
                    mstore(o, sub(add(v, k), w))
                }
            }
            r := w
        }
    }

    function _equations(G memory g) internal pure {
        unchecked {
            Sh memory s = g.s; assembly ("memory-safe") { s := SHAPE }
            Q memory q = Q(F.alloc(s.K3), 0, 0);
            _tree(g, q);
            uint256 r = F.ld(g.z);                                        // last line challenge of the lookup argument
            _line(g, g.id1 - 4, r, F.red(F.neg(F.at(g.tp, 1))));
            _eq1(g, q, r);
            _claimMessages(g);
            _eq2(g, q);
            // sumcheck over the products of pads
            uint256 m = g.id2 + 31;
            uint256 f = _fac(g, q);
            _rounds(g, F.red(F.neg(f)), g.rt, s.k3, m + 6, 3);
            uint256 v0 = F.ld(g.v3); uint256 v1 = F.at(g.v3, 1); uint256 v2 = F.at(g.v3, 2);
            g.sum += F.mul(F.mul(f, F.eqn(g.zt, g.rt, s.k3)), F.sub(F.mul(v0, v1), v2));
            for (uint256 i = 0; i < 3; i++) F.set(q.pr, q.k++, (m + 2 * i) << 128 | (m + 2 * i + 1));
            g.sum += F.dotp(g.X, g.C, F.min(s.NP, 512)) + (s.NP > 512 ? F.dotp(g.X + 16384, g.C + 16384, F.min(s.NP - 512, 512)) : 0) + (s.NP > 1024 ? F.dotp(g.X + 32768, g.C + 32768, s.NP - 1024) : 0);
            (uint256 fa, uint256 fb, uint256 fd) = (_fac(g, q), _fac(g, q), _fac(g, q));
            g.sum += F.mul(fa, v0) + F.mul(fb, v1) + F.mul(fd, v2);
            uint256 er = F.eqTable(g.rt, s.k3, 1);
            for (uint256 i = 0; i < s.K3; i++) {
                uint256 e = F.at(er, i); uint256 p = F.at(q.pr, i);
                _add(g, p >> 128, F.mul(fa, e)); _add(g, p & 0xffffffff, F.mul(fb, e)); _add(g, s.NP + i, F.mul(fd, e));
            }
            g.sum = F.red(g.sum);
        }
    }

    /// @dev w times the point r of the line through messages i, i + 1
    function _line(G memory g, uint256 i, uint256 r, uint256 w) private pure {
        unchecked { uint256 v = F.mul(r, w); _add(g, i, F.sub(w, v)); _add(g, i + 1, v); }
    }

    function _tree(G memory g, Q memory q) private pure {
        unchecked {
            uint256 m = F.red(F.neg(_fac(g, q)));
            _mul(g, q, m, 0, 3); _mul(g, q, m, 1, 2);
            m = F.red(F.neg(_fac(g, q)));
            _mul(g, q, m, 2, 3); _add(g, 4, F.neg(m));
            uint256 f = _fac(g, q);
            _mul(g, q, F.red(F.neg(f)), 4, 5); g.sum += f;
            uint256 id = 6;
            uint256 c = g.c + 32;                                         // challenges of layer k: lambda, its point, the next line
            for (uint256 k = 1; k < g.s.n; k++) {
                f = _fac(g, q);
                uint256 v = id + 3 * k;
                uint256 w = _rounds(g, F.red(F.neg(f)), c + 32, k, id, 3);
                uint256 prev = k == 1 ? 0 : id - 4;
                uint256 r = F.ld(c - 32);
                _line(g, prev, r, w);
                _line(g, prev + 2, r, F.mul(F.ld(c), w));
                // the point of the layer above: its line challenge, then its own point
                uint256 e = F.mul(F.eqn(c - 32 * k, c + 64, k - 1), F.eq1(r, F.at(c, 1)));
                f = F.mul(f, e);
                _mul(g, q, f, v, v + 3); _mul(g, q, f, v + 1, v + 2); _mul(g, q, F.mul(f, F.ld(c)), v + 2, v + 3);
                id = v + 4; c += 32 * (k + 2);
            }
        }
    }

    function _eq1(G memory g, Q memory q, uint256 r) private pure {
        unchecked {
            Sh memory s = g.s; assembly ("memory-safe") { s := SHAPE }
            uint256 f = _fac(g, q);
            uint256 v = g.id1 + 2 + 2 * s.n1;
            uint256 w = _rounds(g, F.red(F.neg(f)), g.s1, s.n1, g.id1 + 2, 2);
            uint256 all = F.red(g.wl + _sw(g, s.UL, s.UT));                // weight of everything that is looked up or stored
            g.sum += F.mul(w, F.red(F.sub(F.sub(F.mul(g.al, all) + 1, all), g.Kt + g.K)));
            uint256 mw = F.red(F.neg(w));
            _add(g, g.id1, mw); _add(g, g.id1 + 1, mw);
            _line(g, g.id1 - 2, r, mw);
            for (uint256 k = 0; k < 7; k++) _mul(g, q, F.smul(f, F.pow2(-int256(s.n1 - (k < 6 ? s.n1m : s.n1h)))), v + 2 * k, v + 2 * k + 1);
        }
    }

    function _claimMessages(G memory g) private pure {
        unchecked {
            uint256 v = g.id1 + 2 + 2 * g.s.n1;
            uint256 p = g.tp;
            _add(g, g.id1, F.at(p, 2));
            for (uint256 k = 0; k < 7; k++) _add(g, v + 2 * k, F.at(p, 3 + k));
            _add(g, v + 1, F.at(p, 11)); _add(g, v + 3, F.at(p, 12)); _add(g, v + 5, F.at(p, 13)); _add(g, v + 11, F.at(p, 14)); _add(g, v + 13, F.at(p, 15));
            for (uint256 k = 0; k < 5; k++) _add(g, v + 14 + k, F.at(p, 16 + k));
            bytes17 at = hex"01020304060705080a090b0c0d16171819";  // which value of stage 2 claims 21 .. 37 are about
            v = g.id2;
            for (uint256 k = 0; k < 17; k++) _add(g, v + uint8(at[k]), F.at(p, 21 + k));
            for (uint256 k = 0; k < 4; k++) { _add(g, v + 14 + 2 * k, F.at(p, 38 + 5 * k)); _add(g, v + 15 + 2 * k, F.at(p, 39 + 5 * k)); }
            _add(g, v + 30, F.red(F.at(p, g.NC - 1) + F.mul(g.th, F.at(p, g.NC))));
            _add(g, v, F.at(p, g.NC));
        }
    }

    function _scl(G memory g, uint256 k) private pure returns (uint256) { unchecked { return F.pow2(-int256(g.s.nb - F.at(g.s.kb, k))); } }

    function _eq2(G memory g, Q memory q) private pure {
        unchecked {
            Sh memory s = g.s; assembly ("memory-safe") { s := SHAPE }
            uint256 v = g.id2;
            for (uint256 k = 0; k < 4; k++) { uint256 m = _fac(g, q); _mul(g, q, F.red(F.neg(m)), v + 14 + 2 * k, v + 15 + 2 * k); _add(g, v + 26 + k, m); }
            uint256 f = _fac(g, q);
            uint256 w = _rounds(g, F.red(F.neg(f)), g.s2, s.nb + s.ub, g.id2 - 4 * (s.nb + s.ub), 4);
            uint256 u1 = g.id1 + 2 + 2 * s.n1;                            // values of stage 1
            _add(g, g.id1 + 1, w); _add(g, u1 + 7, F.mul(F.at(g.be, 1), w)); _add(g, u1 + 9, F.mul(F.at(g.be, 2), w));
            for (uint256 i = 0; i < 5; i++) _add(g, u1 + 14 + i, F.mul(F.at(g.be, 3 + i), w));
            (uint256[9] memory c, uint256 s4, uint256 t4) = _weights2(g);
            for (uint256 i = 0; i < 9; i++) c[i] = F.smul(F.mul(f, c[i]), _scl(g, i));
            _mul(g, q, c[0], v, v + 1); _mul(g, q, c[1], v + 2, v + 3); _mul(g, q, c[2], v + 4, v + 5); _mul(g, q, c[3], v + 6, v + 7);
            (uint256 a4, uint256 b5) = (F.mul(c[4], F.at(g.be, 1)), F.mul(c[5], F.at(g.be, 2)));
            _mul(g, q, F.red(F.neg(F.mul(a4, t4))), v + 8, v + 9);
            _add(g, v + 8, F.mul(a4, s4));
            _mul(g, q, F.red(F.neg(b5)), v + 10, v + 11);
            _add(g, v + 10, F.mul(b5, _gh(g)));
            _mul(g, q, F.mul(c[6], F.at(g.be, 3)), v + 12, v + 12); _mul(g, q, F.mul(c[6], F.at(g.be, 4)), v + 26, v + 13); _mul(g, q, F.mul(c[6], F.at(g.be, 5)), v + 27, v + 13);
            uint256 y = F.mul(c[7], F.at(g.be, 6));
            _mul(g, q, y, v + 28, v + 22); _mul(g, q, F.mul(y, g.om), v + 28, v + 23);
            y = F.mul(c[8], F.at(g.be, 7));
            _mul(g, q, y, v + 29, v + 24); _mul(g, q, F.mul(y, g.om), v + 29, v + 25);
        }
    }

    /// @dev constant factors of the nine products at the end of stage 2; b4, a4: the projections' two sums
    function _weights2(G memory g) private pure returns (uint256[9] memory c, uint256 a4, uint256 b4) {
        unchecked {
            Sh memory s = g.s; assembly ("memory-safe") { s := SHAPE }
            (uint256 L, uint256 du, uint256 fu) = (s.L, s.du, s.fu);
            c[0] = 1;
            uint256 hz = 1;
            for (uint256 i = 0; i < s.ub; i++) hz = F.mul(F.red(F.sub(1, 2 * F.mul(F.at(g.zl, i), F.at(g.s2l, i)))), hz);
            c[1] = F.mul(F.mul(g.kap, hz), _tw(g, 1, 0, _l(g, LG1), 0, L * fu, 1, 0, 0));
            {                                                             // attention mix: heads in runs of 2^(lT - 6) units, positions up to t
                uint256 p = g.s2 + 32 * (s.nb - F.at(s.kb, 2));
                uint256 k = F.at(s.kb, 2) + 6 - s.lT;
                uint256 v = F.mul(_s(Ten(0, F.eqTable(p, k, 1), 31), 0, g.Ws, _l(g, LO1), L * du), F.eqn(g.zl, p + 32 * k, s.ub - 6));
                c[2] = F.mul(F.mul(g.kap, v), F.prefix(g.s2 + 32 * (s.nb + s.ub - s.lT), s.lT, g.t + 1));
                p = g.s2 + 32 * (s.nb - F.at(s.kb, 3));                    // scores: heads by 64 dimensions
                k = F.at(s.kb, 3) + s.lT - 6;
                v = _s(Ten(0, F.eqTable(p, k, 1), 31), 0, g.Ws, _l(g, LA1), L * s.au);
                c[3] = F.red(F.neg(F.mul(v, F.eqn(g.zl, p + 32 * k, s.ub - s.lT))));
            }
            uint256 ez = F.eqn(g.zl, g.s2l, s.ub);
            (a4, b4) = _projectionWeights(g);
            c[4] = F.smul(ez, F.pow2(-int256(s.kP)));
            c[5] = F.mul(ez, _tw(g, 5, 0, _l(g, LX1), du, du, 2 * L, g.em, 32));
            // sums over instances in closed form: du is a power of two
            uint256 pm = g.s1 + 32 * (s.n1 - s.n1m);
            uint256 kd = F.clog2(du);
            uint256 last = F.at(pm, s.n1m - 1);
            c[6] = _match(g, pm, s.n1m, F.at(s.kb, 6) - kd, 6, s.M);
            c[7] = F.mul(F.red(F.sub(1, last)), _match(g, pm, s.n1m - 1, F.at(s.kb, 7) - kd, 7, L));
            uint256 r;
            for (uint256 l = 0; l < L; l++) r += F.mul(F.at(g.em, 2 * l + 1), F.at(g.l8, l));
            c[8] = F.red(r);
        }
    }

    /// @dev The projections' two sums: units of array 4 of stage 2 times those of lookups LP2 (b), and of LP2 and LP3 combined (a), times the weight of
    /// the instance: attention for the first nk units of a layer, the MLP for the rest. All three tables start at multiples of 32 units, so
    /// one set of sums over blocks serves both
    function _projectionWeights(G memory g) private pure returns (uint256 a, uint256 b) {
        unchecked {
            Sh memory s = g.s; assembly ("memory-safe") { s := SHAPE }
            Ten memory t = _tn(g, 4);
            uint256 nb = (s.L * s.pu + 31) >> 5;
            uint256 o = F.alloc(nb);                                      // per block: sum of partial sums times instance weights
            _blockSums(o, g.TW.pt, g.em, s.L, s.du + s.kvu, 2 * s.fu);
            uint256 h2 = g.W.hi + (_l(g, LP2) & ~uint256(31));
            uint256 h3 = g.W.hi + (_l(g, LP3) & ~uint256(31));
            for (uint256 i = 0; i < nb; i++) {
                uint256 v = F.mul(F.at(t.hi, i), F.at(o, i));
                b += F.mul(v, F.at(h2, i)); a += F.mul(v, F.at(h3, i));
            }
            b = F.red(b);
            a = F.red(F.mul(_gh(g), b) + F.mul(g.g2, F.red(a)));
        }
    }

    /// @dev L times: n1 units with weight em[2 l], n2 units with weight em[2 l + 1]; summed per block of 32 units
    function _blockSums(uint256 o, uint256 pt, uint256 em, uint256 L, uint256 n1, uint256 n2) private pure {
        if (L == 0) return;
        assembly ("memory-safe") {
            function rd(x) -> r { r := sub(x, mul(and(shr(31, mul(and(shr(31, x), mload(M33)), 2164392967)), mload(M33)), 0x7f000001)) }
            let c := 0                                                    // unit within the block
            let l := 0
            let h := 0
            for { let e := add(em, shl(6, L)) } lt(em, e) { em := add(em, 0x20) } {
                let m := n1
                n1 := n2                                                  // the two counts take turns
                n2 := m
                let k := mload(em)
                for {} m {} {
                    let v := sub(32, c)
                    if gt(v, m) { v := m }
                    m := sub(m, v)
                    let x := add(pt, shl(5, c))
                    c := add(c, v)
                    x := sub(add(mload(add(pt, shl(5, c))), mload(K8)), mload(x))
                    l := add(l, mulmod(and(k, mload(M16)), x, not(2)))
                    h := add(h, mulmod(and(shr(16, k), mload(M48)), x, not(2)))
                    if eq(c, 32) { mstore(o, rd(add(l, shl(16, rd(h))))) o := add(o, 0x20) c := 0 l := 0 h := 0 }
                }
            }
            if c { mstore(o, rd(add(l, shl(16, rd(h))))) }
        }
    }

    /// @dev sum over i < n of eq(p, i), kp variables, times eq(the first kt variables of group k of stage 2, i)
    function _match(G memory g, uint256 p, uint256 kp, uint256 kt, uint256 k, uint256 n) private pure returns (uint256) {
        unchecked {
            uint256 t = g.s2 + 32 * (g.s.nb - F.at(g.s.kb, k));
            uint256 m = F.min(kp, kt);
            return F.mul(F.mul(F.zeros(p, kp - m), F.zeros(t, kt - m)), F.prefix2(p + 32 * (kp - m), t + 32 * (kt - m), m, n));
        }
    }

    // ---------------------------------------------------------------- the pads: four base field cells each

    function _pads(G memory g) internal pure returns (uint256 r) {
        unchecked {
            Sh memory s = g.s; assembly ("memory-safe") { s := SHAPE }
            uint256 n = s.NP + s.K3;
            uint256 per = s.u / 4;
            uint256 e = F.eqSplit(g.sl, s.ub - 2);
            for (uint256 q = 0; q * per < n; q++) r += F.mul(_e(g.E, s.aPad + q), F.dot(e, g.C + 32 * q * per, F.min(per, n - q * per)));
            e = F.eqTable(g.sl + 32 * (s.ub - 2), 2, 1);
            uint256 x = F.red(F.times_x(F.at(e, 3)) + F.at(e, 2));
            x = F.red(F.times_x(x) + F.at(e, 1));
            x = F.red(F.times_x(x) + F.ld(e));
            r = F.mul(x, F.red(r));
        }
    }
}
