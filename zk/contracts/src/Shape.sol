// SPDX-License-Identifier: MIT
pragma solidity 0.8.28;

import {F} from "./F.sol";

/// @notice Sizes that follow from the public integers of a model. Units are blocks of u = 2^ub cells. PROTOCOL.md, section 3.
/// Restricted to what the contracts check: one column, one request, contexts up to u positions, no stacked tiles.
struct Sh {
    uint256 ub; uint256 L; uint256 d; uint256 f; uint256 H; uint256 KV; uint256 V; uint256 T;
    uint256 kP; uint256 kN; uint256 lc; uint256 ln; uint256 padU; uint256 maxD; uint256 mD; uint256 exD; uint256 qD; uint256 qs; uint256 qw; uint256 qi;
    uint256 gs; uint256 gi; uint256 ga; uint256 m1; uint256 kf; uint256 li; uint256 mf; uint256 Tw; uint256 lnw; uint256 padw; uint256 padD;
    // derived
    uint256 u; uint256 M; uint256 du; uint256 fu; uint256 kvu; uint256 pu; uint256 Vu; uint256 au; uint256 lT; uint256 lH; uint256 SR; uint256 lhu; uint256 nA;
    uint256 a; uint256 l; uint256 t; uint256 m; uint256 ts;             // memory: first unit of every witness family, lookup family, table, model vector, stored table
    uint256 DU; uint256 UA; uint256 UL; uint256 UT; uint256 UM; uint256 aMV; uint256 aPad; uint256 leaves; uint256 st;
    uint256 n; uint256 n1m; uint256 n1h; uint256 n1; uint256 nb; uint256 kb;          // variables: lookups; stage 1 (three); units of stage 2; memory: unit bits of its nine groups
    uint256 per; uint256 nlm; uint256 NI; uint256 nmv; uint256 nq; uint256 N;         // tiles: per layer, output head, before the model vectors, model vectors, per table column, all
    uint256 NP; uint256 K3; uint256 k3;                                 // pads used, products of pads, log2
    uint256 rcol; uint256 rowsA; uint256 rows2; uint256 K0;
}

/// @notice Unsupported: nothing is wrong, but these contracts cannot decide. BadProof: the proof is not one.
error Unsupported();
error BadProof();

library Shape {

    uint256 internal constant FIX = 36;                                    // integers before the static shifts: residual (2 L), rotary q, rotary k, softmax index (L each)
    uint256 internal constant NAF = 63;
    uint256 internal constant NLF = 48;
    uint256 internal constant NTF = 11;
    uint256 internal constant RXS = 11;                                    // largest shift of a residual step (table T_RX)
    uint256 internal constant NMF = 7;

    /// @dev integer i of the key, a 32-bit two's complement number; o: calldata offset of the key
    function int_(uint256 o, uint256 i) internal pure returns (int256 v) {
        assembly ("memory-safe") { v := signextend(3, shr(224, calldataload(add(o, shl(2, i))))) }
    }

    function count(uint256 L) internal pure returns (uint256) { unchecked { return FIX + 5 * L; } }

    function _up(uint256 a, uint256 b) private pure returns (uint256) { unchecked { return (a + b - 1) / b; } }

    /// @dev First units of n families, sizes given as pairs (how many families, size) packed in 32 + 32 bits. Families start at multiples of al, those
    /// with at least 4 al units at multiples of `big`
    function _sums(uint256[] memory z, uint256 n, uint256 al, uint256 big) private pure returns (uint256 p) {
        unchecked {
            p = F.alloc(n + 1);
            uint256 o = p;
            uint256 s;
            for (uint256 i = 0; i < z.length; i++) {
                uint256 v = uint32(z[i]);
                uint256 q = v >= 4 * al ? big : al;
                for (uint256 k = z[i] >> 32; k != 0; k--) { s = _up(s, q) * q; F.st(o, s); o += 32; s += v; }
            }
            F.st(o, _up(s, al) * al);
        }
    }

    function _p(uint256 k, uint256 s) private pure returns (uint256) { unchecked { return k << 32 | s; } }

    function _tables(Sh memory s, uint256 T) private pure returns (uint256) {
        unchecked {
            uint256 u = s.u;
            uint256 lT = F.clog2(T);
            uint256 SR = F.max(14, 6 + lT);
            uint256[] memory z = new uint256[](11);
            z[0] = _p(1, _up(2 << SR, u)); z[1] = _p(1, _up(11 * 1024, u)); z[2] = _p(1, _up((22 - s.kP) * 4096, u)); z[3] = _p(1, _up(8192, u)); z[4] = _p(1, _up(s.L * 1024, u));
            z[5] = _p(1, _up(65536, u)); z[6] = _p(1, _up(2048, u)); z[7] = _p(1, _up(1 << (2 * (13 + lT - SR)), u)); z[8] = _p(1, _up(4096, u)); z[9] = _p(1, _up(129, u)); z[10] = _p(1, _up(2 << RXS, u));
            return _sums(z, NTF, 1, 1);
        }
    }

    function read(uint256 o) internal pure returns (Sh memory s) {
        unchecked {
            for (uint256 i = 0; i < FIX; i++) if (uint256(int_(o, i)) >> 24 != 0) revert Unsupported(); // so nothing below can overflow
            (s.ub, s.L, s.d, s.f, s.H, s.KV, s.V, s.T) = (_u(o, 0), _u(o, 1), _u(o, 2), _u(o, 3), _u(o, 4), _u(o, 5), _u(o, 6), _u(o, 7));
            (s.kP, s.kN) = (_u(o, 8), _u(o, 9));
            (s.lc, s.ln, s.padU, s.maxD, s.mD, s.exD) = (_u(o, 12), _u(o, 13), _u(o, 14), _u(o, 15), _u(o, 16), _u(o, 17));
            (s.qD, s.qs, s.qw, s.qi, s.gs, s.gi, s.ga) = (_u(o, 18), _u(o, 19), _u(o, 20), _u(o, 21), _u(o, 22), _u(o, 23), _u(o, 24));
            (s.m1, s.kf, s.li, s.mf, s.Tw, s.lnw, s.padw, s.padD) = (_u(o, 25), _u(o, 26), _u(o, 27), _u(o, 28), _u(o, 29), _u(o, 30), _u(o, 31), _u(o, 34));
            uint256 L = s.L;
            uint256 u = 1 << s.ub;
            s.u = u; s.M = 2 * L + 1; s.du = s.d / u; s.fu = s.f / u; s.kvu = 128 * s.KV / u; s.pu = s.du + s.kvu + 2 * s.fu; s.Vu = _up(s.V, u); s.au = s.H * s.T / u;
            s.lT = F.clog2(s.T); s.lH = F.clog2(s.H); s.SR = F.max(14, 6 + s.lT); s.lhu = _up(L * s.H, u);
            if (_u(o, 32) != 0 || _u(o, 35) != 8 || _u(o, 10) > 507 || _u(o, 10) == 0 || s.kN == 0 || s.kN > 14 || s.kP == 0 || s.kP > 14 || s.d % u != 0 || s.f % u != 0 || (128 * s.KV) % u != 0 || s.H * 64 != s.d || s.T & (s.T - 1) != 0 || (s.H * s.T) % u != 0
                || s.padD == 0 || s.m1 < s.ub || s.lc < s.m1 || _u(o, 31) % u != 0 || s.padU * u < s.qs + 16 || s.padD * u < s.mD * s.qD || s.T > u || s.lT < 6 || s.M > u || s.kvu == 0 || s.du & (s.du - 1) != 0 || s.fu > 16 || s.T > s.Tw) revert Unsupported();
            for (uint256 i = 0; i < 2 * L; i++) { int256 a = int_(o, FIX + i); if (a > 10 || a < -20) revert Unsupported(); if (a > 0) s.nA++; }   // shifts that keep every rounding step unique
            for (uint256 i = 0; i < L; i++) { uint256 q = _u(o, FIX + 2 * L + i); uint256 k = _u(o, FIX + 3 * L + i); uint256 x = _u(o, FIX + 4 * L + i); if (q > 17 || k > 17 || x < 5 || x > 11) revert Unsupported(); }
            _families(s);
            _rest(s);
            // As Pub::derive in prover/circuit.h (PROTOCOL.md 7.3). The sum of d squares below 2^18 must stay below p - 2^(2 SR), or two entries of T_Q take the same
            // sum: that refuses d = 4096 at T = 512 and every d >= 8192. Two limbs of SR bits must stay below p: 2^32 > p = 2130706433 refuses SR >= 16, T >= 1024
            if ((s.d << 18) + (1 << (2 * s.SR)) > F.P) revert Unsupported();
            // What the other contracts take for granted and the native verifier does not need: with any other key they would call an honest proof false (PROTOCOL.md 10).
            //   du = 4            the runs of claim 21 start 2 du units apart and must agree modulo 8 (SpotAlgebra2._stage2), so du >= 4; du = 8 does not go with the next line
            //   9 <= fu <= 16     one layer to a unit in the MLP's unit vectors (_selections). So a layer has 21 to 28 units, padded to 32: entry l of the upper table (_stage2, _tiles)
            //   L >= 2            array 8 of stage 2 has L fu > 16 units, so that its table has two halves (_layers8); lookups LP2, LP3 have 32 units or more and start at a multiple of 32 (_projectionWeights)
            //   L au = 0 mod 8    attention in blocks of 8 units (_heads)
            //   lc - ub = 5 .. 8  a row has 1 to 8 blocks of 32 units (SpotAlgebra._matrices); below 5 the difference in the test wraps around
            //   m1 >= ub + 3      a row of a request has at least 8 units, the least that F.eqSplit takes (SpotAlgebra._matrices)
            //   mf >= 4           the last vector has at least 16 elements (SpotAdapter._last)
            //   kf <= mf + 1      no inner level is shorter than the step that folds it (SpotAdapter._levels)
            // The native verifier asks for mf >= 4 as well, and for the last condition: a key-value head serves H / KV heads (KV >= 1 is checked above).
            if (s.du != 4 || s.fu < 9 || L < 2 || (L * s.au) % 8 != 0
                || s.lc - s.ub - 5 > 3 || s.m1 < s.ub + 3 || s.mf < 4 || s.kf > s.mf + 1 || s.H % s.KV != 0) revert Unsupported();
        }
    }

    function _u(uint256 o, uint256 i) private pure returns (uint256) { return uint256(int_(o, i)); }

    function _families(Sh memory s) private pure {
        unchecked {
            uint256 L = s.L;
            uint256 u = s.u;
            uint256 nN = s.M * s.du;
            uint256[] memory z = new uint256[](20);
            z[0] = _p(4, nN); z[1] = _p(3, L * s.pu); z[2] = _p(1, L * s.fu); z[3] = _p(1, L * (s.du + s.kvu)); z[4] = _p(3, L * s.du); z[5] = _p(2, L * s.fu); z[6] = _p(1, s.nA * s.du);
            z[7] = _p(6, L * s.au); z[8] = _p(2, s.Vu); z[9] = _p(1, _up(s.M * s.d / 16, u)); z[10] = _p(1, _up(s.M * 32, u)); z[11] = z[9]; z[12] = z[10];
            z[13] = _p(1, _up(L * s.d / 16, u)); z[14] = _p(1, _up(L * 32, u)); z[15] = _p(1, _up((2 * L * (u / 32)) << F.clog2(s.fu), u)); z[16] = z[14]; z[17] = _p(2, s.lhu); z[18] = _p(29, 1); z[19] = _p(1, s.nA * s.du);
            s.a = _sums(z, NAF, 8, 8);
            uint256 seln = F.at(s.a, 31) - F.at(s.a, 23);
            z = new uint256[](17);
            z[0] = _p(5, L * s.au); z[1] = _p(5, nN); z[2] = _p(3, L * s.pu); z[3] = _p(1, L * s.fu); z[4] = _p(2, L * (s.du + s.kvu)); z[5] = _p(2, L * s.du); z[6] = _p(1, 2 * L * s.du); z[7] = _p(1, s.nA * s.du);
            z[8] = _p(2, L * s.fu); z[9] = _p(2, s.Vu); z[10] = _p(1, seln); z[11] = _p(1, s.lhu); z[12] = _p(16, 1);
            z[13] = _p(1, L * s.au); z[14] = _p(2, s.lhu); z[15] = _p(2, s.nA * s.du); z[16] = _p(1, 1);
            s.l = _sums(z, NLF, 8, 32);
            z = new uint256[](5);
            z[0] = _p(1, L * s.pu); z[1] = _p(1, 2 * L * s.du); z[2] = _p(1, _up(L * 1024, u)); z[3] = _p(1, L * s.kvu); z[4] = _p(1, _up(8192, u));
            {
                uint256[] memory y = new uint256[](6);
                (y[0], y[1], y[2], y[3], y[4], y[5]) = (z[0], z[1], z[2], z[3], z[4], _p(2, _up(4096, u)));
                s.m = _sums(y, NMF, 8, 8);
            }
            s.t = _tables(s, s.T);
            s.ts = _tables(s, s.Tw);
        }
    }

    function _rest(Sh memory s) private pure {
        unchecked {
            uint256 L = s.L;
            uint256 du = s.du;
            s.st = 1 << F.clog2(3 * du + s.fu);                           // units that enter the matrix products of a layer, padded
            uint256 nm = L * s.st + du + s.Vu;
            s.DU = (1 << (s.lc - s.ub)) - s.padU;
            s.UA = _up(F.at(s.a, NAF), s.DU) * s.DU;
            (s.UL, s.UT, s.UM) = (F.at(s.l, NLF), F.at(s.t, NTF), F.at(s.m, NMF));
            s.aMV = s.UA + _up(s.UT, 8) * 8;
            s.aPad = s.aMV + s.UM;
            s.leaves = s.UL + s.UT;
            s.n = s.ub + F.clog2(s.leaves);
            (s.n1m, s.n1h) = (F.clog2(s.M), F.clog2(L * s.H));
            s.n1 = F.max(s.n1m, s.n1h);
            uint256 k = F.alloc(9);
            uint256[9] memory c = [nm, L * s.fu, L * s.au, L * du, L * s.pu, 2 * L * du, s.M * du, L * du, L * s.fu];
            for (uint256 i = 0; i < 9; i++) { uint256 b = F.clog2(c[i]); F.set(k, i, b); s.nb = F.max(s.nb, b); }
            s.kb = k;
            s.per = (s.pu + du) * du + du * s.fu; s.nlm = s.Vu * du; s.NI = L * s.per + 2 * s.nlm; s.nmv = _up(s.UM, s.u); s.nq = _up(F.at(s.ts, NTF), s.u); s.N = s.NI + s.nmv + 5 * s.nq;
            // messages: root of the lookup tree, its layers, stage 1, stage 2, model vectors; then three dummy pairs and the sumcheck over products
            s.K3 = 4 + 3 * (s.n - 1) + 7 + 17 + 3;
            s.k3 = F.clog2(s.K3);
            s.NP = 6 + (s.n - 1) * (3 * s.n + 8) / 2 + 2 + 2 * s.n1 + 19 + 4 * (s.nb + s.ub) + 30 + 1 + 6 + 3 * s.k3;
            s.rcol = s.UA / s.DU;
            s.rowsA = _up(s.aPad + _up(4 * (s.NP + s.K3), s.u), s.DU);
            s.rows2 = _up(s.N + s.padw / s.u, s.DU);
            s.K0 = 2 + F.clog2(F.max(s.rcol, F.max(s.rowsA - s.rcol, s.rows2 + 1)));
        }
    }

    /// @notice Shape of the matrix that a request of n positions is committed in: log2 of the row length, positions per row, data rows
    function request(Sh memory s, uint256 n) internal pure returns (uint256 lc, uint256 per, uint256 rows) {
        unchecked {
            lc = F.max(s.m1, s.ub + F.clog2(s.padD + 1));
            for (;; lc++) {
                uint256 w = (1 << (lc - s.ub)) - s.padD;
                per = w / (s.L * s.kvu);
                if (per != 0) { rows = _up(n, per); if (rows <= s.maxD) return (lc, per, rows); }
                else if (_up(n * s.L * s.kvu, w) <= s.maxD) revert Unsupported();                       // rows shorter than a position
            }
        }
    }
}
