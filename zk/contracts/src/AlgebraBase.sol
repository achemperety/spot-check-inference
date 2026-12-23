// SPDX-License-Identifier: MIT
pragma solidity 0.8.28;

import {F, M33, M48, M16, M15, M49, K8} from "./F.sol";
import {Sh, Shape} from "./Shape.sol";

/// @notice What the two halves of the arithmetic share: the state, and sums over tensor tables. The first half hands its whole memory from
/// BASE on to the second, so every address in it stays valid.
/// @dev Nearly all the work has the form: sum over j < n of X[x + j] Y[y + j], where X and Y are tables of eq values, tensor products of a small
/// high and a small low table. Two routines: `_sum` walks the low tables term by term; `_fast` needs both starts to agree modulo 8 and
/// takes up to 32 terms at once out of a table of partial sums.
abstract contract AlgebraBase {
    struct Ten { uint256 hi; uint256 lo; uint256 lb; }                   // X[i] = hi[i >> lb] lo[i mod 2^lb]; hi = 0 stands for 1
    struct Mat { uint256 er; uint256 s; uint256 w; }                      // Y[i] = er[i / w] s[i mod w]; s is a split table; er = 0 stands for 1
    struct Cut { uint256 pt; uint256 hi; uint256 w; }                      // for `_fast`: partial sums; weights of the blocks of 32 units, eight places per row; row width

    struct G {
        Sh s;                                                             // always at SHAPE; functions say so to the compiler, which then folds the addresses
        uint256 rot; uint256 np; uint256 t; uint256 tok; uint256 next; uint256 out; uint256 nw;       // rotary row (calldata); positions, column; opened weight positions
        uint256 c;                                                        // challenges of the lookup argument, in the order drawn
        uint256 al; uint256 g1; uint256 g2; uint256 g3; uint256 g4; uint256 kap; uint256 om; uint256 be; uint256 ch; uint256 th;
        uint256 z; uint256 zl; uint256 s1; uint256 s2; uint256 s2l; uint256 zt; uint256 rt; uint256 rho; uint256 sl; uint256 fin; uint256 nF;     // points; ..l: their last ub coordinates; fin: of the final claim
        Ten W; Mat Ws; Mat E; Mat E2; Mat ED; Mat one;                     // lookup units; rows x units of the witness, of the folded weights, of the request; cells of a unit
        Cut WE; Cut TE; Cut TW;                                           // lookup units, units of stage 2 against witness units; units of stage 2 against lookup units
        uint256 PA; uint256 PB;                                           // partial sums of W's two tables
        uint256 l8;                                                       // the last array of stage 2, summed over the units of a layer
        uint256 el; uint256 hb; Mat Eg; uint256 eg;                       // low table of the units of a row, their variables; rows x groups of du units; units of a group
        uint256 em; uint256 Ez; uint256 Es; uint256 K; uint256 Nn; uint256 wl; uint256 Kt;
        uint256 SM; uint256 S0; uint256 S1;                               // sums over instances of em[m] eq(s, m): all, those of attention, of the MLP
        uint256 half; uint256 rq; uint256 rk; uint256 pa; uint256 pos;    // powers of two from the static shifts: softmax index, rotary q and k, residual; is the residual shift positive?
        uint256 T;                                                        // nine tensors of stage 2 (addresses)
        uint256 A; uint256 D; uint256 V;                                  // value of every claim at the final point: witness and folded weights, request; its public value
        uint256 X; uint256 C; uint256 tp; uint256 sum; uint256 NC;         // messages, weights of the pads, powers of tau, public part of the batched value, claims
        uint256 id1; uint256 id2; uint256 v3;                             // first message of stage 1, of the values of stage 2; three clear values
    }

    // witness families
    uint256 constant XS = 0; uint256 constant XT = 1; uint256 constant HH = 2; uint256 constant HLO = 3; uint256 constant PY = 4; uint256 constant Py = 5; uint256 constant PLO = 6; uint256 constant SIL = 7;
    uint256 constant RP = 8; uint256 constant RQ = 9; uint256 constant OO = 10; uint256 constant ORM = 11; uint256 constant PQ = 12; uint256 constant PRM = 13; uint256 constant XSP = 14; uint256 constant JJ = 15;
    uint256 constant FI = 16; uint256 constant EX = 17; uint256 constant PP = 18; uint256 constant QH = 19; uint256 constant QK = 20; uint256 constant DLO = 21; uint256 constant DHI = 22; uint256 constant E1A = 23;
    uint256 constant MX = 31; uint256 constant TOT = 32; uint256 constant SC = 33;
    // scalars, counted from SC, 8 units apart
    uint256 constant SH = 0; uint256 constant PWSH = 1; uint256 constant SS = 2; uint256 constant PWS = 3; uint256 constant EH = 4; uint256 constant MANT = 5; uint256 constant JX = 6; uint256 constant SLO = 7;
    uint256 constant SHI = 8; uint256 constant SUM = 9; uint256 constant SGA = 10; uint256 constant SXA = 11; uint256 constant THA = 12; uint256 constant HIA = 13; uint256 constant SGB = 14; uint256 constant SXB = 15;
    uint256 constant THB = 16; uint256 constant HIB = 17; uint256 constant DLH = 18; uint256 constant DHH = 19; uint256 constant SP = 20; uint256 constant PWSP = 21; uint256 constant ES = 22; uint256 constant SGO = 23;
    uint256 constant THO = 24; uint256 constant SOUT = 25; uint256 constant SREM = 26; uint256 constant HIO = 27; uint256 constant LU = 28;
    // lookup families
    uint256 constant LA1 = 0; uint256 constant LA2 = 1; uint256 constant LA3 = 2; uint256 constant LA4 = 3; uint256 constant LA5 = 4; uint256 constant LN1 = 5; uint256 constant LN2 = 6; uint256 constant LN3 = 7;
    uint256 constant LN4 = 8; uint256 constant LN5 = 9; uint256 constant LP1 = 10; uint256 constant LP2 = 11; uint256 constant LP3 = 12; uint256 constant LP4 = 13; uint256 constant LR1 = 14; uint256 constant LR2 = 15;
    uint256 constant LO1 = 16; uint256 constant LO2 = 17; uint256 constant LX1 = 18; uint256 constant LX2 = 19; uint256 constant LG1 = 20; uint256 constant LG2 = 21; uint256 constant LL1 = 22; uint256 constant LL2 = 23;
    uint256 constant LSEL = 24; uint256 constant LA6 = 25; uint256 constant C1 = 26;
    uint256 constant LA7 = 42; uint256 constant LA8 = 43; uint256 constant LA9 = 44; uint256 constant LX3 = 45; uint256 constant LX4 = 46; uint256 constant C11 = 47; uint256 constant XSH = 62;

    // Parameters of the sum under way, kept below BASE because the stack has no room for them
    uint256 private constant R_HI = 0xe00; uint256 private constant R_LO = 0xe20; uint256 private constant R_LB = 0xe40; uint256 private constant R_ER = 0xe60; uint256 private constant R_S = 0xe80; uint256 private constant R_W = 0xea0;
    uint256 private constant R_N = 0xee0; uint256 private constant R_XS = 0xf00; uint256 private constant R_YS = 0xf20; uint256 private constant R_K = 0xf40; uint256 private constant R_KS = 0xf60; uint256 private constant R_L = 0xf80; uint256 private constant R_H = 0xfa0; uint256 private constant R_CL = 0xfc0; uint256 private constant R_CH = 0xfe0;

    /// @dev One run: sum over j < n of X[i + j] Y[y + j]
    function _s(Ten memory X, uint256 i, Mat memory Y, uint256 y, uint256 n) internal pure returns (uint256 acc) {
        unchecked {
            (uint256 row, uint256 col) = (y / Y.w, y % Y.w);
            for (;;) {
                uint256 v = 1 << X.lb;
                uint256 c = i & (v - 1);
                v = F.min(F.min(v - c, n), Y.w - col);
                uint256 q = F.dot(Y.s + 64 * col, X.lo + 32 * c, v);
                c = X.hi;
                if (c != 0) q = F.mul(F.at(c, i >> X.lb), q);
                c = Y.er;
                if (c != 0) q = F.mul(F.at(c, row), q);
                acc += q;
                n -= v;
                if (n == 0) return F.red(acc);
                i += v; col += v;
                if (col == Y.w) { col = 0; row++; }
            }
        }
    }

    /// @dev One run with i = y modulo 8
    function _one(Cut memory p, uint256 hi, uint256 i, uint256 y, uint256 n) internal pure returns (uint256 acc) {
        unchecked {
            uint256 w = p.w;
            uint256 row = y / w;
            y -= row * w;
            row = p.hi + 256 * row;
            for (;;) {
                uint256 v; uint256 q;
                assembly ("memory-safe") {
                    v := sub(32, and(i, 31))
                    let c := and(y, 31)
                    if gt(v, sub(32, c)) { v := sub(32, c) }
                    if gt(v, n) { v := n }
                    if gt(v, sub(w, y)) { v := sub(w, y) }
                    q := add(mload(p), shl(5, add(mul(33, shr(3, and(sub(i, y), 31))), c)))                           // table number (i - y) / 8 mod 4, 33 entries each
                    q := sub(add(mload(add(q, shl(5, v))), mload(K8)), mload(q))
                }
                acc += F.mul(F.at(hi, i >> 5), F.mul(F.at(row, y >> 5), q));
                n -= v;
                if (n == 0) return F.red(acc);
                i += v; y += v;
                if (y == w) { y = 0; row += 256; }
            }
        }
    }

    /// @dev Repeated runs: sum over i < rep of k[i] times the sum over j < n of X[x + i xs + j] Y[y + i ys + j].
    /// k: address of the coefficients (0: ones), ks: their distance in bytes. xs, ys >= n unless rep = 1
    function _sum(Ten memory X, uint256 x, uint256 xs, Mat memory Y, uint256 y, uint256 ys, uint256 n, uint256 rep, uint256 k, uint256 ks) internal pure returns (uint256) {
        assembly ("memory-safe") { mcopy(R_HI, X, 0x60) mcopy(R_ER, Y, 0x60) mstore(R_XS, sub(xs, n)) mstore(R_YS, sub(ys, n)) mstore(R_N, n) mstore(R_K, k) mstore(R_KS, ks) }
        return _walk(x, y, rep);
    }

    /// @dev The same for x = y modulo 8 in every run
    function _fast(Cut memory c, uint256 hi, uint256 x, uint256 xs, uint256 y, uint256 ys, uint256 n, uint256 rep, uint256 k, uint256 ks) internal pure returns (uint256) {
        assembly ("memory-safe") { mstore(R_HI, hi) mstore(R_LO, mload(c)) mstore(R_ER, mload(add(c, 0x20))) mstore(R_W, mload(add(c, 0x40))) mstore(R_XS, sub(xs, n)) mstore(R_YS, sub(ys, n)) mstore(R_N, n) mstore(R_K, k) mstore(R_KS, ks) }
        return _jump(x, y, rep);
    }

    /// @dev Terms with the same entry of X's high table and the same row of Y are added up before they are multiplied by those two.
    /// i: index into X; col, row: place in Y; cur: high entry (upper half) and row the sums l + 2^16 h belong to
    function _walk(uint256 i, uint256 col, uint256 rep) private pure returns (uint256 acc) {
        if (rep == 0) return 0;                                           // an early exit also keeps the compiler from copying this into its callers
        assembly ("memory-safe") {
            function rd(x) -> y { y := sub(x, mul(and(shr(31, mul(and(shr(31, x), mload(M33)), 2164392967)), mload(M33)), 0x7f000001)) }
            function times(a, b) -> y {
                let h := mulmod(and(shr(16, a), mload(M48)), b, not(2))
                y := rd(add(add(mulmod(and(a, mload(M16)), b, not(2)), shl(16, and(h, mload(M15)))), mul(and(shr(15, h), mload(M49)), 0xffffff)))
            }
            function flush(cur, l, h) -> y {
                y := rd(add(l, shl(16, rd(h))))
                let t := mload(R_ER)
                if t { y := times(mload(add(t, shl(5, and(cur, 0xffffffffffffffff)))), y) }
                t := mload(R_HI)
                if t { y := times(mload(add(t, shl(5, shr(128, cur)))), y) }
            }
            // v terms from s[col], lo[i]: sums added to the two words at R_L
            function terms(a, b, v) {
                let l := mload(R_L)
                let h := mload(R_H)
                if and(v, 1) {
                    let x := mload(b)
                    l := add(l, mulmod(mload(a), x, not(2)))
                    h := add(h, mulmod(mload(add(a, 0x20)), x, not(2)))
                    b := add(b, 0x20)
                    a := add(a, 0x40)
                    v := sub(v, 1)
                }
                if and(v, 2) {
                    let x := mload(b)
                    l := add(l, mulmod(mload(a), x, not(2)))
                    h := add(h, mulmod(mload(add(a, 0x20)), x, not(2)))
                    x := mload(add(b, 0x20))
                    l := add(l, mulmod(mload(add(a, 0x40)), x, not(2)))
                    h := add(h, mulmod(mload(add(a, 0x60)), x, not(2)))
                    b := add(b, 0x40)
                    a := add(a, 0x80)
                    v := sub(v, 2)
                }
                for { v := add(b, shl(5, v)) } lt(b, v) { b := add(b, 0x80) a := add(a, 0x100) } {
                    let x := mload(b)
                    l := add(l, mulmod(mload(a), x, not(2)))
                    h := add(h, mulmod(mload(add(a, 0x20)), x, not(2)))
                    x := mload(add(b, 0x20))
                    l := add(l, mulmod(mload(add(a, 0x40)), x, not(2)))
                    h := add(h, mulmod(mload(add(a, 0x60)), x, not(2)))
                    x := mload(add(b, 0x40))
                    l := add(l, mulmod(mload(add(a, 0x80)), x, not(2)))
                    h := add(h, mulmod(mload(add(a, 0xa0)), x, not(2)))
                    x := mload(add(b, 0x60))
                    l := add(l, mulmod(mload(add(a, 0xc0)), x, not(2)))
                    h := add(h, mulmod(mload(add(a, 0xe0)), x, not(2)))
                }
                mstore(R_L, l)
                mstore(R_H, h)
            }
            let row := div(col, mload(R_W))
            col := sub(col, mul(row, mload(R_W)))
            let cur := or(shl(128, shr(mload(R_LB), i)), row)
            mstore(R_L, 0)
            mstore(R_H, 0)
            mstore(R_CL, 0)
            mstore(R_CH, 0)
            for {} rep { rep := sub(rep, 1) } {
                let m := mload(R_N)
                for {} m {} {
                    let v := shl(mload(R_LB), 1)
                    let c := and(i, sub(v, 1))
                    v := sub(v, c)
                    if gt(v, m) { v := m }
                    if gt(v, sub(mload(R_W), col)) { v := sub(mload(R_W), col) }
                    let key := or(shl(128, shr(mload(R_LB), i)), row)
                    if xor(key, cur) {
                        switch mload(R_K)
                        case 0 { acc := add(acc, flush(cur, mload(R_L), mload(R_H))) mstore(R_L, 0) mstore(R_H, 0) }
                        default { acc := add(acc, flush(cur, mload(R_CL), mload(R_CH))) mstore(R_CL, 0) mstore(R_CH, 0) }
                        cur := key
                    }
                    terms(add(mload(R_S), shl(6, col)), add(mload(R_LO), shl(5, c)), v)
                    if mload(R_K) {
                        let q := rd(add(mload(R_L), shl(16, rd(mload(R_H)))))
                        mstore(R_L, 0)
                        mstore(R_H, 0)
                        key := mload(mload(R_K))
                        mstore(R_CL, add(mload(R_CL), mulmod(and(key, mload(M16)), q, not(2))))
                        mstore(R_CH, add(mload(R_CH), mulmod(and(shr(16, key), mload(M48)), q, not(2))))
                    }
                    i := add(i, v)
                    col := add(col, v)
                    m := sub(m, v)
                    if eq(col, mload(R_W)) { col := 0 row := add(row, 1) }
                }
                i := add(i, mload(R_XS))
                col := add(col, mload(R_YS))
                if iszero(lt(col, mload(R_W))) { if gt(rep, 1) { m := div(col, mload(R_W)) col := sub(col, mul(m, mload(R_W))) row := add(row, m) } }
                if mload(R_K) { mstore(R_K, add(mload(R_K), mload(R_KS))) }
            }
            switch mload(R_K)
            case 0 { acc := rd(add(acc, flush(cur, mload(R_L), mload(R_H)))) }
            default { acc := rd(add(acc, flush(cur, mload(R_CL), mload(R_CH)))) }
        }
    }

    /// @dev Cut at the block boundaries of both tables; the 32 x 32 low products are a difference of partial sums. Block weights of a row of
    /// width w (a multiple of 8) sit eight places apart
    function _jump(uint256 i, uint256 y, uint256 rep) private pure returns (uint256 acc) {
        if (rep == 0) return 0;                                           // an early exit also keeps the compiler from copying this into its callers
        assembly ("memory-safe") {
            function rd(x) -> r { r := sub(x, mul(and(shr(31, mul(and(shr(31, x), mload(M33)), 2164392967)), mload(M33)), 0x7f000001)) }
            function times(a, b) -> r {
                let h := mulmod(and(shr(16, a), mload(M48)), b, not(2))
                r := rd(add(add(mulmod(and(a, mload(M16)), b, not(2)), shl(16, and(h, mload(M15)))), mul(and(shr(15, h), mload(M49)), 0xffffff)))
            }
            function flush(cur, l, h) -> r {
                r := times(mload(add(mload(R_ER), shl(5, and(cur, 0xffffffffffffffff)))), rd(add(l, shl(16, rd(h)))))
                r := times(mload(add(mload(R_HI), shl(5, shr(128, cur)))), r)
            }
            let w := mload(R_W)
            let row := div(y, w)
            y := sub(y, mul(row, w))
            row := shl(3, row)
            let cur := or(shl(128, shr(5, i)), add(row, shr(5, y)))
            let l := 0
            let h := 0
            for {} rep { rep := sub(rep, 1) } {
                let m := mload(R_N)
                for {} m {} {
                    let c := and(y, 31)
                    let v := sub(32, and(i, 31))
                    if gt(v, sub(32, c)) { v := sub(32, c) }
                    if gt(v, m) { v := m }
                    if gt(v, sub(w, y)) { v := sub(w, y) }
                    {
                        let key := or(shl(128, shr(5, i)), add(row, shr(5, y)))
                        if xor(key, cur) { acc := add(acc, flush(cur, l, h)) l := 0 h := 0 cur := key }
                    }
                    c := add(mload(R_LO), shl(5, add(mul(33, shr(3, and(sub(i, y), 31))), c)))                    // table number (i - y) / 8 mod 4, 33 entries each
                    c := sub(add(mload(add(c, shl(5, v))), mload(K8)), mload(c))
                    switch mload(R_K)
                    case 0 { l := add(l, c) }
                    default {
                        let k := mload(mload(R_K))
                        l := add(l, mulmod(and(k, mload(M16)), c, not(2)))
                        h := add(h, mulmod(and(shr(16, k), mload(M48)), c, not(2)))
                    }
                    i := add(i, v)
                    y := add(y, v)
                    m := sub(m, v)
                    if eq(y, w) { y := 0 row := add(row, 8) }
                }
                i := add(i, mload(R_XS))
                y := add(y, mload(R_YS))
                if iszero(lt(y, w)) { if gt(rep, 1) { m := div(y, w) y := sub(y, mul(m, w)) row := add(row, shl(3, m)) } }
                if mload(R_K) { mstore(R_K, add(mload(R_K), mload(R_KS))) }
            }
            acc := rd(add(acc, flush(cur, l, h)))
        }
    }

    /// @dev partial sums for `_one` and `_fast`: entry i of table c is the sum over j < i of b[j] a[(j + 8 c) mod 32]; the first n of the four tables
    function _cuts(uint256 a, uint256 b, uint256 n) internal pure returns (uint256 p) {
        unchecked {
            p = F.alloc(33 * n);
            uint256 o = p;
            for (uint256 c = 0; c < 8 * n; c += 8) {
                uint256 v = 0;
                F.st(o, 0);
                for (uint256 j = 0; j < 32; j++) { o += 32; v = F.red(v + F.mul(F.at(b, j), F.at(a, (j + c) & 31))); F.st(o, v); }
                o += 32;
            }
        }
    }

    /// @dev The same for runs that start at multiples of 8, from the points behind a and b (five variables each). The sum over 8 places is a product.
    /// Per table c: 5 partial sums, over 0 .. 4 eights; then the partial sums within one eight, 8 of them; then the 16 factors these take
    function _steps(uint256 a, uint256 b) internal pure returns (uint256 p) {
        unchecked {
            p = F.alloc(44);
            uint256 v = 0;
            {
                uint256 al = F.eqTable(a + 64, 3, 1);
                uint256 bl = F.eqTable(b + 64, 3, 1);
                for (uint256 j = 0; j < 8; j++) { F.set(p, 20 + j, v); v = F.red(v + F.mul(F.at(bl, j), F.at(al, j))); }
            }
            a = F.eqTable(a, 2, 1);
            b = F.eqTable(b, 2, 1);
            for (uint256 c = 0; c < 4; c++) {
                uint256 x = 0;
                F.set(p, 5 * c, 0);
                for (uint256 j = 0; j < 4; j++) {
                    uint256 q = F.mul(F.at(b, j), F.at(a, (j + c) & 3));
                    F.set(p, 28 + 4 * c + j, q);
                    x = F.red(x + F.mul(q, v));
                    F.set(p, 5 * c + j + 1, x);
                }
            }
        }
    }

    /// @dev One run of X (blocks of 32: hx) against rows of w units (blocks: hy, eight places per row); both starts are multiples of 8
    function _coarse(uint256 p, uint256 hy, uint256 w, uint256 hx, uint256 i, uint256 y, uint256 n) internal pure returns (uint256 acc) {
        unchecked {
            hy += 256 * (y / w);
            y %= w;
            for (;;) {
                uint256 a = y & 31;
                uint256 v = F.min(F.min(32 - (i & 31), 32 - a), F.min(n, w - y));
                uint256 c = ((i - y) & 31) >> 3;
                uint256 q = F.sub(F.at(p, 5 * c + ((a + v) >> 3)), F.at(p, 5 * c + (a >> 3)));
                if (v & 7 != 0) q += F.mul(F.at(p, 28 + 4 * c + ((a + v) >> 3)), F.at(p, 20 + (v & 7)));
                acc += F.mul(F.at(hx, i >> 5), F.mul(F.at(hy, y >> 5), q));
                n -= v;
                if (n == 0) return F.red(acc);
                i += v; y += v;
                if (y == w) { y = 0; hy += 256; }
            }
        }
    }

    function _l(G memory g, uint256 i) internal pure returns (uint256) { return F.at(g.s.l, i); }
    function _a(G memory g, uint256 i) internal pure returns (uint256) { return F.at(g.s.a, i); }

    /// @dev weights of lookup family lf against cells of witness family fam, both from their start
    function _wa(G memory g, uint256 lf, uint256 fam, uint256 n) internal pure returns (uint256) { return _one(g.WE, g.W.hi, _l(g, lf), _a(g, fam), n); }

    /// @dev repeated runs over the same two families, xs units apart in both
    function _wr(G memory g, uint256 lf, uint256 fam, uint256 xs, uint256 n, uint256 rep, uint256 k, uint256 ks) internal pure returns (uint256) { return _fast(g.WE, g.W.hi, _l(g, lf), xs, _a(g, fam), xs, n, rep, k, ks); }

    function _e(Mat memory m, uint256 i) internal pure returns (uint256) {
        unchecked { uint256 q = m.s + 64 * (i % m.w); return F.mul(F.at(m.er, i / m.w), F.ld(q) + (F.ld(q + 32) << 16)); }
    }

    function _cell(G memory g, uint256 i) internal pure returns (uint256) { return _e(g.one, i); }

    function _w(G memory g, uint256 i) internal pure returns (uint256) { return _tens(g.W, i); }

    function _tens(Ten memory x, uint256 i) internal pure returns (uint256) {
        unchecked { uint256 v = F.at(x.lo, i & ((1 << x.lb) - 1)); return x.hi == 0 ? v : F.mul(F.at(x.hi, i >> x.lb), v); }
    }

    function _sums(uint256 t, uint256 n) internal pure returns (uint256 p) {
        unchecked { p = F.alloc(n + 1); uint256 v; for (uint256 i = 0; i < n; i++) { v = F.red(v + F.at(t, i)); F.set(p, i + 1, v); } }
    }

    /// @dev sum of the lookup weights below unit i
    function _below(G memory g, uint256 i) internal pure returns (uint256) {
        unchecked { uint256 h = i >> 5; uint256 r = F.at(g.PA, h); i &= 31; return i == 0 ? r : r + F.mul(F.at(g.W.hi, h), F.at(g.PB, i)); }
    }

    /// @dev the same from unit i on, n units
    function _sw(G memory g, uint256 i, uint256 n) internal pure returns (uint256) { unchecked { return F.red(F.sub(_below(g, i + n), _below(g, i))); } }

    /// @dev sum over i < rep of k[i] times the lookup weights of units x + i xs .. x + i xs + n - 1, n <= 32
    function _sws(G memory g, uint256 x, uint256 xs, uint256 n, uint256 rep, uint256 k, uint256 ks) internal pure returns (uint256 r) {
        unchecked {
            uint256 hi = g.W.hi;
            uint256 pb = g.PB;
            uint256 cur = x >> 5;
            uint256 l; uint256 h;
            for (; rep != 0; rep--) {
                uint256 q = F.ld(k);
                uint256 a = x & 31;
                uint256 e = F.min(a + n, 32);
                for (uint256 b = x >> 5;;) {
                    if (b != cur) { r += F.mul(F.at(hi, cur), F.red(l + (F.red(h) << 16))); (l, h, cur) = (0, 0, b); }
                    assembly ("memory-safe") {
                        let v := sub(add(mload(add(pb, shl(5, e))), mload(K8)), mload(add(pb, shl(5, a))))
                        l := add(l, mulmod(and(q, mload(M16)), v, not(2)))
                        h := add(h, mulmod(and(shr(16, q), mload(M48)), v, not(2)))
                    }
                    if (a + n <= 32 || a == 0) break;                     // at most two blocks per run
                    e = a + n - 32; a = 0; b++;
                }
                x += xs; k += ks;
            }
            r = F.red(r + F.mul(F.at(hi, cur), F.red(l + (F.red(h) << 16))));
        }
    }

    function _tn(G memory g, uint256 i) internal pure returns (Ten memory q) { uint256 a = F.at(g.T, i); assembly ("memory-safe") { q := a } }

    function _gh(G memory g) internal pure returns (uint256) { unchecked { return F.red(g.g1 + 0x3f800001); } }             // 1/2 + gamma

    /// @dev eq(v, i), k variables
    function _bits(uint256 v, uint256 k, uint256 i) internal pure returns (uint256 r) {
        unchecked { r = 1; for (uint256 j = 0; j < k; j++) { uint256 x = F.at(v, j); r = F.mul((i >> (k - 1 - j)) & 1 == 1 ? x : F.red(F.sub(1, x)), r); } }
    }
}
