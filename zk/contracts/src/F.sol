// SPDX-License-Identifier: MIT
pragma solidity 0.8.28;

// Masks, one value per lane, kept in memory at these addresses: a PUSH32 at every use would triple the code. `F.init` writes them and comes first
// everywhere. All memory below BASE is reserved (the compiler's own, the masks, parameters of running sums); allocation starts there.
uint256 constant M33 = 0xd00;
uint256 constant M48 = 0xd20;
uint256 constant M16 = 0xd40;
uint256 constant M15 = 0xd60;
uint256 constant M49 = 0xd80;
uint256 constant K8 = 0xda0; // 8 p
uint256 constant MQ = 0xdc0; // the modulus Q
uint256 constant BASE = 0x1000;
uint256 constant SHAPE = 0x3000; // memory image of the shape

/// @title F
/// @notice Arithmetic in F_p[X] / (X^4 - 3), p = 2^31 - 2^24 + 1, on packed elements.
/// @dev One element is one word: coefficient k sits in bits 64k .. 64k + 63 (a lane). 2^256 = 3 modulo Q = 2^256 - 3, so
/// MULMOD by Q multiplies two packed elements and reduces by X^4 - 3 in one step, as long as no lane of the result reaches
/// 2^64. To stay below, one factor is split into its low 16 bits and the rest. Bounds used below, per lane:
///   R  "reduced"  < 2.2 p < 2^32.2      results of `red`, `mul`, `smul`, `dot`
///   loose         < 2^35                sums and differences of a few reduced values; allowed as second factor of `mul`
library F {
    uint256 internal constant P = 0x7f000001;

    function init() internal pure {
        assembly ("memory-safe") {
            mstore(0x40, BASE)
            let ones := 0x0000000000000001000000000000000100000000000000010000000000000001
            mstore(M33, mul(ones, 0x1ffffffff)) mstore(M48, mul(ones, 0xffffffffffff)) mstore(M16, mul(ones, 0xffff))
            mstore(M15, mul(ones, 0x7fff)) mstore(M49, mul(ones, 0x1ffffffffffff)) mstore(K8, mul(ones, 0x3f8000008)) mstore(MQ, not(2))
        }
    }

    /// @return r = x modulo p in every lane, reduced. Lanes of x below 2^63.98.
    function red(uint256 x) internal pure returns (uint256 r) {
        assembly ("memory-safe") {
            let q := and(shr(31, mul(and(shr(31, x), mload(M33)), 2164392967)), mload(M33))
            r := sub(x, mul(q, 0x7f000001))
        }
    }

    /// @dev a reduced, b loose
    function mul(uint256 a, uint256 b) internal pure returns (uint256 r) {
        assembly ("memory-safe") {
            let h := mulmod(and(shr(16, a), mload(M48)), b, not(2))
            r := add(add(mulmod(and(a, mload(M16)), b, not(2)),
                         shl(16, and(h, mload(M15)))),
                     mul(and(shr(15, h), mload(M49)), 0xffffff))
            let q := and(shr(31, mul(and(shr(31, r), mload(M33)), 2164392967)), mload(M33))
            r := sub(r, mul(q, 0x7f000001))
        }
    }

    /// @dev times a base field element s < p; a reduced
    function smul(uint256 a, uint256 s) internal pure returns (uint256) {
        unchecked { return red(a * s); }
    }

    /// @dev a - b for b < 8 p; result below a + 8 p
    function sub(uint256 a, uint256 b) internal pure returns (uint256) {
        unchecked { return a + ld(K8) - b; }
    }

    function neg(uint256 b) internal pure returns (uint256) {
        unchecked { return ld(K8) - b; }
    }

    /// @dev a b + (1 - a)(1 - b), both reduced
    function eq1(uint256 a, uint256 b) internal pure returns (uint256) {
        unchecked { return red(sub(1 + 2 * mul(a, b), a + b)); }
    }

    function times_x(uint256 a) internal pure returns (uint256) {
        unchecked { return (a << 64) + 3 * (a >> 192); }
    }

    /// @dev 2^s modulo p for -24 <= s; uses 127 2^24 = -1
    function pow2(int256 s) internal pure returns (uint256) {
        unchecked { return s >= 0 ? (1 << uint256(s)) % P : P - (127 << uint256(24 + s)); }
    }

    /// @dev the unique representative with every lane below p
    function canon(uint256 a) internal pure returns (uint256 r) {
        assembly ("memory-safe") {
            r := or(or(mod(and(a, 0xffffffffffffffff), 0x7f000001), shl(64, mod(and(shr(64, a), 0xffffffffffffffff), 0x7f000001))),
                    or(shl(128, mod(and(shr(128, a), 0xffffffffffffffff), 0x7f000001)), shl(192, mod(shr(192, a), 0x7f000001))))
        }
    }

    // ---------------------------------------------------------------- memory
    function ld(uint256 p) internal pure returns (uint256 v) { assembly ("memory-safe") { v := mload(p) } }
    function st(uint256 p, uint256 v) internal pure { assembly ("memory-safe") { mstore(p, v) } }
    function at(uint256 p, uint256 i) internal pure returns (uint256 v) { assembly ("memory-safe") { v := mload(add(p, shl(5, i))) } }
    function set(uint256 p, uint256 i, uint256 v) internal pure { assembly ("memory-safe") { mstore(add(p, shl(5, i)), v) } }
    /// @dev n words, not cleared; memory above the free pointer has never been written in these contracts, so it reads as zero
    function alloc(uint256 n) internal pure returns (uint256 p) { assembly ("memory-safe") { p := mload(0x40) mstore(0x40, add(p, shl(5, n))) } }

    /// @dev sum of a[i] b[i]; a is a split table (two words per element). At most 512 terms.
    function dot(uint256 a, uint256 b, uint256 n) internal pure returns (uint256 r) {
        assembly ("memory-safe") {
            let l := 0
            let h := 0
            let e := add(b, shl(5, n))
            for { let f := add(b, shl(7, shr(2, n))) } lt(b, f) { b := add(b, 0x80) a := add(a, 0x100) } {
                let v := mload(b)
                l := add(l, mulmod(mload(a), v, not(2)))
                h := add(h, mulmod(mload(add(a, 0x20)), v, not(2)))
                v := mload(add(b, 0x20))
                l := add(l, mulmod(mload(add(a, 0x40)), v, not(2)))
                h := add(h, mulmod(mload(add(a, 0x60)), v, not(2)))
                v := mload(add(b, 0x40))
                l := add(l, mulmod(mload(add(a, 0x80)), v, not(2)))
                h := add(h, mulmod(mload(add(a, 0xa0)), v, not(2)))
                v := mload(add(b, 0x60))
                l := add(l, mulmod(mload(add(a, 0xc0)), v, not(2)))
                h := add(h, mulmod(mload(add(a, 0xe0)), v, not(2)))
            }
            for {} lt(b, e) { b := add(b, 0x20) a := add(a, 0x40) } {
                let v := mload(b)
                l := add(l, mulmod(mload(a), v, not(2)))
                h := add(h, mulmod(mload(add(a, 0x20)), v, not(2)))
            }
            let m := mload(M33)
            h := sub(h, mul(and(shr(31, mul(and(shr(31, h), m), 2164392967)), m), 0x7f000001))
            r := add(l, shl(16, h))
            r := sub(r, mul(and(shr(31, mul(and(shr(31, r), m), 2164392967)), m), 0x7f000001))
        }
    }

    /// @dev two sums with the same split table
    function dot2(uint256 a, uint256 b, uint256 c, uint256 n) internal pure returns (uint256 r, uint256 s) {
        uint256 h;
        uint256 g;
        assembly ("memory-safe") {
            let z := mload(MQ)
            for { let e := add(b, shl(5, n)) } lt(b, e) { b := add(b, 0x20) c := add(c, 0x20) a := add(a, 0x40) } {
                let x := mload(a)
                let y := mload(add(a, 0x20))
                let v := mload(b)
                r := add(r, mulmod(x, v, z))
                h := add(h, mulmod(y, v, z))
                v := mload(c)
                s := add(s, mulmod(x, v, z))
                g := add(g, mulmod(y, v, z))
            }
        }
        unchecked { r = red(r + (red(h) << 16)); s = red(s + (red(g) << 16)); }
    }

    /// @dev the same for two plain tables; a reduced
    function dotp(uint256 a, uint256 b, uint256 n) internal pure returns (uint256 r) {
        assembly ("memory-safe") {
            let l := 0
            let h := 0
            let z := mload(MQ)
            let m := mload(M16)
            let w := mload(M48)
            let e := add(b, shl(5, n))
            for { let f := add(b, shl(6, shr(1, n))) } lt(b, f) { b := add(b, 0x40) a := add(a, 0x40) } {
                let v := mload(b)
                let u := mload(a)
                l := add(l, mulmod(and(u, m), v, z))
                h := add(h, mulmod(and(shr(16, u), w), v, z))
                v := mload(add(b, 0x20))
                u := mload(add(a, 0x20))
                l := add(l, mulmod(and(u, m), v, z))
                h := add(h, mulmod(and(shr(16, u), w), v, z))
            }
            if lt(b, e) {
                let v := mload(b)
                let u := mload(a)
                l := add(l, mulmod(and(u, m), v, z))
                h := add(h, mulmod(and(shr(16, u), w), v, z))
            }
            m := mload(M33)
            h := sub(h, mul(and(shr(31, mul(and(shr(31, h), m), 2164392967)), m), 0x7f000001))
            r := add(l, shl(16, h))
            r := sub(r, mul(and(shr(31, mul(and(shr(31, r), m), 2164392967)), m), 0x7f000001))
        }
    }

    /// @dev table of eq(v, i) times `scale` for i < 2^k; v: k words, the first belongs to the top bit of i
    function _eqTable(uint256 v, uint256 k, uint256 scale) private pure returns (uint256 t) {
        t = alloc(1 << k);
        st(t, scale);
        assembly ("memory-safe") {
            let m := mload(M33)
            let sz := 0x20
            for { let q := add(v, shl(5, k)) } gt(q, v) { sz := shl(1, sz) } {
                q := sub(q, 0x20)
                let c := mload(q)
                let c1 := and(shr(16, c), mload(M48))
                c := and(c, mload(M16))
                for { let x := t let e := add(t, sz) } lt(x, e) { x := add(x, 0x20) } {
                    let b := mload(x)
                    let h := mulmod(c1, b, not(2))
                    let r := add(add(mulmod(c, b, not(2)), shl(16, and(h, mload(M15)))),
                        mul(and(shr(15, h), mload(M49)), 0xffffff))
                    r := sub(r, mul(and(shr(31, mul(and(shr(31, r), m), 2164392967)), m), 0x7f000001))
                    mstore(add(x, sz), r)
                    b := sub(add(b, mload(K8)), r)
                    mstore(x, sub(b, mul(and(shr(31, mul(and(shr(31, b), m), 2164392967)), m), 0x7f000001)))
                }
            }
        }
    }

    /// @dev the same; large tables as the product of a table for the upper variables and one for the lower three
    function eqTable(uint256 v, uint256 k, uint256 scale) internal pure returns (uint256 t) {
        unchecked {
            if (k < 5) return _eqTable(v, k, scale);
            uint256 a = _eqTable(v, k - 3, scale);
            uint256 b = _eqTable(v + 32 * (k - 3), 3, 1);
            t = alloc(1 << k);
            assembly ("memory-safe") {
                function put(o, lo, hi, x) {
                    hi := mulmod(hi, x, not(2))
                    x := add(add(mulmod(lo, x, not(2)), shl(16, and(hi, mload(M15)))), mul(and(shr(15, hi), mload(M49)), 0xffffff))
                    mstore(o, sub(x, mul(and(shr(31, mul(and(shr(31, x), mload(M33)), 2164392967)), mload(M33)), 0x7f000001)))
                }
                let o := t
                for { let e := add(t, shl(5, shl(k, 1))) } lt(o, e) { o := add(o, 0x100) } {
                    let hi := mload(a)
                    a := add(a, 0x20)
                    let lo := and(hi, mload(M16))
                    hi := and(shr(16, hi), mload(M48))
                    put(o, lo, hi, mload(b))
                    put(add(o, 0x20), lo, hi, mload(add(b, 0x20)))
                    put(add(o, 0x40), lo, hi, mload(add(b, 0x40)))
                    put(add(o, 0x60), lo, hi, mload(add(b, 0x60)))
                    put(add(o, 0x80), lo, hi, mload(add(b, 0x80)))
                    put(add(o, 0xa0), lo, hi, mload(add(b, 0xa0)))
                    put(add(o, 0xc0), lo, hi, mload(add(b, 0xc0)))
                    put(add(o, 0xe0), lo, hi, mload(add(b, 0xe0)))
                }
            }
        }
    }

    /// @dev table of eq(v, i) for i < 2^k as a split table, k >= 3
    function eqSplit(uint256 v, uint256 k) internal pure returns (uint256 s) {
        unchecked {
            uint256 a = _eqTable(v, k - 3, 1);
            uint256 b = _eqTable(v + 32 * (k - 3), 3, 1);
            s = alloc(2 << k);
            assembly ("memory-safe") {
                let o := s
                for { let e := add(a, shl(2, shl(k, 1))) } lt(a, e) { a := add(a, 0x20) } {
                    let hi := mload(a)
                    let lo := and(hi, mload(M16))
                    hi := and(shr(16, hi), mload(M48))
                    for { let f := add(b, 0x100) } lt(b, f) { b := add(b, 0x20) } {
                        let x := mload(b)
                        let h := mulmod(hi, x, not(2))
                        x := add(add(mulmod(lo, x, not(2)), shl(16, and(h, mload(M15)))), mul(and(shr(15, h), mload(M49)), 0xffffff))
                        x := sub(x, mul(and(shr(31, mul(and(shr(31, x), mload(M33)), 2164392967)), mload(M33)), 0x7f000001))
                        mstore(o, and(x, mload(M16)))
                        mstore(add(o, 0x20), and(shr(16, x), mload(M48)))
                        o := add(o, 0x40)
                    }
                    b := sub(b, 0x100)
                }
            }
        }
    }

    function split(uint256 t, uint256 n) internal pure returns (uint256 s) {
        s = alloc(2 * n);
        assembly ("memory-safe") {
            let o := s
            for { let e := add(t, shl(5, n)) } lt(t, e) { t := add(t, 0x20) } {
                let v := mload(t)
                mstore(o, and(v, mload(M16)))
                mstore(add(o, 0x20), and(shr(16, v), mload(M48)))
                o := add(o, 0x40)
            }
        }
    }

    /// @dev product of eq1(a[i], b[i])
    function eqn(uint256 a, uint256 b, uint256 n) internal pure returns (uint256 r) {
        unchecked { r = 1; for (uint256 e = a + 32 * n; a < e; a += 32) { (uint256 x, uint256 y) = (ld(a), ld(b)); r = mul(r, sub(1 + 2 * mul(x, y), x + y)); b += 32; } }
    }

    /// @dev product of 1 - a[i]
    function zeros(uint256 a, uint256 n) internal pure returns (uint256 r) {
        unchecked { r = 1; for (uint256 i = 0; i < n; i++) r = mul(r, sub(1, at(a, i))); }
    }

    /// @dev sum over i < n of eq(a, i), k variables
    function prefix(uint256 a, uint256 k, uint256 n) internal pure returns (uint256 r) {
        unchecked {
            if (n >> k != 0) return 1;
            uint256 pre = 1;
            for (uint256 j = 0; j < k; j++) {
                uint256 x = mul(at(a, j), pre);
                if ((n >> (k - 1 - j)) & 1 != 0) { r += sub(pre, x); pre = x; } else pre = red(sub(pre, x));
            }
            r = red(r);
        }
    }

    /// @dev sum over i < n of eq(a, i) eq(b, i), k variables
    function prefix2(uint256 a, uint256 b, uint256 k, uint256 n) internal pure returns (uint256 r) {
        unchecked {
            uint256 full = 1;
            for (uint256 j = k; j != 0;) {
                j--;
                (uint256 x, uint256 y) = (at(a, j), at(b, j));
                uint256 one = mul(x, y);
                uint256 zero = red(sub(1 + one, x + y));
                r = (n >> (k - 1 - j)) & 1 != 0 ? red(mul(zero, full) + mul(one, r)) : mul(zero, r);
                full = mul(red(zero + one), full);
            }
            if (n >> k != 0) r = full;
        }
    }

    /// @dev sum over i < n of eq(a, i) eq(b, i) eq(c, i), k variables
    function prefix3(uint256 a, uint256 b, uint256 c, uint256 k, uint256 n) internal pure returns (uint256 r) {
        unchecked {
            uint256 full = 1;                                             // all lower bits free; built from the last variable up, so the sum runs backwards
            for (uint256 j = k; j != 0;) {
                j--;
                (uint256 x, uint256 y, uint256 z) = (at(a, j), at(b, j), at(c, j));
                uint256 xy = mul(x, y);
                uint256 one = mul(z, xy);
                uint256 zero = mul(red(sub(1 + xy, x + y)), sub(1, z));
                // r: sum over the lower bits below the lower part of n
                r = (n >> (k - 1 - j)) & 1 != 0 ? red(mul(zero, full) + mul(one, r)) : mul(zero, r);
                full = mul(red(zero + one), full);
            }
            if (n >> k != 0) r = full;
        }
    }

    function clog2(uint256 x) internal pure returns (uint256 k) {
        unchecked { while ((uint256(1) << k) < x) k++; }
    }

    function min(uint256 a, uint256 b) internal pure returns (uint256 r) { assembly ("memory-safe") { r := xor(a, mul(xor(a, b), lt(b, a))) } }
    function max(uint256 a, uint256 b) internal pure returns (uint256 r) { assembly ("memory-safe") { r := xor(a, mul(xor(a, b), gt(b, a))) } }
}
