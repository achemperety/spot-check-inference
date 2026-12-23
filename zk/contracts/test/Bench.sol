// SPDX-License-Identifier: MIT
pragma solidity 0.8.28;
import {F} from "../src/F.sol";
import {AlgebraBase} from "../src/AlgebraBase.sol";
contract Bench is AlgebraBase {
    function go(uint256 seed) external view returns (uint256[10] memory p, uint256 sink) {
        F.init();
        uint256 v = F.alloc(8);
        for (uint256 i = 0; i < 8; i++) F.set(v, i, F.canon(uint256(keccak256(abi.encode(seed, i))) & 0x7fffffff7fffffff7fffffff7fffffff7fffffff7fffffff7fffffff7fffffff));
        assembly ("memory-safe") { mstore(0x40, add(mload(0x40), 0x1000)) }
        uint256 a = F.ld(v); uint256 b = F.at(v, 1);
        uint256 g0 = gasleft(); a = F.mul(a, b); uint256 g1 = gasleft(); p[0] = g0 - g1;
        g0 = gasleft(); uint256 t = F.eqTable(v, 8, 1); g1 = gasleft(); p[1] = g0 - g1;
        g0 = gasleft(); uint256 s = F.split(t, 256); g1 = gasleft(); p[2] = g0 - g1;
        g0 = gasleft(); a += F.dot(s, t, 256); g1 = gasleft(); p[3] = g0 - g1;
        g0 = gasleft(); a += F.dotp(t, t, 256); g1 = gasleft(); p[4] = g0 - g1;
        Ten memory X = Ten(t, t, 5); Mat memory Y = Mat(t, s, 255);
        g0 = gasleft(); a += _s(X, 0, Y, 0, 180); g1 = gasleft(); p[5] = g0 - g1;
        g0 = gasleft(); a += _sum(X, 3, 4, Y, 5, 4, 4, 45, t, 32); g1 = gasleft(); p[6] = g0 - g1;
        g0 = gasleft(); a += _tens(X, 77); g1 = gasleft(); p[7] = g0 - g1;
        g0 = gasleft(); a += _fast(Cut(_cuts(t, t, 4), t, 248), t, 0, 0, 0, 0, 180, 1, 0, 0); g1 = gasleft(); p[8] = g0 - g1;
        g0 = gasleft(); a += F.red(a); g1 = gasleft(); p[9] = g0 - g1;
        sink = a;
    }
}
