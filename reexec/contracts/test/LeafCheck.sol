// SPDX-License-Identifier: MIT
pragma solidity 0.8.28;

/// @notice Metric Ed3: execution gas of hashing one 128-byte leaf and folding it up a 4-ary path, as StepVM does it.
contract LeafCheck {
    function check(bytes32 root, uint256 slot, bytes calldata leaf, bytes calldata path) external view returns (bool ok, uint256 used) {
        uint256 g = gasleft();
        assembly ("memory-safe") {
            let m := mload(0x40)
            calldatacopy(m, leaf.offset, leaf.length)
            let h := keccak256(m, leaf.length)
            let c := path.offset
            for { let e := add(c, path.length) } lt(c, e) { c := add(c, 96) } {
                let j := shl(5, and(slot, 3))
                calldatacopy(m, c, j)
                mstore(add(m, j), h)
                calldatacopy(add(m, add(j, 32)), add(c, j), sub(96, j))
                h := keccak256(m, 128)
                slot := shr(2, slot)
            }
            ok := eq(h, root)
        }
        used = g - gasleft();
    }
}
