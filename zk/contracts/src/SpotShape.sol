// SPDX-License-Identifier: MIT
pragma solidity 0.8.28;

import {F, SHAPE} from "./F.sol";
import {Sh, Shape} from "./Shape.sol";

/// @title SpotShape
/// @notice All sizes that follow from a model's public integers, worked out once for the other contracts. No state.
/// Calldata: the integers, 4 bytes each. Returns the memory image of a `Sh`, valid when it is placed at SHAPE.
contract SpotShape {
    fallback(bytes calldata) external returns (bytes memory) {
        assembly ("memory-safe") { mstore(0x40, SHAPE) }
        uint256 n = msg.data.length;
        Sh memory s = Shape.read(0);
        if (n != 4 * Shape.count(s.L)) assembly ("memory-safe") { revert(0, 0) }
        assembly ("memory-safe") { if iszero(eq(s, SHAPE)) { revert(0, 0) } return(SHAPE, sub(mload(0x40), SHAPE)) }
    }
}
