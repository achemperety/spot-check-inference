// SPDX-License-Identifier: MIT
pragma solidity 0.8.28;

/// @notice Test only. A client that is a contract. It demands an output through the escrow, and when the escrow pays it, it spends the gas it is
/// given: all of it, so that the payment fails, or all but a rest, so that it still takes the money.
contract WastefulClient {
    bool public immutable takes;

    constructor(bool takes_) { takes = takes_; }

    function demand(address escrow, bytes calldata data) external payable {
        (bool ok, bytes memory r) = escrow.call{value: msg.value}(data);
        if (!ok) assembly ("memory-safe") { revert(add(r, 32), mload(r)) }
    }

    receive() external payable {
        uint256 x;
        while (!takes || gasleft() > 500) { unchecked { ++x; } }
    }
}
