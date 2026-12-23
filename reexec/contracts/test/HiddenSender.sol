// SPDX-License-Identifier: MIT
pragma solidity 0.8.28;

/// @notice Test only. Code a provider's account could delegate to (EIP-7702) to keep his calldata from the challenger: it
/// arrives masked and is unmasked for an internal call, whose sender is still the provider.
contract HiddenSender {
    function go(address to, uint256 mask, bytes calldata masked) external {
        bytes memory d = masked;
        for (uint256 i = 32; i < d.length + 32; i += 32) {
            assembly ("memory-safe") { mstore(add(d, i), xor(mload(add(d, i)), mask)) }
        }
        (bool ok, bytes memory r) = to.call(d);
        if (!ok) assembly ("memory-safe") { revert(add(r, 32), mload(r)) }
    }
}
