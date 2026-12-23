// SPDX-License-Identifier: MIT
pragma solidity 0.8.28;

import {IProofAdapter} from "./erc8535/IProofAdapter.sol";
import {StepVM} from "./StepVM.sol";

/// @title IntStepAdapter
/// @notice ERC-8535 adapter for single integer steps. One lane, 32-byte output. `target` is a StepVM, `vkHash` the model
/// root, `commitments[0]` the hash of (trace root, tape root, token root, context, disputed leaf hash), `outputs` the
/// element's value. The "proof" is the operand data itself: verification is recomputation.
contract IntStepAdapter is IProofAdapter {
    function proofSystem() external pure returns (bytes32) {
        return keccak256("ivl/int-step/v1");
    }

    /// @dev False for a wrong value, a malformed argument or a proof that StepVM rejects with `BadProof`. Any other
    /// failure of the target (out of gas above all) is passed on as a revert, which ProofCheck reads as Unverifiable.
    function verify(address target, bytes32 vkHash, uint32 outputSize, bytes32[] calldata commitments, bytes calldata outputs, bytes calldata proof)
        external view returns (bool)
    {
        if (outputSize != 32 || commitments.length != 1 || outputs.length != 32) return false;
        (bool ok, bytes memory r) = target.staticcall(abi.encodeCall(StepVM.exec, (vkHash, commitments[0], proof)));
        if (ok) return r.length == 32 && bytes32(r) == bytes32(outputs);
        if (r.length == 4 && bytes4(r) == StepVM.BadProof.selector) return false;
        assembly ("memory-safe") { revert(add(r, 32), mload(r)) }
    }
}
