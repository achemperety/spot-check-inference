// SPDX-License-Identifier: MIT
pragma solidity 0.8.28;

import {Receipts} from "../src/Receipts.sol";

/// @notice Test only: `Receipts.recover` as a call, so that the off-chain check of a signature (`signer` in py/ivl/game.py) can be compared with it.
contract RecoverCheck {
    function recover(bytes32 dom, bytes32 structHash, bytes calldata sig) external pure returns (address) {
        return Receipts.recover(dom, structHash, sig);
    }
}
