// SPDX-License-Identifier: MIT
pragma solidity 0.8.28;

/// @notice What the provider signs for one request. `rows` counts the token positions the model processed (all tokens
/// but the last), `prompt` the prompt tokens among them.
struct Receipt {
    bytes32 request; // hash of the client's signed request, which holds H(seed)
    bytes32 tokenRoot; // 4-ary tree over the token ids, 32 per leaf
    bytes32 traceRoot; // commitment to K, V, attention outputs and final rows
    uint32 rows;
    uint32 prompt;
    uint64 time;
}

library Receipts {
    bytes32 internal constant TYPEHASH = keccak256(
        "Receipt(bytes32 request,bytes32 model,bytes32 tokenRoot,bytes32 traceRoot,uint32 rows,uint32 prompt,uint64 time)"
    );

    function domain(address escrow) internal view returns (bytes32) {
        return keccak256(
            abi.encode(
                keccak256("EIP712Domain(string name,string version,uint256 chainId,address verifyingContract)"),
                keccak256("ivl"), keccak256("1"), block.chainid, escrow
            )
        );
    }

    function hash(Receipt calldata r, bytes32 model) internal pure returns (bytes32) {
        return keccak256(abi.encode(TYPEHASH, r.request, model, r.tokenRoot, r.traceRoot, r.rows, r.prompt, r.time));
    }

    /// @return signer zero address if the signature is not valid
    function recover(bytes32 dom, bytes32 structHash, bytes calldata sig) internal pure returns (address signer) {
        if (sig.length != 65) return address(0);
        bytes32 r = bytes32(sig[0:32]);
        bytes32 s = bytes32(sig[32:64]);
        if (uint256(s) > 0x7FFFFFFFFFFFFFFFFFFFFFFFFFFFFFFF5D576E7357A4501DDFE92F46681B20A0) return address(0);
        signer = ecrecover(keccak256(abi.encodePacked(hex"1901", dom, structHash)), uint8(sig[64]), r, s);
    }
}
