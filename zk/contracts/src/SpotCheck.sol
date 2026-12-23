// SPDX-License-Identifier: MIT
pragma solidity 0.8.28;

import {IVerifierRegistry, VerifierEntry} from "./erc8535/IVerifierRegistry.sol";
import {ProofCheck, ProofStatus} from "./erc8535/ProofCheck.sol";

/// @title SpotCheck
/// @notice Example consumer: holds the provider's commitment to one answered request, draws the positions to prove from the client's seed,
/// and records which of them were proven through ERC-8535. No money, no deadlines: those belong to an escrow around it.
contract SpotCheck {
    struct Answer { bytes32 request; bytes32 seedHash; bytes32 root; bytes32 tokens; uint32 n; uint32 prompt; uint32 k; bytes32 seed; }
    struct Copy { address adapter; address target; uint256 verifyGas; }

    IVerifierRegistry public immutable registry;
    bytes32 public immutable verifierId;
    mapping(bytes32 => Answer) public answers;
    mapping(bytes32 => mapping(uint256 => ProofStatus)) public status;
    mapping(bytes32 => uint256) public usedRows;                           // bit u: the request commitment's random row u was consumed by a proof

    event Committed(bytes32 indexed id);
    event Opened(bytes32 indexed id, uint256[] positions);
    event Checked(bytes32 indexed id, uint256 position, ProofStatus status);

    error Bad();

    constructor(IVerifierRegistry r, bytes32 id) { registry = r; verifierId = id; }

    /// @param request hash of the request, which contains seedHash = keccak256(seed); root: commitment to the keys and values of n positions;
    /// tokens: keccak256 of all n + 1 tokens, 4 bytes each, the first `prompt` of which were asked; k: positions to prove
    function commit(bytes32 request, bytes32 seedHash, bytes32 root, bytes32 tokens, uint32 n, uint32 prompt, uint32 k) external returns (bytes32 id) {
        if (n < 3 || n > 509 || prompt == 0 || prompt > n || k == 0 || k >= n || k > 64) revert Bad();   // positions 1..508 at most: PROTOCOL.md 7.3
        id = keccak256(abi.encode(request, root, tokens, n, prompt, msg.sender));
        if (answers[id].n != 0) revert Bad();
        answers[id] = Answer(request, seedHash, root, tokens, n, prompt, k, 0);
        emit Committed(id);
    }

    /// @notice The seed was fixed before the provider answered, the commitment before the seed was known
    function open(bytes32 id, bytes32 seed) external {
        Answer storage a = answers[id];
        if (a.n == 0 || a.seed != 0 || seed == 0 || keccak256(abi.encodePacked(seed)) != a.seedHash) revert Bad();
        a.seed = seed;
        emit Opened(id, positions(id));
    }

    /// @notice k different positions of 1 .. n - 1, in the order drawn: Keccak in counter mode with rejection. Same as `protocol.challenge`
    function positions(bytes32 id) public view returns (uint256[] memory p) {
        Answer memory a = answers[id];
        if (a.seed == 0) revert Bad();
        uint256 m = a.n - 1;
        uint256 lim = (1 << 64) - ((1 << 64) % m);
        bytes32 base = keccak256(abi.encodePacked("spot challenge", a.seed, a.request, a.root, a.tokens));
        p = new uint256[](a.k);
        uint256 have;
        for (uint32 c = 0; have < p.length; c++) {
            uint256 h = uint256(keccak256(abi.encodePacked(base, c)));
            for (uint256 i = 0; i < 4 && have < p.length; i++) {
                uint256 v = uint64(h >> (192 - 64 * i));
                if (v >= lim) continue;
                v = 1 + v % m;
                bool seen;
                for (uint256 j = 0; j < have; j++) if (p[j] == v) seen = true;
                if (!seen) p[have++] = v;
            }
        }
    }

    /// @param i which of the drawn positions; use: which of the commitment's random rows the proof consumes
    function prove(bytes32 id, uint256 i, uint32 use, bytes calldata tokens, VerifierEntry calldata e, Copy calldata c, bytes calldata proof) external returns (ProofStatus s) {
        Answer memory a = answers[id];
        if (keccak256(tokens) != a.tokens || tokens.length != 4 * (uint256(a.n) + 1) || use > 255 || usedRows[id] >> use & 1 != 0) revert Bad();
        usedRows[id] |= 1 << use;                                         // every opening uses up its random row, accepted or not: zero knowledge
        uint256 t = positions(id)[i];
        bytes32 statement = keccak256(abi.encodePacked(a.root, a.n, use, uint32(t), tokens[4 * t:4 * t + 4], uint32(t + 1 >= a.prompt ? 1 : 0)));
        s = ProofCheck.checkOne(registry, verifierId, e, c.adapter, c.target, c.verifyGas, statement, tokens[4 * t + 4:4 * t + 8], proof);
        if (s == ProofStatus.Valid) status[id][t] = s;
        emit Checked(id, t, s);
    }
}
