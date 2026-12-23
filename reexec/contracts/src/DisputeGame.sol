// SPDX-License-Identifier: MIT
pragma solidity 0.8.28;

import {Receipt, Receipts} from "./Receipts.sol";
import {Escrow} from "./Escrow.sol";
import {IVerifierRegistry, VerifierEntry} from "./erc8535/IVerifierRegistry.sol";
import {IProofAdapter} from "./erc8535/IProofAdapter.sol";
import {ProofCheck, ProofStatus} from "./erc8535/ProofCheck.sol";

/// @title DisputeGame
/// @notice Narrows a disagreement about a signed receipt down to one integer step and executes that step through an
/// ERC-8535 check. One deployment per model release.
/// @dev Moves: open, then (reveal, descend)* through the trace tree to one leaf, postTape, (descend, reveal)* through the
/// tape of the unit that produces the leaf, revealLeaves, step. Every move has a deadline; whoever misses it loses.
/// Nothing forces the challenger to pick the first difference. If he picks another one he cannot show a wrong step,
/// because all operands of a step are read from the provider's own tape and an honest tape has no wrong step.
/// State is keyed by (receipt hash, provider, challenger), so no address needs storing.
contract DisputeGame {
    error WrongPhase();
    error WrongParty();
    error BadOpening();
    error BadReceipt();
    error NotDecisive();
    error StepRejected(ProofStatus status);
    error HiddenCalldata();

    event Opened(bytes32 indexed receiptHash, address indexed provider, address indexed challenger, uint256 claim);
    event Revealed(bytes32 indexed receiptHash, address indexed provider, address indexed challenger);
    event Descended(bytes32 indexed receiptHash, uint256 height, uint256 index);
    event Closed(bytes32 indexed receiptHash, address indexed winner, address indexed loser, string how);

    uint256 internal constant P_REVEAL = 1;
    uint256 internal constant C_DESCEND = 2;
    uint256 internal constant P_TAPE = 3;
    uint256 internal constant P_PATH = 4;
    uint256 internal constant P_LEAVES = 5;
    uint256 internal constant C_STEP = 6;
    uint256 internal constant KV = 1;
    uint256 internal constant AO = 2;
    uint256 internal constant HF = 4;
    uint256 internal constant OUT = 8;
    uint256 internal constant LENGTH = 0xffffffff;
    uint256 internal constant LEAF_BITS = 2; // the last tape round publishes four leaves, not hashes
    uint256 internal constant MAX_LEAF = 2048; // no honest leaf is longer, and the challenger may have to repeat one

    struct State {
        bytes32 node; // hash of the tree node in dispute
        uint40 deadline;
        uint32 index; // position of `node` on its level
        uint8 height; // bits left below `node`
        uint8 phase;
        bool tape; // false: 4-ary trace tree; true: binary tape tree
        uint8 unit;
        uint8 layer;
        uint8 g;
        uint32 t;
        uint32 rows;
        bytes32 tapeRoot;
    }

    mapping(bytes32 => State) public states;

    Escrow public immutable escrow;
    IVerifierRegistry public immutable registry;
    bytes32 public immutable verifierId;
    address public immutable adapter;
    address public immutable vm;
    bytes32 public immutable model;
    bytes32 internal immutable dirRoot;
    uint256 internal immutable params;
    bytes32 internal immutable dom;
    bytes32 internal immutable adapterHash;
    bytes32 internal immutable vmHash;
    uint256 public immutable moveTime;
    uint256 public immutable window;
    uint256 public immutable challengerBond;
    uint256 internal immutable traceFan; // bits per round, even
    uint256 internal immutable tapeFan;
    uint256 internal immutable slotK;
    uint256 internal immutable slotV;
    uint256 internal immutable slotO;
    uint256 internal immutable slotHF;
    uint256 internal immutable slotTok;
    uint32 internal constant STEP_GAS = 400_000;

    struct Config {
        Escrow escrow; IVerifierRegistry registry; address adapter; address vm; bytes32 dirRoot; bytes32 params;
        uint256 challengerBond; uint256 traceFan; uint256 tapeFan; uint256[5] slots;
    }

    constructor(Config memory c) {
        escrow = c.escrow;
        registry = c.registry;
        adapter = c.adapter;
        vm = c.vm;
        dirRoot = c.dirRoot;
        params = uint256(c.params);
        model = keccak256(abi.encodePacked(c.dirRoot, c.params));
        dom = c.escrow.dom();
        adapterHash = c.adapter.codehash;
        vmHash = c.vm.codehash;
        moveTime = c.escrow.moveTime();
        window = c.escrow.window();
        challengerBond = c.challengerBond;
        traceFan = c.traceFan;
        tapeFan = c.tapeFan;
        (slotK, slotV, slotO, slotHF, slotTok) = (c.slots[0], c.slots[1], c.slots[2], c.slots[3], c.slots[4]);
        VerifierEntry memory e = VerifierEntry(1, 32, STEP_GAS, c.adapter.codehash, c.vm.codehash, keccak256(abi.encodePacked(c.dirRoot, c.params)), 0);
        // anyone may have registered the same entry before: an identifier pins its content, so that is harmless
        bytes32 id = c.registry.computeId(IProofAdapter(c.adapter).proofSystem(), e);
        if (!c.registry.exists(id)) c.registry.register(e, c.adapter, c.vm);
        verifierId = id;
    }

    // ------------------------------------------------------------------ opening a dispute

    /// @notice Claim: the trace root is not the one the committed tokens lead to.
    function openTrace(Receipt calldata r, bytes calldata sig) external payable {
        State storage s = _open(r, sig, 0);
        s.node = r.traceRoot;
        s.height = uint8(2 * _traceDepth(r.rows));
        s.rows = r.rows;
        _arm(s, P_REVEAL);
    }

    /// @notice Claim: one named trace leaf does not follow from the other leaves the provider committed. Used after a
    /// failed sample; the provider must open its path. Safe for K, V and final rows, whose inputs are all in the opening of
    /// a column. Not for attention outputs, unless the challenger knows the committed keys and values of every group of
    /// that layer: a wrong row he has not seen can be an input he is unable to open. Then claim the root.
    function openCell(Receipt calldata r, bytes calldata sig, uint32 slot) external payable {
        State storage s = _open(r, sig, 1);
        s.node = r.traceRoot;
        s.rows = r.rows;
        s.index = slot;
        if (!_unit(s, slot)) revert BadOpening();
        _arm(s, P_PATH);
    }

    /// @notice Claim: token t + 1 is not the argmax of the committed final row of token t.
    function openToken(Receipt calldata r, bytes calldata sig, uint32 t, bytes calldata tokenLeaf, bytes calldata path) external payable {
        State storage s = _open(r, sig, 2);
        if (uint256(t) + 1 < r.prompt || t >= r.rows || tokenLeaf.length != 128) revert BadOpening();
        if (path.length != 96 * _tokenDepth(uint256(r.rows) + 1)) revert BadOpening();
        uint256 at = uint256(t) + 1;
        if (_up(keccak256(tokenLeaf), at >> 5, path, 2) != r.tokenRoot) revert BadOpening();
        s.node = keccak256(tokenLeaf[4 * (at & 31):4 * (at & 31) + 4]);
        s.rows = r.rows;
        s.unit = uint8(OUT);
        s.t = t;
        _arm(s, P_TAPE);
    }

    function _open(Receipt calldata r, bytes calldata sig, uint256 claim) internal returns (State storage s) {
        if (msg.value != challengerBond) revert WrongParty();
        bytes32 h = Receipts.hash(r, model);
        address p = Receipts.recover(dom, h, sig);
        if (p == address(0) || !escrow.disputable(p) || block.timestamp > uint256(r.time) + window || r.rows == 0) revert BadReceipt();
        s = states[_key(h, p, msg.sender)];
        if (s.phase != 0) revert WrongPhase();
        emit Opened(h, p, msg.sender, claim);
    }

    // ------------------------------------------------------------------ moves

    /// @notice Provider: publish the hashes some levels below the current node.
    function reveal(bytes32 rh, address challenger, bytes calldata kids) external inTheOpen {
        State storage s = _at(rh, msg.sender, challenger, P_REVEAL);
        _checkKids(s.node, s.tape, s.height, kids);
        emit Revealed(rh, msg.sender, challenger);
        _arm(s, C_DESCEND);
    }

    /// @notice Challenger: name the first child that differs from his own tree.
    /// @param path sibling hashes from the child up to the current node
    function descend(bytes32 rh, address provider, uint256 pick, bytes32 child, bytes calldata path) external {
        State storage s = _at(rh, provider, msg.sender, C_DESCEND);
        bool tape = s.tape;
        uint256 h = s.height;
        uint256 bits = _roundBits(tape, h);
        if (pick >> bits != 0 || path.length != (tape ? 32 * bits : 48 * bits)) revert BadOpening();
        if (_up(child, pick, path, tape ? 1 : 2) != s.node) revert BadOpening();
        uint256 index = (uint256(s.index) << bits) | pick;
        h -= bits;
        s.node = child;
        s.index = uint32(index);
        s.height = uint8(h);
        emit Descended(rh, h, index);
        if (tape) return _arm(s, h == LEAF_BITS ? P_LEAVES : P_REVEAL);
        if (h != 0) return _arm(s, P_REVEAL);
        if (_unit(s, index)) return _arm(s, P_TAPE);
        if (child == bytes32(0)) revert NotDecisive(); // an unused slot is empty, as it must be
        _close(rh, provider, msg.sender, true, "unused trace slot");
    }

    /// @notice Provider: commit to the tape of the disputed unit and show that it ends in the disputed leaf. After
    /// `openCell` he also opens the leaf's path in the trace. The first round of the tape comes along.
    function postTape(bytes32 rh, address challenger, bytes32 leaf, bytes calldata tracePath, bytes32 tapeRoot, bytes calldata outPath, bytes calldata kids) external inTheOpen {
        State storage s = _at(rh, msg.sender, challenger, 0);
        uint256 ph = s.phase;
        uint256 slot = s.index;
        if (ph == P_PATH) {
            if (tracePath.length != 96 * _traceDepth(s.rows) || _up(leaf, slot, tracePath, 2) != s.node) revert BadOpening();
        } else if (ph != P_TAPE) {
            revert WrongPhase();
        } else if (leaf != s.node) {
            revert BadOpening();
        }
        uint256 D = (params >> 120) & 0xff;
        if (outPath.length != 32 * D || _up(leaf, _outSlot(s, slot), outPath, 1) != tapeRoot) revert BadOpening();
        _checkKids(tapeRoot, true, D, kids);
        s.tapeRoot = tapeRoot;
        s.node = tapeRoot;
        s.index = 0;
        s.height = uint8(D);
        s.tape = true;
        emit Revealed(rh, msg.sender, challenger);
        _arm(s, C_DESCEND);
    }

    /// @notice Provider: publish the contents of the last four tape leaves. Length 0 stands for an empty slot.
    function revealLeaves(bytes32 rh, address challenger, uint256 lengths, bytes calldata data) external inTheOpen {
        State storage s = _at(rh, msg.sender, challenger, P_LEAVES);
        bytes32[4] memory h;
        uint256 o;
        for (uint256 i; i < 4; ++i) {
            uint256 n = (lengths >> (16 * i)) & 0xffff;
            if (n > MAX_LEAF) revert BadOpening();
            if (n != 0) h[i] = keccak256(data[o:o + n]);
            o += n;
        }
        if (o != data.length || _pair(_pair(h[0], h[1]), _pair(h[2], h[3])) != s.node) revert BadOpening();
        emit Revealed(rh, msg.sender, challenger);
        _arm(s, C_STEP);
    }

    /// @notice Challenger: show the true value of one element of one of the four leaves. If the provider's leaf says
    /// otherwise he is slashed; if it agrees the challenger loses. A rejected or unverifiable step decides nothing.
    /// With lane LENGTH the value is the length the leaf must have: a leaf of another length, a missing leaf or a leaf
    /// in an unused slot is a fault by itself, because no step could ever be proven on it.
    /// @param sib  the two sibling hashes from the leaf up to the current node
    /// @param lane 32 bits, enforced by the ABI decoder: a wider value would spill into the slot field of the context
    /// @param blob directory entry and path, disputed leaf, operand openings, see StepVM. For LENGTH it ends with the leaf.
    function step(Receipt calldata r, address provider, uint256 pick, uint32 lane, int256 value, bytes32[2] calldata sib, bytes calldata blob) external {
        bytes32 rh = Receipts.hash(r, model);
        State storage s = _at(rh, provider, msg.sender, C_STEP);
        uint256 par = params;
        uint256 off = 98 + 32 * ((par >> 112) & 0xff); // the disputed leaf follows the directory path
        uint256 bits = uint8(blob[5]);
        uint256 len;
        if (lane == LENGTH) {
            len = blob.length - off;
        } else {
            uint256 lg = uint8(blob[6]);
            len = lg == 0 && bits == 10 ? uint256(uint32(par >> 48)) * 10 / 8 + 5 : (bits << lg) >> 3;
        }
        bytes32 leafHash = len == 0 ? bytes32(0) : keccak256(blob[off:off + len]);
        if (pick > 3) revert BadOpening();
        bytes32 n1 = pick & 1 == 0 ? _pair(leafHash, sib[0]) : _pair(sib[0], leafHash);
        if ((pick < 2 ? _pair(n1, sib[1]) : _pair(sib[1], n1)) != s.node) revert BadOpening();

        uint256 ctx = (uint256(s.unit) << 248) | (uint256(s.layer) << 240) | (uint256(s.g) << 232) | (uint256(s.t) << 96)
            | (uint256(s.rows) << 64) | (((uint256(s.index) << LEAF_BITS) | pick) << 32) | lane;
        bytes memory head = abi.encode(r.traceRoot, s.tapeRoot, r.tokenRoot, ctx, leafHash);
        ProofStatus st = ProofCheck.checkOneInMemory(
            registry, verifierId, VerifierEntry(1, 32, STEP_GAS, adapterHash, vmHash, model, 0), adapter, vm, STEP_GAS,
            keccak256(head), abi.encode(value), abi.encodePacked(head, dirRoot, par, lane == LENGTH ? blob[:off] : blob)
        );
        if (st != ProofStatus.Valid) revert StepRejected(st);
        if (lane == LENGTH) {
            if (uint256(value) == len) revert NotDecisive();
            return _close(rh, provider, msg.sender, true, "leaf length");
        }
        int256 claimed;
        assembly ("memory-safe") {
            let b := mul(bits, and(lane, 0xffffffff))
            claimed := sar(sub(256, bits), shl(and(b, 7), calldataload(add(add(blob.offset, off), shr(3, b)))))
        }
        _close(rh, provider, msg.sender, claimed != value, "step");
    }

    /// @notice Anyone: the party to move let the deadline pass.
    function timeout(bytes32 rh, address provider, address challenger) external {
        State storage s = states[_key(rh, provider, challenger)];
        uint256 ph = s.phase;
        if (ph == 0 || block.timestamp <= s.deadline) revert WrongPhase();
        _close(rh, provider, challenger, ph != C_DESCEND && ph != C_STEP, "timeout");
    }

    // ------------------------------------------------------------------ internals

    function _close(bytes32 rh, address provider, address challenger, bool providerLoses, string memory how) internal {
        delete states[_key(rh, provider, challenger)];
        if (providerLoses) {
            emit Closed(rh, challenger, provider, how);
            escrow.slash(provider, challenger);
            _pay(challenger, challengerBond);
        } else {
            emit Closed(rh, provider, challenger, how);
            _pay(provider, challengerBond);
        }
    }

    function _pay(address to, uint256 a) internal {
        (bool ok,) = to.call{value: a}("");
        if (!ok) { (ok,) = address(0xdEaD).call{value: a}(""); }
    }

    function _key(bytes32 rh, address provider, address challenger) internal pure returns (bytes32) {
        return keccak256(abi.encode(rh, provider, challenger));
    }

    /// @dev The challenger reads what a provider publishes from the calldata of his transactions. An account without code
    /// can only be the sender of a top-level call. One that delegates to code (EIP-7702) could decrypt the data on chain
    /// and pass it on in an internal call, where only a tracing node sees it.
    modifier inTheOpen() {
        if (msg.sender.code.length != 0) revert HiddenCalldata();
        _;
    }

    function _at(bytes32 rh, address provider, address challenger, uint256 phase) internal view returns (State storage s) {
        s = states[_key(rh, provider, challenger)];
        if (s.phase == 0 || (phase != 0 && s.phase != phase)) revert WrongPhase();
        if (block.timestamp > s.deadline) revert WrongPhase();
    }

    function _arm(State storage s, uint256 phase) internal {
        s.phase = uint8(phase);
        s.deadline = uint40(block.timestamp + moveTime);
    }

    function _roundBits(bool tape, uint256 height) internal view returns (uint256 b) {
        uint256 left = tape ? height - LEAF_BITS : height;
        b = tape ? tapeFan : traceFan;
        if (b > left) b = left;
    }

    function _checkKids(bytes32 node, bool tape, uint256 height, bytes calldata kids) internal view {
        if (kids.length != 32 << _roundBits(tape, height)) revert BadOpening();
        uint256 a = tape ? 1 : 2;
        bytes32 h;
        assembly ("memory-safe") {
            let p := mload(0x40)
            let n := kids.length
            let w := shl(a, 32)
            calldatacopy(p, kids.offset, n)
            for {} gt(n, 32) {} {
                for { let i := 0 } lt(i, n) { i := add(i, w) } { mstore(add(p, shr(a, i)), keccak256(add(p, i), w)) }
                n := shr(a, n)
            }
            h := mload(p)
        }
        if (h != node) revert BadOpening();
    }

    /// @dev Root implied by node `h` at position `at` and its siblings, 2^a - 1 per level.
    function _up(bytes32 h, uint256 at, bytes calldata path, uint256 a) internal pure returns (bytes32) {
        assembly ("memory-safe") {
            let m := mload(0x40)
            let sib := sub(shl(a, 32), 32)
            let mask := sub(shl(a, 1), 1)
            let c := path.offset
            for { let e := add(c, path.length) } lt(c, e) { c := add(c, sib) } {
                let j := shl(5, and(at, mask))
                calldatacopy(m, c, j)
                mstore(add(m, j), h)
                calldatacopy(add(m, add(j, 32)), add(c, j), sub(sib, j))
                h := keccak256(m, add(sib, 32))
                at := shr(a, at)
            }
        }
        return h;
    }

    function _pair(bytes32 x, bytes32 y) internal pure returns (bytes32 h) {
        assembly ("memory-safe") { mstore(0, x) mstore(32, y) h := keccak256(0, 64) }
    }

    function _tau(uint256 rows) internal pure returns (uint256 k) { k = 1; while (4 ** k < rows) ++k; }
    function _traceDepth(uint256 rows) internal view returns (uint256) { return ((params >> 128) & 0xff) + _tau(rows) + 2; }
    function _tokenDepth(uint256 tokens) internal pure returns (uint256 k) { while ((32 << (2 * k)) < tokens) ++k; }

    /// @dev Unit that produces a trace slot. False if the layout leaves the slot unused.
    function _unit(State storage s, uint256 slot) internal returns (bool) {
        uint256 tau2 = 2 * _tau(s.rows);
        uint256 layer = slot >> (tau2 + 4);
        uint256 quad = (slot >> (tau2 + 2)) & 3;
        uint256 L = (params >> 144) & 0xff;
        uint256 groups = (params >> 136) & 0xff;
        uint256 t;
        uint256 part;
        if (quad < 2) { t = slot & ((1 << tau2) - 1); part = (slot >> tau2) & 3; }
        else { t = (slot & ((4 << tau2) - 1)) >> 2; part = slot & 3; }
        if (quad == 3 || t >= s.rows || part >= groups || layer > L || (layer == L && quad < 2)) return false;
        s.t = uint32(t);
        if (layer == L) { s.unit = uint8(HF); return true; }
        s.layer = uint8(layer);
        if (quad == 2) { s.unit = uint8(AO); return true; }
        s.unit = uint8(KV);
        s.g = uint8(part);
        return true;
    }

    /// @dev Tape slot whose leaf must equal the disputed trace leaf.
    function _outSlot(State storage s, uint256 slot) internal view returns (uint256) {
        uint256 u = s.unit;
        if (u == OUT) return slotTok;
        if (u == AO) return slotO + (slot & 3);
        if (u == HF) return slotHF + (slot & 3);
        return (slot >> (2 * _tau(s.rows) + 2)) & 1 == 0 ? slotK : slotV;
    }
}
