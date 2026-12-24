// SPDX-License-Identifier: MIT
pragma solidity 0.8.28;

import {Receipt, Receipts} from "./Receipts.sol";

/// @title Escrow
/// @notice Holds the provider's bond and the clients' payment channels. A bond is slashed in full, once, by a dispute
/// game, by two receipts for one request, or by failing to reveal a committed output in time.
contract Escrow {
    error NotAllowed();
    error BadSignature();
    error TooEarly();
    error TooLate();
    error BadOpening();

    event Slashed(address indexed provider, address indexed to, uint256 bond, string reason);
    event Settled(address indexed client, address indexed provider, uint256 paid);
    event OutputDemanded(bytes32 indexed receiptHash, address indexed provider, address indexed client, uint256 deadline);
    event OutputRevealed(bytes32 indexed receiptHash, bytes tokens);
    event Closing(address indexed client, address indexed provider, uint256 closeAt);

    /// @dev Share of a slashed bond that goes to whoever proves the fault. The rest is burned. A cheater who is about to
    /// lose can always slash himself first through a friend and keep this share, so only the burned part deters.
    uint256 public constant REWARD_BPS = 1000;
    bytes32 internal constant VOUCHER = keccak256("Voucher(address client,address provider,uint256 epoch,uint256 total)");
    uint40 internal constant DONE = type(uint40).max;
    address internal constant BURN = 0x000000000000000000000000000000000000dEaD;
    /// @dev Gas for the client's account when `revealOutput` returns the rest of his deposit, on top of the 2,300 that come with any payment. The provider
    /// must make that call or lose his bond, and is paid back a fixed amount for it, so the client's account must not decide what it costs: with all
    /// gas passed on, a client contract could spend the provider's whole gas limit. 10,000 lets a wallet contract behind a proxy take the money
    /// (a storage read, a delegated call and an event: about 6,500 by the gas schedule, not measured); a client whose account wants more loses
    /// that rest, as an account that refuses money always did.
    uint256 internal constant REST_GAS = 10_000;

    uint256 public immutable unbonding;
    uint256 public immutable moveTime;
    uint256 public immutable window; // time after a receipt in which it can be disputed or its output demanded
    uint256 public immutable priceCap; // highest gas price at which publishing a demanded output is paid back
    bytes32 public immutable dom;
    address public immutable owner;
    address public game; // set once

    struct Bond { uint128 amount; uint64 exitAt; bool slashed; }
    struct Channel { uint128 deposit; uint128 paid; uint64 closeAt; uint64 epoch; }
    struct Demand { address client; uint40 deadline; }

    mapping(address => Bond) public bonds;
    mapping(address client => mapping(address provider => Channel)) public channels;
    mapping(bytes32 receiptHash => mapping(address provider => Demand)) public demands;

    constructor(uint256 unbonding_, uint256 moveTime_, uint256 window_, uint256 priceCap_) {
        // a bond must outlive the last dispute that can be opened against it: at most 64 moves
        if (unbonding_ < window_ + 64 * moveTime_) revert TooEarly();
        unbonding = unbonding_;
        moveTime = moveTime_;
        window = window_;
        priceCap = priceCap_;
        dom = Receipts.domain(address(this));
        owner = msg.sender;
    }

    function setGame(address g) external {
        if (msg.sender != owner || game != address(0)) revert NotAllowed();
        game = g;
    }

    // ---- provider bond
    function deposit() external payable {
        Bond storage b = bonds[msg.sender];
        if (b.slashed || game == address(0)) revert NotAllowed(); // nobody can be bound to a game named later
        b.amount += uint128(msg.value);
        b.exitAt = 0;
    }

    function requestExit() external { bonds[msg.sender].exitAt = uint64(block.timestamp + unbonding); }

    function withdraw() external {
        Bond storage b = bonds[msg.sender];
        if (b.exitAt == 0 || block.timestamp < b.exitAt) revert TooEarly();
        uint256 a = b.amount;
        b.amount = 0;
        _pay(msg.sender, a);
    }

    /// @notice Can the calling game open a dispute against this provider? No minimum: a small bond is no shelter.
    function disputable(address provider) external view returns (bool) {
        Bond storage b = bonds[provider];
        return msg.sender == game && b.amount != 0 && !b.slashed;
    }

    /// @notice What a client checks before sending a request: a bond of the size he needs, never slashed, no exit under
    /// way. A provider who has asked to leave can still be disputed, but his bond may be gone before the
    /// window of a new receipt ends.
    function accepting(address provider, uint256 need) external view returns (bool) {
        Bond storage b = bonds[provider];
        return b.amount != 0 && b.amount >= need && !b.slashed && b.exitAt == 0;
    }

    function slash(address provider, address to) external {
        if (msg.sender != game) revert NotAllowed();
        _slash(provider, to, "dispute");
    }

    function _slash(address provider, address to, string memory why) internal {
        Bond storage b = bonds[provider];
        uint256 a = b.amount;
        b.amount = 0;
        b.slashed = true;
        emit Slashed(provider, to, a, why);
        uint256 r = a * REWARD_BPS / 10000;
        _payOrBurn(to, r);
        _payOrBurn(BURN, a - r);
    }

    /// @notice Two receipts for one request with different contents: the provider tried again with another root. A second
    /// receipt that differs only in its time is no fault: an honest provider who has lost his records may sign one.
    function equivocation(bytes32 model1, Receipt calldata r1, bytes calldata sig1, bytes32 model2, Receipt calldata r2, bytes calldata sig2) external {
        bytes32 h1 = Receipts.hash(r1, model1);
        bytes32 h2 = Receipts.hash(r2, model2);
        address p = Receipts.recover(dom, h1, sig1);
        if (p == address(0) || p != Receipts.recover(dom, h2, sig2)) revert BadSignature();
        if (r1.request != r2.request || bonds[p].amount == 0) revert NotAllowed();
        if (model1 == model2 && r1.tokenRoot == r2.tokenRoot && r1.traceRoot == r2.traceRoot && r1.rows == r2.rows && r1.prompt == r2.prompt) revert NotAllowed();
        _slash(p, msg.sender, "equivocation");
    }

    // ---- payment channel: one deposit, cumulative vouchers off-chain
    function openChannel(address provider) external payable {
        Channel storage c = channels[msg.sender][provider];
        c.deposit += uint128(msg.value);
        c.closeAt = 0;
    }

    function settle(address client, uint256 total, bytes calldata sig) external {
        Channel storage c = channels[client][msg.sender];
        if (Receipts.recover(dom, keccak256(abi.encode(VOUCHER, client, msg.sender, c.epoch, total)), sig) != client) revert BadSignature();
        if (total > c.deposit) total = c.deposit;
        uint256 due = total - c.paid; // reverts on an old voucher
        c.paid = uint128(total);
        emit Settled(client, msg.sender, due);
        _pay(msg.sender, due);
    }

    function closeChannel(address provider) external {
        channels[msg.sender][provider].closeAt = uint64(block.timestamp + unbonding);
        emit Closing(msg.sender, provider, block.timestamp + unbonding);
    }

    function reclaim(address provider) external {
        Channel storage c = channels[msg.sender][provider];
        if (c.closeAt == 0 || block.timestamp < c.closeAt) revert TooEarly();
        uint256 a = c.deposit - c.paid;
        // a new epoch: vouchers of the closed channel must not be worth anything in a later one
        channels[msg.sender][provider] = Channel(0, 0, 0, c.epoch + 1);
        _pay(msg.sender, a);
    }

    // ---- forced output: the only data a provider can be made to publish
    /// @notice Gas of `revealOutput`, fitted from above to measurements, and the number of 128-byte leaves it takes.
    function revealGas(Receipt calldata r) public pure returns (uint256 gas_, uint256 n) {
        uint256 last = r.rows >> 5;
        n = last - (r.prompt >> 5) + 1;
        gas_ = 54_000 + 4_000 * n;
        for (; last != 0; last >>= 2) gas_ += 5_000; // up to three hashes per level
    }

    /// @notice The client holds a signed receipt but no output, or an output that does not match `tokenRoot`. He deposits
    /// what publishing may cost at most. The provider gets back his base fee and no more, so that neither side gains by
    /// making the other use the chain; the client gets the rest.
    function demandOutput(bytes32 model, Receipt calldata r, bytes calldata sig) external payable {
        bytes32 h = Receipts.hash(r, model);
        address p = Receipts.recover(dom, h, sig);
        if (p == address(0) || bonds[p].amount == 0) revert BadSignature();
        // keyed by provider too: anyone can sign a copy of the receipt, and must not get in the way of this demand
        Demand storage d = demands[h][p];
        (uint256 g,) = revealGas(r);
        if (d.deadline != 0 || msg.value != g * priceCap) revert NotAllowed();
        if (block.timestamp > uint256(r.time) + window) revert TooLate(); // nobody has to keep outputs for ever
        (d.client, d.deadline) = (msg.sender, uint40(block.timestamp + moveTime));
        emit OutputDemanded(h, p, msg.sender, block.timestamp + moveTime);
    }

    /// @param leaves the consecutive 128-byte token leaves that hold tokens `prompt`..`rows`, to the end of the tree
    /// @param left   hashes to the left of them, up to three per level, lowest level first
    function revealOutput(bytes32 model, Receipt calldata r, address provider, bytes calldata leaves, bytes calldata left) external {
        bytes32 h = Receipts.hash(r, model);
        Demand storage d = demands[h][provider];
        if (d.deadline == 0 || d.deadline == DONE) revert NotAllowed();
        (uint256 g, uint256 n) = revealGas(r);
        if (_tailRoot(leaves, r.prompt >> 5, n, left) != r.tokenRoot) revert BadOpening();
        d.deadline = DONE; // once per receipt: a client cannot make the provider publish again and again
        emit OutputRevealed(h, leaves);
        uint256 price = block.basefee < priceCap ? block.basefee : priceCap;
        _payOrBurn(msg.sender, g * price);
        _payOrBurn(d.client, g * (priceCap - price), REST_GAS);
    }

    /// @dev Root of the 4-ary token tree from its last `n` leaves. What lies to their right is empty by construction.
    function _tailRoot(bytes calldata leaves, uint256 first, uint256 n, bytes calldata left) internal pure returns (bytes32) {
        if (leaves.length != n * 128) revert BadOpening();
        bytes32[] memory x = new bytes32[](n);
        for (uint256 i; i < n; ++i) x[i] = keccak256(leaves[i * 128:i * 128 + 128]);
        bytes32 empty;
        uint256 o;
        uint256 last = first + n - 1;
        for (; last != 0; last >>= 2) {
            uint256 pad = first & 3;
            uint256 m = (pad + n + 3) >> 2;
            for (uint256 j; j < m; ++j) {
                bytes32[4] memory c;
                for (uint256 q; q < 4; ++q) {
                    uint256 i = 4 * j + q;
                    c[q] = i < pad ? bytes32(left[o + 32 * i:o + 32 * i + 32]) : i < pad + n ? x[i - pad] : empty;
                }
                x[j] = keccak256(abi.encode(c));
            }
            empty = keccak256(abi.encode(empty, empty, empty, empty));
            o += 32 * pad;
            first >>= 2;
            n = m;
        }
        if (o != left.length) revert BadOpening();
        return x[0];
    }

    /// @notice Anyone may call this. Reward and deposit go to the client who demanded.
    function outputTimeout(bytes32 model, Receipt calldata r, address provider) external {
        Demand storage d = demands[Receipts.hash(r, model)][provider];
        if (d.deadline == 0 || block.timestamp <= d.deadline) revert TooEarly();
        d.deadline = DONE;
        _slash(provider, d.client, "output withheld");
        (uint256 g,) = revealGas(r);
        _payOrBurn(d.client, g * priceCap);
    }

    /// @dev Money the caller asks for goes to him or stays where it is.
    function _pay(address to, uint256 a) internal {
        (bool ok,) = to.call{value: a}("");
        if (!ok) revert NotAllowed();
    }

    /// @dev Money that is due to somebody else: a recipient who refuses it cannot block a slash or a deadline.
    function _payOrBurn(address to, uint256 a) internal {
        (bool ok,) = to.call{value: a}("");
        if (!ok) { (ok,) = BURN.call{value: a}(""); }
    }

    /// @dev The same with a limit on the recipient's gas: for money that the caller is made to send to somebody who may wish him ill. `_slash` and
    /// `outputTimeout` need none: there the money goes to the party the call is made for, who can make it himself, and nobody has to make it for him.
    function _payOrBurn(address to, uint256 a, uint256 gasLimit) internal {
        (bool ok,) = to.call{value: a, gas: gasLimit}("");
        if (!ok) { (ok,) = BURN.call{value: a}(""); }
    }
}
