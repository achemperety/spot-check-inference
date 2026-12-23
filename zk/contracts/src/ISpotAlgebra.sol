// SPDX-License-Identifier: MIT
pragma solidity 0.8.28;

/// @notice What `SpotAdapter` asks of its `target`. Both functions are pure apart from calls to contracts whose addresses are part of the target's code.
interface ISpotAlgebra {
    /// @notice Memory image of `Sh`, to be placed at SHAPE. Calldata after the selector: the model's integers, 4 bytes each; returns raw bytes
    function shape() external view;

    /// @param image what `shape` returned
    /// @param w nw, t, tok, next, out, n, number of coordinates of the final point; then every challenge in the order drawn, except the one of the
    /// row masks; then the final point
    /// @param b the key's integers, the rotary row of position t, the messages before the second commitment (from the first message of the
    /// lookup argument on), the messages of the sumcheck over products of pads with its three values
    /// @return total public value of the batched claim, without the opened weight positions and the mask sum
    /// @return a weights at the final point: witness and folded weights
    /// @return d weights at the final point: request
    function eval(bytes calldata image, uint256[] calldata w, bytes calldata b) external view returns (uint256 total, uint256 a, uint256 d);
}
