// SPDX-License-Identifier: MIT
pragma solidity 0.8.28;

import {SpotAlgebra} from "../src/SpotAlgebra.sol";
import {SpotAlgebra2} from "../src/SpotAlgebra2.sol";
import {F, BASE} from "../src/F.sol";

/// @notice Test only: the intermediate values of the arithmetic, to compare with the native verifier claim by claim.
contract AlgebraTrace is SpotAlgebra {
    constructor(address f, address s) SpotAlgebra(f, s) {}

    function trace(bytes calldata image, uint256[] calldata w, bytes calldata b) external view returns (uint256[] memory r) {
        _first(image, w, b);
        address to = second;
        bytes memory z;
        assembly ("memory-safe") {
            let p := mload(0x40)
            if iszero(staticcall(gas(), to, BASE, sub(p, BASE), 0, 0)) { returndatacopy(0, 0, returndatasize()) revert(0, returndatasize()) }
            z := p mstore(0x40, add(p, add(returndatasize(), 0x20))) mstore(z, returndatasize()) returndatacopy(add(z, 0x20), 0, returndatasize())
        }
        r = abi.decode(z, (uint256[]));
    }
}

contract AlgebraTrace2 is SpotAlgebra2 {
    fallback(bytes calldata) external override returns (bytes memory) {
        G memory g = _second();
        uint256 pads = _pads(g);
        uint256 n = g.NC;
        uint256 m = g.s.NP + g.s.K3;
        uint256[] memory r = new uint256[](6 + 3 * n + m);
        (r[0], r[1], r[2], r[3], r[4], r[5]) = (F.canon(g.sum), F.canon(pads), n, m, g.s.rowsA, g.s.rows2);
        for (uint256 i = 0; i < n; i++) (r[6 + i], r[6 + n + i], r[6 + 2 * n + i]) = (F.canon(F.at(g.A, i + 1)), F.canon(F.at(g.D, i + 1)), F.canon(F.at(g.V, i + 1)));
        for (uint256 i = 0; i < m; i++) r[6 + 3 * n + i] = F.canon(F.at(g.C, i));
        return abi.encode(r);
    }
}
