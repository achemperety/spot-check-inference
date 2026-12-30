"""The on-chain side on a local devnet (anvil, its default test accounts): contracts, and proofs packed for the ERC-8535 adapter."""
import json
import os
import socket
import subprocess
import time

import numpy as np
from ivl import chain as base
from ivl.chain import tool
from web3 import Web3

from .protocol import keccak, token_numbers, u32

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
CONTRACTS = os.path.join(ROOT, "contracts")
TX_CAP = 1 << 24                                                          # EIP-7825


def build():
    env = dict(os.environ)
    solc = os.path.expanduser("~/tools/solc-0.8.28")
    if "FOUNDRY_SOLC" not in env and os.path.exists(solc):
        env["FOUNDRY_SOLC"] = solc
    r = subprocess.run([tool("forge"), "build"], cwd=CONTRACTS, env=env, capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(r.stdout[-3000:] + r.stderr[-3000:])


class Chain(base.Chain):
    """A devnet with today's limits: contract size, gas per transaction."""

    def __init__(self, hardfork="osaka", *args):
        base.ARTIFACTS = os.path.join(CONTRACTS, "out")
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        self.p = subprocess.Popen([tool("anvil"), "--port", str(port), "--host", "127.0.0.1", "--hardfork", hardfork, "--silent", "--order", "fifo",
                                   "--gas-limit", "60000000", "--enable-tx-gas-limit", *args], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        os.environ["NO_PROXY"] = os.environ["no_proxy"] = os.environ.get("NO_PROXY", "") + ",127.0.0.1"
        self.w3 = Web3(Web3.HTTPProvider(f"http://127.0.0.1:{port}", request_kwargs={"timeout": 300}))
        for _ in range(200):
            try:
                if self.w3.is_connected():
                    break
            except Exception:
                pass
            time.sleep(0.05)
        self.acc = self.w3.eth.accounts
        self.log = []

    def size(self, name):
        with open(os.path.join(base.ARTIFACTS, f"{name}.sol", f"{name}.json")) as fh:
            return len(json.load(fh)["deployedBytecode"]["object"]) // 2 - 1


# ---------------------------------------------------------------- packing

def rotary_tree(pub):
    """Layers of the tree over the rotary rows of all positions: 64 cosines and 64 sines of 2 bytes each per leaf."""
    T = int(pub["pub"][7])
    n = 1
    while n < T:
        n *= 2
    rows = [b"".join((int(x) & 0xffff).to_bytes(2, "big") for x in np.concatenate([pub["cos"][t], pub["sin"][t]])) for t in range(T)] + [bytes(256)] * (n - T)
    layers = [[keccak(r) for r in rows]]
    while len(layers[-1]) > 1:
        a = layers[-1]
        layers.append([keccak(a[i] + a[i + 1]) for i in range(0, len(a), 2)])
    return rows, layers


def key(pub, tree=None):
    """The verifying key: public integers, root of the weight commitment, root of the rotary table. Its hash is the entry's vkHash."""
    return u32(*(int(x) & 0xffffffff for x in pub["pub"])) + pub["wroot"] + (tree or rotary_tree(pub))[1][-1][0]


def statement(root, n, use, col):
    _, t, tok, nxt, out = col
    token_numbers([tok, nxt])                                             # whole numbers; whether the model has them is for the contract to say
    return root + u32(n, use, t, tok, out)


def pack(pub, root, n, use, col, proof, tree=None):
    """(commitment, output, proof bytes) as the adapter takes them."""
    rows, layers = tree or rotary_tree(pub)
    t = col[1]
    path = b"".join(a[(t >> i) ^ 1] for i, a in enumerate(layers[:-1]))
    st = statement(root, n, use, col)
    return keccak(st), u32(col[3]), key(pub, (rows, layers)) + rows[t] + path + st + proof


class Spot:
    """The deployed contracts and one registered verifier per key."""

    def __init__(self, ch):
        self.ch = ch
        self.registry = ch.deploy("VerifierRegistry")
        self.shape = ch.deploy("SpotShape")
        self.second = ch.deploy("SpotAlgebra2")
        self.target = ch.deploy("SpotAlgebra", self.shape.address, self.second.address)
        self.adapter = ch.deploy("SpotAdapter")

    def entry(self, pub, tree=None, gas=1_000_000):
        h = lambda c: keccak(bytes(self.ch.w3.eth.get_code(c.address)))  # noqa: E731
        return (1, 4, gas, h(self.adapter), h(self.target), keccak(key(pub, tree)), bytes(32))

    def register(self, pub, tree=None, gas=1_000_000):
        e = self.entry(pub, tree, gas)
        vid = self.registry.functions.computeId(self.adapter.functions.proofSystem().call(), e).call()
        if not self.registry.functions.exists(vid).call():
            self.ch.send(self.registry.functions.register(e, self.adapter.address, self.target.address), self.ch.acc[0], label="register")
        return e, vid

    def verify(self, vk, commitment, output, proof, gas=200_000_000, target=None):
        """The adapter alone, as a call. Returns True, False, or the revert data."""
        from web3.exceptions import ContractLogicError
        f = self.adapter.functions.verify(target or self.target.address, vk, 4, [commitment], output, proof)
        try:
            return f.call({"gas": gas})
        except ContractLogicError as e:
            return "revert " + base.reason(e.data)


def adapter_gas(spot, vk, commitment, output, proof, step=10_000):
    """Least gas, to `step`, with which the adapter accepts: what a caller has to name as verifyGas."""
    w3 = spot.ch.w3
    data = spot.adapter.encode_abi("verify", (spot.target.address, vk, 4, [commitment], output, proof))
    raw = bytes.fromhex(data[2:])
    base_ = 21_000 + sum(16 if b else 4 for b in raw)

    def ok(g):
        r = w3.provider.make_request("eth_call", [{"to": spot.adapter.address, "data": data, "gas": hex(base_ + g)}, "latest"])
        return r.get("result", "")[-1:] == "1"
    lo, hi = 0, 1_000_000
    while not ok(hi):
        lo, hi = hi, 2 * hi
        if hi > 1 << 26:
            raise RuntimeError("the adapter does not accept this proof")
    while hi - lo > step:
        m = (lo + hi) // 2
        lo, hi = (lo, m) if ok(m) else (m, hi)
    return hi
