"""Local devnet driver (anvil, default test accounts only)."""
import json
import os
import shutil
import socket
import subprocess
import time

from web3 import Web3
from web3.exceptions import ContractLogicError, ContractPanicError

from .engine import ROOT

ARTIFACTS = os.path.join(ROOT, "contracts", "out")
ERRORS = {}                     # selector -> name of a custom error


def tool(name):
    p = shutil.which(name) or os.path.expanduser(f"~/tools/bin/{name}")
    if not os.path.exists(p):
        raise RuntimeError(f"{name} not found; see README.md, section Set-up")
    return p


def build():
    env = dict(os.environ)
    solc = os.path.expanduser("~/tools/solc-0.8.28")
    if "FOUNDRY_SOLC" not in env and os.path.exists(solc):
        env["FOUNDRY_SOLC"] = solc
    r = subprocess.run([tool("forge"), "build"], cwd=os.path.join(ROOT, "contracts"), env=env, capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(r.stdout[-3000:] + r.stderr[-3000:])


def artifact(name):
    with open(os.path.join(ARTIFACTS, f"{name}.sol", f"{name}.json")) as fh:
        a = json.load(fh)
    for e in a["abi"]:
        if e["type"] == "error":
            ERRORS[Web3.keccak(text=f"{e['name']}({','.join(i['type'] for i in e['inputs'])})")[:4].hex()] = e["name"]
    return a["abi"], a["bytecode"]["object"]


def reason(data):
    """Name of the custom error in some revert data."""
    h = str(data or "").removeprefix("0x")
    return "Panic" if h[:8] == "4e487b71" else ERRORS.get(h[:8], h or "no data")


def raw_args(abi_fn, data):
    """Arguments of a call as Solidity reads them: offsets are followed, padding and gaps are ignored. A strict ABI
    decoder refuses some calldata that a contract accepts, and whoever relied on one could be blinded that way."""
    word = lambda p: bytes(data[p:p + 32]).ljust(32, b"\0")  # noqa: E731
    num = lambda p: int.from_bytes(word(p), "big")  # noqa: E731
    out = {}
    for i, a in enumerate(abi_fn["inputs"]):
        h = 4 + 32 * i
        if a["type"] == "bytes":
            o = 4 + num(h)
            out[a["name"]] = bytes(data[o + 32:o + 32 + num(o)])
        elif a["type"] == "bytes32":
            out[a["name"]] = word(h)
        elif a["type"].startswith("uint") or a["type"] == "address":
            out[a["name"]] = num(h)
        else:
            raise NotImplementedError(a["type"])
    return out


class Chain:
    def __init__(self):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        self.p = subprocess.Popen([tool("anvil"), "--port", str(port), "--host", "127.0.0.1", "--hardfork", "prague", "--silent",
                                   "--order", "fifo"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        env_no_proxy = os.environ.get("NO_PROXY", "")
        os.environ["NO_PROXY"] = os.environ["no_proxy"] = env_no_proxy + ",127.0.0.1"
        self.w3 = Web3(Web3.HTTPProvider(f"http://127.0.0.1:{port}", request_kwargs={"timeout": 60}))
        for _ in range(100):
            try:
                if self.w3.is_connected():
                    break
            except Exception:
                pass
            time.sleep(0.05)
        self.acc = self.w3.eth.accounts
        self.log = []

    def close(self):
        self.p.terminate()
        self.p.wait()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()

    def rpc(self, method, *params):
        r = self.w3.provider.make_request(method, list(params))
        if "error" in r and r["error"]:
            raise RuntimeError(r["error"])
        return r["result"]

    def deploy(self, name, *args, sender=0):
        abi, code = artifact(name)
        c = self.w3.eth.contract(abi=abi, bytecode=code)
        tx = c.constructor(*args).transact({"from": self.acc[sender], "gas": 16_000_000})
        r = self.w3.eth.wait_for_transaction_receipt(tx, poll_latency=0.01)
        if r.status != 1:
            raise RuntimeError(f"{name} was not deployed")
        self.log.append(("deploy " + name, "deployer", r.gasUsed))
        return self.w3.eth.contract(address=r.contractAddress, abi=abi)

    def send(self, fn, sender, value=0, label=None, gas=12_000_000):
        """Send, require success, record the gas used. Returns the receipt."""
        tx = fn.transact({"from": sender, "value": value, "gas": gas})
        r = self.w3.eth.wait_for_transaction_receipt(tx, poll_latency=0.005)
        if r.status != 1:
            raise RuntimeError(f"{label or fn.fn_name} reverted")
        r = dict(r)
        self.log.append((label or fn.fn_name, sender, r["gasUsed"]))
        return r

    def reverts(self, fn, sender, value=0, why=None):
        """Does the contract refuse this call? `why` names the errors that count, so that no check passes for the wrong
        reason. Errors of any other origin (an ABI encoder, the connection) are not an answer and propagate."""
        try:
            fn.call({"from": sender, "value": value, "gas": 12_000_000})
            return False
        except ContractLogicError as e:
            self.why = "Panic" if isinstance(e, ContractPanicError) else reason(e.data)
        if why and self.why not in why.split("|"):
            raise AssertionError(f"{fn.fn_name} refused with {self.why}, expected {why}")
        return True

    def raw_reverts(self, to, data, sender, value=0):
        """Same for calldata that an ABI encoder would not produce."""
        r = self.w3.provider.make_request("eth_call", [{"from": sender, "to": to, "value": hex(value), "gas": hex(12_000_000), "data": "0x" + data.hex()}, "latest"])
        if r.get("error") and "revert" not in str(r["error"]).lower():
            raise RuntimeError(r["error"])
        self.why = reason(r["error"].get("data")) if r.get("error") else None
        return bool(r.get("error"))

    def warp(self, seconds):
        self.rpc("evm_increaseTime", seconds)
        self.rpc("evm_mine")
