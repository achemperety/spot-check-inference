"""G1, G2 (and S2 for the fixtures): the chain tests run on a local anvil with the EIP-7825 cap enforced; this collects their numbers."""
import json
import os
import subprocess
import sys
import tempfile

from common import ROOT, save

log = tempfile.mktemp(suffix=".jsonl")
env = dict(os.environ, SPOT_GAS_LOG=log, PATH=os.path.expanduser("~/tools/bin") + ":" + os.environ["PATH"], FOUNDRY_SOLC=os.path.expanduser("~/tools/solc-0.8.28"))
r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-k", "dispute", os.path.join(ROOT, "tests", "test_chain.py")], env=env, capture_output=True, text=True)
print(r.stdout[-400:])
rows = [json.loads(x) for x in open(log)]
os.remove(log)
save("gas", dict(cases=rows, tests_passed=r.returncode == 0, cap=16_777_216, fork="osaka (anvil --hardfork osaka --enable-tx-gas-limit)"))
