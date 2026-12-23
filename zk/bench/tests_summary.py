"""C3, C4, C5 from the test suites: every collected case of tests/test_attacks.py is one kind of false statement, tampered witness or
tampered proof (its id names it); C4 from tests/test_zk.py; C5 from bench/results/agree.json and tests/test_chain.py."""
import json
import os
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

from common import OUT, ROOT, save


def run(f, extra_env=None):
    x = tempfile.mktemp(suffix=".xml")
    env = dict(os.environ, **(extra_env or {}))
    subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", f"--junitxml={x}", os.path.join(ROOT, "tests", f)], env=env, capture_output=True, text=True)
    cases = []
    for tc in ET.parse(x).getroot().iter("testcase"):
        st = "failed" if tc.find("failure") is not None or tc.find("error") is not None else "skipped" if tc.find("skipped") is not None else "passed"
        cases.append((tc.get("name"), st))
    os.remove(x)
    return cases


att = run("test_attacks.py")
zk = run("test_zk.py")
chain = run("test_chain.py", {"PATH": os.path.expanduser("~/tools/bin") + ":" + os.environ["PATH"], "FOUNDRY_SOLC": os.path.expanduser("~/tools/solc-0.8.28")})
prf = run("test_proofs.py")
ran = [c for c in att if c[1] != "skipped"]
agree = json.load(open(os.path.join(OUT, "agree.json"))) if os.path.exists(os.path.join(OUT, "agree.json")) else None
zkd = dict(zk)
res = dict(
    c3=dict(kinds=len({n.split("[")[0] + ("[" + n.split("[")[1] if "[" in n else "") for n, _ in ran}), cases=len(ran), accepted=sum(1 for _, s in ran if s == "failed"), names=[n for n, _ in ran]),
    c4=dict(masks="holds" if zkd.get("test_every_message_has_its_own_mask") == "passed" else "fails",
            uniform="holds" if zkd.get("test_values_are_uniform") == "passed" else "fails", all=zk),
    c5=dict(tried=(agree["tried"] if agree else 0) + sum(1 for _, s in chain if s != "skipped"),
            agree=(agree["agree"] if agree else 0) + sum(1 for _, s in chain if s == "passed"), chain_tests=chain),
    totals={f: dict(passed=sum(1 for _, s in c if s == "passed"), failed=sum(1 for _, s in c if s == "failed"), skipped=sum(1 for _, s in c if s == "skipped"))
            for f, c in (("test_proofs.py", prf), ("test_attacks.py", att), ("test_zk.py", zk), ("test_chain.py", chain))})
print(json.dumps(res["totals"]), res["c3"]["kinds"], res["c4"]["masks"], res["c4"]["uniform"], res["c5"]["agree"], res["c5"]["tried"])
save("tests", res)
