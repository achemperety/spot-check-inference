"""Several versions of the engine against each other on one card, taking turns block by block, so that all of them see the same
temperature: the before and after numbers of the optimisation log.
argv[1]: JSON {"engines": [{"name", "speed": path of its speed.py, "lib", "set": {...}, "formats"}], "model", "tokens", "dev", "n": pairs per block,
"rounds", "out"}. Medians over all pairs, and the median over the rounds of the ratio to the engine before it."""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from vllm_setup import OUT, Worker  # noqa: E402


def main():
    a = json.loads(sys.argv[1])
    w, res = {}, {"engines": a["engines"], "blocks": {}, "smi": {}}
    for e in a["engines"]:
        w[e["name"]] = Worker([sys.executable, "-u", e["speed"], "--worker", "--lib", e["lib"], "--model", a["model"], "--tokens", a["tokens"], "--dev", str(a.get("dev", 0)),
                               "--set", json.dumps(e.get("set", {})), *(["--formats", str(e["formats"])] if "formats" in e else [])], dict(os.environ), f"{OUT}/ab_{len(w)}.log")
    for r in range(a.get("rounds", 6) + 1):             # the first round only warms up
        for k, p in w.items():
            q = p.ask(cmd="block", configs=["E2"], n=a.get("n", 3))
            if r:
                res["blocks"].setdefault(k, []).append(q["E2"]); res["smi"].setdefault(k, []).append([q["smi"][s][1] for s in ("clock_mhz", "power_w", "temp_c")])
        json.dump(res, open(a["out"], "w"), indent=1)
    last = None
    for k, b in res["blocks"].items():
        m = {q: float(np.median(np.concatenate([x[q] for x in b]))) for q in "PJ"}
        m["D"] = m["J"] - m["P"]
        if last:
            m |= {q + "_ratio": float(np.median([np.median(x[q]) / np.median(y[q]) for x, y in zip(b, res["blocks"][last])])) for q in "PJ"}
        res.setdefault("medians", {})[k] = m
        print(k, {q: round(v, 4) for q, v in m.items()}, "clock, power, temperature", np.median(res["smi"][k], axis=0).tolist(), flush=True)
        last = k
    json.dump(res, open(a["out"], "w"), indent=1)
    for p in w.values():
        p.quit()


main()
