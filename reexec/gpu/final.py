"""The final run of pre-registration 2: exact serving and vLLM FP16 alternate on the same card, both loaded all the time.
argv[1]: JSON {"lib", "model", "tokens", "set": changes to gpu/settings.json (none in a final run) or "auto" (from tune.json), "version",
"variant": the baseline or "auto" (the fastest whole job in vllm_choice.json), "n": 10, "gpus": [0, 1], "label": "final" or "preliminary"}
Per card: warm-up, then exact block, vLLM block, exact block, vLLM block. An exact block is n rounds of one (P, J) pair in E2, E1 and E0
each. Then one vLLM job under a profiler gives its GPU-busy time. Last, in a process of its own and outside the registered comparison: E2, E0, E2
with int8 matrix products only, and E0 with plain FP16 products in two layouts (speed.py), and the time split. Results go to /kaggle/working/<label>_gpu<d>.json after every block. Only a run labelled "final" decides verdicts."""
import json
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from speed import Smi  # noqa: E402
from vllm_setup import OUT, Worker, checkpoint, vllm_worker  # noqa: E402

EXTRAS = ["E2", "E0", "E2int8", "E0plain", "E0plain44"]


def main():
    a = json.loads(sys.argv[1])
    checkpoint()
    label = a.get("label", "preliminary")
    if a.get("set") == "auto":
        a["set"] = json.load(open(f"{OUT}/tune.json"))["set"]
    if a.get("version") == "auto":
        best = min((r for r in json.load(open(f"{OUT}/vllm_choice.json")) if "J" in r), key=lambda r: r["J"])
        a["version"], a["variant"] = best["version"], best["variant"]
    print(label, "exact settings", json.dumps(a.get("set", {})), "baseline", a["version"], json.dumps(a["variant"]), flush=True)
    for d in a.get("gpus", [0, 1]):
        dst = f"{OUT}/{label}_gpu{d}.json"
        if os.path.exists(dst) and json.load(open(dst)).get("complete"):
            continue
        r = {"gpu": d, "label": label, "args": {k: a[k] for k in ("set", "version", "variant", "n") if k in a}, "exact": [], "vllm": [], "started": time.strftime("%F %T UTC", time.gmtime())}
        r["card"] = subprocess.run(["nvidia-smi", f"--id={d}", "--query-gpu=name,uuid,driver_version,power.limit,clocks.max.sm,ecc.mode.current", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
        ex = Worker([sys.executable, "-u", f"{HERE}/speed.py", "--worker", "--lib", a["lib"], "--model", a["model"], "--tokens", a["tokens"], "--dev", str(d), "--set", json.dumps(a.get("set", {}))],
                    dict(os.environ), f"{OUT}/{label}_exact{d}.log")
        vl = vllm_worker(a["version"], a["variant"], d, f"{OUT}/{label}_vllm{d}.log", profile=True)
        r["ready"] = {"exact": ex.ready, "vllm": vl.ready}
        ex.ask(cmd="block", configs=["E2", "E1", "E0"], n=2)                # warm-up: two jobs each (vLLM did its own at start)
        vl.ask(cmd="block", n=2)
        for b in range(2):
            r["exact"].append(ex.ask(cmd="block", configs=["E2", "E1", "E0"], n=a.get("n", 10)))
            smi = Smi(d)
            q = vl.ask(cmd="block", n=a.get("n", 10))
            q["smi"] = smi.stop()
            r["vllm"].append(q)
            json.dump(r, open(dst, "w"), indent=1)
            e, v = r["exact"][-1]["E2"], q
            print(f"gpu {d} block {b}: exact E2 P {np.median(e['P']):.4f} J {np.median(e['J']):.4f}   vLLM P {np.median(v['P']):.4f} J {np.median(v['J']):.4f}", flush=True)
        try:
            r["vllm_busy"] = vl.ask(cmd="busy", wait=8)
            print("vLLM GPU-busy", json.dumps(r["vllm_busy"]), flush=True)
        except Exception as e:
            r["vllm_busy_error"] = repr(e)
        json.dump(r, open(dst, "w"), indent=1)
        ex.quit(); vl.quit()
        try:
            ex = Worker([sys.executable, "-u", f"{HERE}/speed.py", "--worker", "--formats", "7", "--lib", a["lib"], "--model", a["model"], "--tokens", a["tokens"], "--dev", str(d), "--set", json.dumps(a.get("set", {}))],
                        dict(os.environ), f"{OUT}/{label}_extras{d}.log")
            ex.ask(cmd="block", configs=EXTRAS, n=2)
            r["extras"] = ex.ask(cmd="block", configs=EXTRAS, n=a.get("n", 10))
            r["split"] = ex.ask(cmd="split")
            print("extras", {k: [round(float(np.median(v[q])), 4) for q in "PJ"] for k, v in r["extras"].items() if k != "smi"}, flush=True)
            ex.quit()
        except Exception as e:
            r["extras_error"] = repr(e)
            print("extras failed:", repr(e), flush=True)
        r["complete"] = True
        json.dump(r, open(dst, "w"), indent=1)


main()
