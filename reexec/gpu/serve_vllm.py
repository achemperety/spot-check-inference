"""vLLM in FP16 on the same prompts, as a worker with the protocol of speed.py. Runs in the virtual environment of one vLLM release.
argv[1]: JSON {"model": dir, "prompts": file.npy, "eager": bool, "mnbt": int or null, "backend": str or null, "async": bool or null,
               "gmu": 0.45, "profile_dir": dir or null}"""
import glob
import gzip
import inspect
import json
import os
import sys
import time

G = 128
cfg = json.loads(sys.argv[1])
os.environ.setdefault("VLLM_LOGGING_LEVEL", "INFO")
if cfg.get("profile_dir"):
    os.environ["VLLM_TORCH_PROFILER_DIR"] = cfg["profile_dir"]


def gpu_busy(d):
    """from the newest trace: the sum of the durations of all kernels (the registered definition of GPU-busy time), and for
    comparison the union of all kernel, copy and fill intervals; seconds"""
    fs = glob.glob(d + "/**/*.json*", recursive=True)
    if not fs:
        return None
    f = max(fs, key=os.path.getmtime)
    j = json.load(gzip.open(f, "rt") if f.endswith("gz") else open(f))
    ev = [(e["ts"], e["dur"], e.get("cat")) for e in j["traceEvents"] if e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset") and "dur" in e]
    un, end = 0.0, -1.0
    for ts, dur, _ in sorted(ev):
        a = max(ts, end)
        if ts + dur > a:
            un += ts + dur - a
            end = ts + dur
    for g in fs:
        os.remove(g)
    k = [dur for _, dur, c in ev if c == "kernel"]
    return {"sum": sum(k) * 1e-6, "union": un * 1e-6, "kernels": len(k), "copies": len(ev) - len(k)}


def main():
    import numpy as np
    import torch
    import vllm
    from vllm import LLM, SamplingParams
    kw = dict(model=cfg["model"], dtype="float16", max_model_len=512, max_num_seqs=32, gpu_memory_utilization=cfg.get("gmu", 0.45), enable_prefix_caching=False,
              enforce_eager=bool(cfg.get("eager")), seed=0)
    if cfg.get("mnbt"):
        kw["max_num_batched_tokens"] = cfg["mnbt"]
    if cfg.get("backend"):
        if tuple(int(x) for x in vllm.__version__.split(".")[:2]) < (0, 12):
            os.environ["VLLM_ATTENTION_BACKEND"] = cfg["backend"]
        else:
            kw["attention_backend"] = cfg["backend"]
    if cfg.get("async") is not None:
        kw["async_scheduling"] = bool(cfg["async"])
    if cfg.get("profile_dir") and tuple(int(x) for x in vllm.__version__.split(".")[:2]) >= (0, 13):
        kw["profiler_config"] = {"profiler": "torch", "torch_profiler_dir": cfg["profile_dir"], "torch_profiler_with_stack": False}
    llm = LLM(**kw)
    prompts = np.load(cfg["prompts"]).tolist()
    ins = [{"prompt_token_ids": p} for p in prompts]
    sp = {n: SamplingParams(temperature=0.0, max_tokens=n, ignore_eos=True, detokenize=False) for n in (1, G)}

    def job(n):
        t = time.perf_counter()
        out = llm.generate(ins, sp[n], use_tqdm=False)
        s = time.perf_counter() - t
        assert all(len(o.outputs[0].token_ids) == n for o in out)
        return s, [list(o.outputs[0].token_ids) for o in out]
    for _ in range(2):
        job(1); job(G)
    print("@@" + json.dumps({"ready": True, "vllm": vllm.__version__, "torch": torch.__version__, "cuda": torch.version.cuda, "cfg": cfg}), flush=True)
    for line in sys.stdin:
        q = json.loads(line)
        if q["cmd"] == "quit":
            break
        if q["cmd"] == "block":
            P, J = [], []
            for _ in range(q["n"]):
                P.append(job(1)[0]); J.append(job(G)[0])
            print("@@" + json.dumps({"P": P, "J": J}), flush=True)
        elif q["cmd"] == "tokens":
            print("@@" + json.dumps({"generated": job(G)[1]}), flush=True)
        elif q["cmd"] == "busy":
            r = {}
            for k, n in (("P", 1), ("J", G)):
                llm.start_profile(); s, _ = job(n); llm.stop_profile()
                time.sleep(q.get("wait", 5))
                r[k] = {"busy": gpu_busy(cfg["profile_dir"]), "wall_under_profiler": s}
            print("@@" + json.dumps(r), flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
