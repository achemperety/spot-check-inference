"""Installs several vLLM releases, each in its own environment, and measures which variant is fastest on this card for the workload
(pre-registration 2: "choice of baseline"). argv[1]: JSON {"versions": [[version, [variant, ...]], ...], "n": 3, "dev": 0}.
Writes /kaggle/working/vllm_choice.json after every variant; variants already in it are skipped."""
import hashlib
import json
import os
import queue
import signal
import subprocess
import sys
import threading
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUT, HF = "/kaggle/working", "/tmp/hf/tinyllama"
REV, SHA = "fe8a4ea1ffedaf415f4da2f062534de366a451e6", "6e6001da2106d4757498752a021df6c2bdc332c650aae4bae6b0c004dcf14933"


def fetch(url, dst, tries=12):
    """a stalled transfer is cut after 20 s and resumed"""
    for i in range(tries):
        r = subprocess.run(["curl", "-sSfL", "--connect-timeout", "20", "--speed-limit", "200000", "--speed-time", "20", "-C", "-", "-o", dst + ".part", url], capture_output=True, text=True)
        if r.returncode == 0:
            os.replace(dst + ".part", dst)
            return
        print(f"download of {os.path.basename(dst)}, attempt {i + 1}: {r.stderr.strip()[-160:]}", flush=True)
        time.sleep(3)
    raise RuntimeError(f"{url} cannot be fetched")


def checkpoint():
    os.makedirs(HF, exist_ok=True)
    t = time.time()
    for f in ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "tokenizer.model", "special_tokens_map.json", "model.safetensors"):
        if not os.path.exists(f"{HF}/{f}"):
            fetch(f"https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0/resolve/{REV}/{f}", f"{HF}/{f}")
    h = hashlib.sha256()
    with open(f"{HF}/model.safetensors", "rb") as fh:
        while b := fh.read(1 << 24):
            h.update(b)
    if h.hexdigest() != SHA:
        raise RuntimeError("checkpoint differs from the one the integer model was made from")
    print(f"checkpoint verified after {time.time() - t:.0f} s", flush=True)


def venv(ver):
    """environment of one release; returns its python"""
    d = f"/tmp/venv/{ver}"
    py = f"{d}/bin/python"
    if not os.path.exists(f"{d}/ok"):
        t = time.time()
        if subprocess.run("which uv", shell=True, capture_output=True).returncode:
            subprocess.run([sys.executable, "-m", "pip", "-q", "install", "uv"], check=True, timeout=300)
        subprocess.run(["uv", "venv", "-q", "--python", "3.12", d], check=True, timeout=300)
        extra = []
        if ver.startswith("0.8"):
            extra = ["transformers==4.51.3"]
        elif ver.startswith("0.11"):
            extra = ["transformers==4.57.1"]
        r = subprocess.run(["uv", "pip", "install", "-q", "--python", py, f"vllm=={ver}", *extra], capture_output=True, text=True, timeout=1200)
        if r.returncode:
            print(r.stderr[-3000:])
            return None
        open(f"{d}/ok", "w").write("")
        print(f"vllm {ver} installed in {time.time() - t:.0f} s", flush=True)
    return py


def libcuda():
    """FlashInfer compiles its kernels at start and links them with -lcuda. Kaggle's image has that library only under its versioned
    name in the driver's folder, so the linker is given a folder with a link to it. Nothing in vLLM or FlashInfer is changed."""
    d = "/tmp/ivl/libcuda"
    if not os.path.exists(f"{d}/libcuda.so"):
        code = "import ctypes; ctypes.CDLL('libcuda.so.1'); print([x.split()[-1] for x in open('/proc/self/maps') if 'libcuda.so' in x][0])"
        real = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.strip()
        os.makedirs(d, exist_ok=True)
        os.symlink(real, f"{d}/libcuda.so")
        print("libcuda", real, flush=True)
    return d


class Worker:
    """A process that answers one JSON line per question. A silent one is killed after a time limit, so nothing can block a session."""

    def __init__(self, cmd, env, log, start_limit=600):
        self.log = open(log, "w")
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log, text=True, env=env, start_new_session=True)
        self.q = queue.Queue()
        threading.Thread(target=self.pump, daemon=True).start()
        self.ready = self.read(start_limit)

    def pump(self):
        for line in self.p.stdout:
            if line.startswith("@@"):
                self.q.put(json.loads(line[2:]))
            else:
                self.log.write(line)
                self.log.flush()
        self.q.put(None)

    def kill(self):
        try:
            os.killpg(self.p.pid, signal.SIGKILL)       # vLLM's engine runs in a child process
        except ProcessLookupError:
            pass

    def read(self, limit):
        try:
            r = self.q.get(timeout=limit)
        except queue.Empty:
            self.kill()
            raise RuntimeError(f"no answer within {limit} s")
        if r is None:
            self.kill()
            raise RuntimeError(f"worker ended with exit code {self.p.wait()}")
        return r

    def ask(self, limit=600, **q):
        self.p.stdin.write(json.dumps(q) + "\n"); self.p.stdin.flush()
        return self.read(limit)

    def quit(self):
        try:
            self.p.stdin.write('{"cmd": "quit"}\n'); self.p.stdin.flush()
            self.p.wait(30)
        except Exception:
            pass
        self.kill()
        time.sleep(3)


def vllm_worker(ver, variant, dev, log, profile=False):
    py = venv(ver)
    if not py:
        raise RuntimeError("installation failed")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(dev), HF_HUB_OFFLINE="1", VLLM_NO_USAGE_STATS="1", TOKENIZERS_PARALLELISM="false")
    env.pop("PYTHONPATH", None)
    env["LIBRARY_PATH"] = libcuda() + ":" + env.get("LIBRARY_PATH", "")
    variant = dict(variant)
    if variant.get("cuda_home"):            # the toolkit FlashInfer compiles its kernels with
        env["CUDA_HOME"] = variant.pop("cuda_home")
        env["PATH"] = env["CUDA_HOME"] + "/bin:" + env["PATH"]
    if not os.path.exists("/tmp/prompts.npy"):
        from speed import speed_prompts
        import glob
        f = [g for d in ("/kaggle/input", "/tmp/exp", OUT) for g in glob.glob(f"{d}/**/tokens.npz", recursive=True)]
        np.save("/tmp/prompts.npy", speed_prompts(np.load(f[0])["prompts"]))
    cfg = {"model": HF, "prompts": "/tmp/prompts.npy", **variant}
    if profile:
        cfg["profile_dir"] = f"/tmp/prof_{dev}"
        os.makedirs(cfg["profile_dir"], exist_ok=True)
    return Worker([py, "-u", f"{HERE}/serve_vllm.py", json.dumps(cfg)], env, log)


def med(r):
    P, J = float(np.median(r["P"])), float(np.median(r["J"]))
    return {"P": P, "D": J - P, "J": J}


def main():
    a = json.loads(sys.argv[1])
    checkpoint()
    dst = f"{OUT}/vllm_choice.json"
    res = json.load(open(dst)) if os.path.exists(dst) else []
    for ver, variants in a["versions"]:
        for v in variants:
            if any(r["version"] == ver and r["variant"] == v for r in res):
                continue
            r = {"version": ver, "variant": v}
            log = f"{OUT}/vllm_{ver}_{len(res)}.log"
            t = time.time()
            try:
                w = vllm_worker(ver, v, a.get("dev", 0), log)
                r |= {"ready": w.ready, "startup_s": time.time() - t}
                b = w.ask(cmd="block", n=a.get("n", 3))
                r |= b | med(b)
                r["generated"] = w.ask(cmd="tokens")["generated"]
                w.quit()
            except Exception as e:
                r["error"] = repr(e)
                print(subprocess.run(f"grep -v '^$' {log} | tail -40", shell=True, capture_output=True, text=True).stdout[-3500:])
            res.append(r)
            json.dump(res, open(dst, "w"))
            print(ver, json.dumps(v), {k: round(r[k], 4) for k in "PDJ"} if "J" in r else r.get("error"), flush=True)
            subprocess.run(f"grep -i 'attention backend\\|using .* backend\\|falling back\\|graph captur\\|async' {log} | tail -8 | cut -c1-250", shell=True)
    ok = [r for r in res if "J" in r]
    if not ok:
        raise SystemExit("no vLLM variant ran")
    best = min(ok, key=lambda r: r["J"])
    refs = json.load(open(os.path.join(HERE, "..", "results", "gpu", "refs.json")))["speed"]
    for r in ok:                    # is it the same model? the float and the integer version agree on most first tokens
        r["first_token_agrees"] = sum(g[0] == q["generated"][0] for g, q in zip(r["generated"], refs))
    print("fastest whole job:", best["version"], json.dumps(best["variant"]), {k: round(best[k], 4) for k in "PDJ"}, "first tokens equal to the integer model's:", [r["first_token_agrees"] for r in ok], flush=True)
    if a.get("busy", True) and "busy" not in best:
        try:
            w = vllm_worker(best["version"], best["variant"], a.get("dev", 0), f"{OUT}/vllm_busy.log", profile=True)
            best["busy"] = w.ask(cmd="busy", wait=8)
            w.quit()
        except Exception as e:
            best["busy_error"] = repr(e)
        print("GPU-busy", json.dumps(best.get("busy", best.get("busy_error"))), flush=True)
    json.dump(res, open(dst, "w"))


if __name__ == "__main__":
    main()
