"""Runs inside a (private) Kaggle session. argv[1]: JSON {"steps": [...], "args": {...}}. Every step writes its result to
/kaggle/working at once and is skipped if a result with that name was shipped along, so an interrupted session can be resumed."""
import base64
import glob
import json
import lzma
import os
import platform
import re
import shutil
import subprocess
import sys
import time

T0 = time.time()
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = "/kaggle/working"
TMP = "/tmp/ivl"
LIB, MODEL = f"{TMP}/libivg_cuda.so", f"{TMP}/tinyllama.imodel"
IMODEL_SHA = "afa033675958398fe4c7118baba9119f8fa4539dc0e49956317d3b5a20a8636a"    # the file the golden roots were made with
NV = "nvidia-smi --query-gpu=index,name,uuid,driver_version,clocks.sm,clocks.mem,clocks.max.sm,power.draw,power.limit,temperature.gpu,memory.used,memory.total,ecc.mode.current --format=csv"


def say(*a):
    print(f"[{time.time() - T0:7.1f} s]", *a, flush=True)


def sh(cmd, timeout=None, check=False, env=None, quiet=False):
    r = subprocess.run(cmd, shell=isinstance(cmd, str), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=timeout, env=env)
    if not quiet or r.returncode:
        print(r.stdout[-6000:], flush=True)
    if check and r.returncode:
        raise SystemExit(f"failed ({r.returncode}): {cmd}")
    return r.returncode, r.stdout


def find(name, must=True):
    g = [f for d in ("/kaggle/input", "/tmp/exp", OUT) for f in glob.glob(f"{d}/**/{name}", recursive=True)]
    if not g and not must:
        return None
    if not g:
        sh("find /kaggle/input -maxdepth 6 | head -50")
        raise SystemExit(f"{name} is not among the inputs")
    return g[0]


def parallel(cmds, names):
    """one process per GPU; prints their logs one after the other; returns the exit codes"""
    ps, th = [], str(max(1, (os.cpu_count() or 2) // len(cmds)))
    for c, n in zip(cmds, names):
        f = open(f"{OUT}/{n}.log", "w")
        ps.append((n, subprocess.Popen(c, stdout=f, stderr=subprocess.STDOUT, env=dict(os.environ, OPENBLAS_NUM_THREADS=th, OMP_NUM_THREADS=th)), f))
    rc = []
    for n, p, f in ps:
        rc.append(p.wait())
        f.close()
        say(f"--- {n}: exit code {rc[-1]}")
        print(open(f"{OUT}/{n}.log").read()[-9000:], flush=True)
    return rc


def gpus():
    return subprocess.run("nvidia-smi -L", shell=True, capture_output=True, text=True).stdout.count("GPU ")


def step_env(a):
    sh("cat /etc/os-release | head -2; ldd --version | head -1; nproc; lscpu | grep 'Model name'; free -g | head -2; df -h /tmp /kaggle/working; ls /kaggle/input /kaggle/input/*")
    print(sys.version, platform.platform())
    sh("which nvcc; nvcc --version | tail -2; gcc --version | head -1; pip list 2>/dev/null | grep -i '^torch\\|^vllm\\|^xformers\\|^transformers \\|^numpy \\|^triton'")
    sh(NV)


def step_build(a):
    if not os.path.exists(f"{TMP}/tk/bin/nvcc"):
        step_toolkit(a)
    for flags, out in [("", LIB)] + [(f, f"{TMP}/libivg_cuda_{n}.so") for n, f in a.get("builds", {}).items()]:
        sh(f"cd {ROOT}/gpu && {TMP}/tk/bin/nvcc -arch=sm_75 -O3 -std=c++17 --shared -Xcompiler -fPIC {flags} ivg.cu -o {out}", check=True)
    sh(f"cd {ROOT} && gcc -O3 -march=native -fopenmp -fPIC -shared -Wall -o engine/libivl.so engine/engine.c engine/keccak.c engine/commit.c", check=True)
    say("built", os.path.getsize(LIB))


def step_model(a):
    if not os.path.exists(MODEL):
        if find("tinyllama.pack", must=False):
            sh([sys.executable, f"{ROOT}/gpu/pack_model.py", "unpack", find("tinyllama.pack"), MODEL], check=True)
            say("model unpacked, SHA-256 equal to the local file")
        else:
            step_export(a, pack=False)
            os.symlink("/tmp/exp/tinyllama.imodel", MODEL)


def step_toolkit(a):
    """the compiler from NVIDIA's own archive, for sessions without the dataset"""
    base = "https://developer.download.nvidia.com/compute/cuda/redist/"
    os.makedirs(f"{TMP}/tk", exist_ok=True)
    J = json.loads(subprocess.run(["curl", "-sSf", "--retry", "5", base + "redistrib_12.5.1.json"], capture_output=True, text=True, check=True).stdout)
    import hashlib
    for n in ("cuda_nvcc", "cuda_cudart", "cuda_cccl"):
        e = J[n]["linux-x86_64"]
        f = f"{TMP}/{n}.txz"
        sh(["curl", "-sSf", "--retry", "5", "-o", f, base + e["relative_path"]], check=True, quiet=True)
        if hashlib.sha256(open(f, "rb").read()).hexdigest() != e["sha256"]:
            raise SystemExit(f"{n} is not the file that the list of the archive names")
        sh(["tar", "xJf", f, "-C", f"{TMP}/tk", "--strip-components=1"], check=True, quiet=True)
    if not os.path.exists(f"{TMP}/tk/lib64"):
        os.symlink("lib", f"{TMP}/tk/lib64")
    say("compiler ready")


def step_export(a, pack=True):
    """the integer model made again from the public checkpoint; kept only if it is bit for bit the local one"""
    import hashlib
    sys.path.insert(0, f"{ROOT}/gpu")
    from vllm_setup import HF, checkpoint
    checkpoint()
    say("checkpoint verified")
    sh(f"which uv || {sys.executable} -m pip -q install uv", quiet=True)
    sh("uv venv -q --python 3.13 /tmp/venv/export && uv pip install -q --python /tmp/venv/export/bin/python numpy==2.5.3 tokenizers==0.23.3", check=True)
    env = dict(os.environ, OPENBLAS_CORETYPE="Haswell", OPENBLAS_NUM_THREADS="1")
    env.pop("PYTHONPATH", None)
    sh(["/tmp/venv/export/bin/python", f"{ROOT}/tools/export_model.py", "--profile", "real", "--model-dir", HF, "--out-dir", "/tmp/exp"], check=True, env=env)
    h = hashlib.sha256()
    with open("/tmp/exp/tinyllama.imodel", "rb") as fh:
        while b := fh.read(1 << 24):
            h.update(b)
    ok = h.hexdigest() == IMODEL_SHA
    say("export", h.hexdigest(), "equal to the local file" if ok else "DIFFERS from the local file")
    json.dump({"sha256": h.hexdigest(), "equal": ok}, open(f"{OUT}/export.json", "w"))
    if not ok and not pack:
        raise SystemExit("the model made here is not the one the golden roots belong to")
    if ok and pack:
        sh([sys.executable, f"{ROOT}/gpu/pack_model.py", "pack", "/tmp/exp/tinyllama.imodel", f"{OUT}/tinyllama.pack"], check=True)
        shutil.copy("/tmp/exp/tokens.npz", OUT)


def step_venvs(a):
    """do the vLLM releases install here? (no GPU needed)"""
    sys.path.insert(0, f"{ROOT}/gpu")
    from vllm_setup import venv
    for v in a["venvs"]:
        t = time.time()
        py = venv(v)
        if py:
            sh([py, "-c", "import torch, sys; print(sys.version.split()[0], 'torch', torch.__version__, 'cuda', torch.version.cuda, torch.cuda.get_arch_list())"])
            sh(f"uv pip list --python {py} 2>/dev/null | grep -i '^vllm\\|^torch \\|xformers\\|flashinfer\\|^transformers \\|^numpy '; du -sh /tmp/venv/{v}")
        say(v, "seconds", round(time.time() - t))
        sh(f"rm -rf /tmp/venv/{v}")
    sh("df -h /tmp | tail -1")


def step_kernels(a):
    n = gpus()
    names = [f"kernels_gpu{d}" for d in range(n)]
    cmds = [[sys.executable, f"{ROOT}/gpu/test_kernels.py", "--lib", LIB, "--model", MODEL, "--dev", str(d), "--seed", str(11 + d), "--full",
             "--maxrows", "8192", "--out", f"{OUT}/{names[d]}.json"] + a.get("kernels", []) for d in range(n)]
    if any(parallel(cmds, names)):
        raise SystemExit("a kernel differs from the CPU reference: speed is not measured")


def step_roots(a, name="roots", more=()):
    n = gpus()
    names = [f"{name}_gpu{d}" for d in range(n)]
    cmds = [[sys.executable, f"{ROOT}/gpu/test_roots.py", "--lib", LIB, "--model", MODEL, "--tokens", find("tokens.npz"), "--dev", str(d),
             "--out", f"{OUT}/{names[d]}.json", *more] + a.get("roots", []) for d in range(n)]
    if any(parallel(cmds, names)):
        raise SystemExit("a root differs: speed is not measured")


def step_roots_int8(a):
    """the same roots once more with matrix products on the int8 tensor cores only"""
    step_roots(a, "roots_int8", ("--kernels", "int8_only"))


def step_speed(a):
    """args: speed = [[name, library ("" or the name of a build), [arguments of speed.py]], ...], run one after the other on GPU 0"""
    for name, lib, args in a["speed"]:
        rc = parallel([[sys.executable, "-u", f"{ROOT}/gpu/speed.py", "--lib", f"{TMP}/libivg_cuda_{lib}.so" if lib else LIB, "--model", MODEL, "--tokens", find("tokens.npz"),
                        "--dev", str(a.get("speed_gpu", 0)), "--out", f"{OUT}/speed_{name}.json"] + args], [f"speed_{name}"])
        if any(rc):
            raise SystemExit("speed run failed")


def step_ab(a):
    """versions of the engine in turns on GPU 0. args: ab = {"engines": [[name, commit shipped with build.py --old or "" for this one, kernel settings or "auto" (from
    tune.json; also possible for "large" alone), weight formats or 0], ...], "n", "rounds"}"""
    es = []
    for name, commit, cfg, formats in a["ab"]["engines"]:
        base, lib = f"{ROOT}/old/{commit}" if commit else ROOT, f"{TMP}/libivg_{commit}.so" if commit else LIB
        if commit:
            sh(f"cd {base}/gpu && {TMP}/tk/bin/nvcc -arch=sm_75 -O3 -std=c++17 --shared -Xcompiler -fPIC ivg.cu -o {lib} && cp {ROOT}/engine/libivl.so {base}/engine/", check=True, quiet=True)
        new = json.load(open(f"{OUT}/tune.json"))["set"] if os.path.exists(f"{OUT}/tune.json") else {}
        if cfg == "auto":
            cfg = new
        elif cfg.get("large") == "auto" and "large" in new:
            cfg["large"] = new["large"]
        es.append({"name": name, "commit": commit, "speed": f"{base}/gpu/speed.py", "lib": lib, "set": cfg} | ({"formats": formats} if formats else {}))
    q = {"engines": es, "model": MODEL, "tokens": find("tokens.npz"), "out": f"{OUT}/ab.json", "n": a["ab"].get("n", 3), "rounds": a["ab"].get("rounds", 6)}
    if subprocess.run([sys.executable, "-u", f"{ROOT}/gpu/ab.py", json.dumps(q)]).returncode:
        raise SystemExit("comparison failed")


def step_tune(a):
    rc = parallel([[sys.executable, "-u", f"{ROOT}/gpu/tune.py", "--lib", LIB, "--model", MODEL, "--tokens", find("tokens.npz"), "--dev", "0", "--out", f"{OUT}/tune.json"] + a.get("tune", [])], ["tune"])
    if any(rc):
        raise SystemExit("tuning failed")


def step_limits(a):
    """what the card can sustain (gpu/limits.cu)"""
    sh(f"{TMP}/tk/bin/nvcc -arch=sm_75 -O3 -std=c++17 {ROOT}/gpu/limits.cu -o {TMP}/limits", check=True, quiet=True)
    for d in a.get("limits", [0]):
        r = subprocess.run([f"{TMP}/limits", str(d)], capture_output=True, text=True)
        print(r.stdout, r.stderr[-500:], flush=True)
        open(f"{OUT}/limits_gpu{d}.json", "w").write(r.stdout)


def step_blas(a):
    sh([sys.executable, f"{ROOT}/gpu/blas_rates.py", "--out", f"{OUT}/blas_rates.json"])         # reference only: a failure stops nothing


def step_cpuhash(a):
    sh([sys.executable, f"{ROOT}/gpu/cpu_hash.py", MODEL, f"{OUT}/cpu_hash.json"])


def step_vllm(a):
    if subprocess.run([sys.executable, "-u", f"{ROOT}/gpu/vllm_setup.py", json.dumps(a.get("vllm", {}))]).returncode:
        raise SystemExit("vllm step failed")


def step_final(a):
    if subprocess.run([sys.executable, "-u", f"{ROOT}/gpu/final.py", json.dumps(a.get("final", {}) | {"lib": LIB, "model": MODEL, "tokens": find("tokens.npz")})]).returncode:
        raise SystemExit("final step failed")


def step_harness(a):
    """does the set-up of the final run slow vLLM down?"""
    if subprocess.run([sys.executable, "-u", f"{ROOT}/gpu/harness.py", json.dumps(a.get("harness", {}) | {"lib": LIB, "model": MODEL, "tokens": find("tokens.npz")})]).returncode:
        raise SystemExit("harness step failed")


def main():
    job = json.loads(sys.argv[1])
    os.makedirs(TMP, exist_ok=True)
    for f in glob.glob(f"{ROOT}/gpu/kaggle/resume/*"):
        shutil.copy(f, OUT)
    say("steps", job["steps"])
    seen = {}

    def ship():
        """result files go into the log as well (compressed, one line each): the log can be read while the session runs"""
        for f in sorted(glob.glob(f"{OUT}/*.json")):
            b = open(f, "rb").read()
            if seen.get(f) != b and len(b) < 3_000_000:
                seen[f] = b
                print(f"@@FILE {os.path.basename(f)} {base64.b64encode(lzma.compress(b)).decode()}", flush=True)
    try:
        for s in job["steps"]:
            say("=====", s)
            globals()["step_" + s](job.get("args", {}))
            ship()
    finally:
        ship()
    say("done")


main()
