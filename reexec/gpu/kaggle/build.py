"""Makes the folder for `kaggle kernels push`: one script that carries the needed part of the repository inside it.
  python gpu/kaggle/build.py DIR SLUG 2_first_gpu.json --user KAGGLE_USER [--gpu] [--internet] [--export] [--no-dataset] [--kernel-source SLUG ...]"""
import argparse
import base64
import io
import json
import os
import subprocess
import tarfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
FILES = ["engine", "py/ivl", "gpu", "results/golden_roots.json", "results/gpu/refs.json"]
RUN = '''"""Private working kernel of intllm-verify. The code below is an archive of the repository at commit {head}."""
import base64, io, os, subprocess, sys, tarfile
CODE = """{code}"""
JOB = {job!r}
os.makedirs("/tmp/ivl/src", exist_ok=True)
tarfile.open(fileobj=io.BytesIO(base64.b64decode(CODE)), mode="r:xz").extractall("/tmp/ivl/src")
sys.exit(subprocess.call([sys.executable, "-u", "/tmp/ivl/src/gpu/kaggle/job.py", JOB]))
'''


def keep(t):
    b = os.path.basename(t.name)
    return None if b == "__pycache__" or b.endswith((".so", ".pyc", ".log")) else t


ap = argparse.ArgumentParser()
ap.add_argument("dir"); ap.add_argument("slug"); ap.add_argument("job", help="JSON, or the name of a file in kaggle/jobs")
ap.add_argument("--user", required=True, help="Kaggle account that owns the kernel")
ap.add_argument("--gpu", action="store_true"); ap.add_argument("--internet", action="store_true")
ap.add_argument("--export", action="store_true", help="ship the exporter as well"); ap.add_argument("--no-dataset", action="store_true"); ap.add_argument("--kernel-source", nargs="*", default=[])
ap.add_argument("--old", nargs="*", default=[], help="commits whose engines are shipped along in old/COMMIT/, to be measured in the same session (step \"ab\")")
a = ap.parse_args()
if not a.job.lstrip().startswith("{"):
    a.job = open(os.path.join(ROOT, "gpu", "kaggle", "jobs", a.job)).read()
a.job = json.dumps(json.loads(a.job))
buf = io.BytesIO()
with tarfile.open(fileobj=buf, mode="w:xz", preset=9) as t:
    for f in FILES + (["third_party", "tools/export_model.py"] if a.export else []):
        t.add(os.path.join(ROOT, f), f, filter=keep)
    for old in a.old:
        have = subprocess.run(["git", "-C", ROOT, "ls-tree", "-r", "--name-only", old], capture_output=True, text=True, check=True).stdout.split()
        want = [f for f in ("gpu/ivg.cu", "gpu/ivg.py", "gpu/speed.py", "gpu/settings.json", "results/gpu/refs.json") if f in have]
        with tarfile.open(fileobj=io.BytesIO(subprocess.run(["git", "-C", ROOT, "archive", old, *want, "py/ivl", "engine"], capture_output=True, check=True).stdout)) as o:
            for m in o.getmembers():
                m2 = tarfile.TarInfo(f"old/{old}/{m.name}")
                m2.size, m2.type, m2.mode = m.size, m.type, m.mode
                t.addfile(m2, o.extractfile(m) if m.isfile() else None)
code = base64.b64encode(buf.getvalue()).decode()
code = "\n".join(code[i:i + 4000] for i in range(0, len(code), 4000))
head = subprocess.run(["git", "-C", ROOT, "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
dirty = subprocess.run(["git", "-C", ROOT, "status", "--short", "gpu", "engine", "py"], capture_output=True, text=True).stdout.strip()
os.makedirs(a.dir, exist_ok=True)
with open(os.path.join(a.dir, "run.py"), "w") as fh:
    fh.write(RUN.format(head=head + (" plus uncommitted changes" if dirty else ""), code=code, job=a.job))
meta = {"id": f"{a.user}/{a.slug}", "title": a.slug.replace("-", " "), "code_file": "run.py", "language": "python", "kernel_type": "script", "is_private": True,
        "enable_gpu": a.gpu, "enable_tpu": False, "enable_internet": a.internet, "dataset_sources": [] if a.no_dataset else [f"{a.user}/intllm-verify-model"], "competition_sources": [],
        "kernel_sources": [f"{a.user}/{k}" for k in a.kernel_source], "model_sources": []}
if a.gpu:
    meta["machine_shape"] = "NvidiaTeslaT4"
with open(os.path.join(a.dir, "kernel-metadata.json"), "w") as fh:
    json.dump(meta, fh, indent=1)
print(a.slug, "commit", head, "dirty" if dirty else "clean", "script", os.path.getsize(os.path.join(a.dir, "run.py")), "bytes, private", meta["is_private"])
