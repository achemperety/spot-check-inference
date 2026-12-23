"""Do the tests notice wrong bounds? Each entry spoils one line of ivg.cu that keeps the FP32 sums exact; the emulator is built from the
spoiled copy and test_kernels.py runs on it. A mutant that passes is a gap in the tests. No GPU.
`python gpu/mutants.py [--wide data/real/tinyllama.imodel] [NAME ...]`. WIDE needs matrices with more columns than the tiny model has."""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MUTANTS = {
    "none": ("", ""),
    "a row's bound 2.8 times too generous": ("floor(281474976710656.0 / (r * r)", "floor(8 * 281474976710656.0 / (r * r)"),
    "interval for all rows doubled": ("if (ok) A.fl = 1 << j;", "if (ok) A.fl = 2 << j;"),
    "interval of a warp four times too long": ("return 1 << red_max(e <= lim ? j : 0);", "return 4 << red_max(e <= lim ? j : 0);"),
    "norm of the tokens too small": ("return red_max(e);\n}", "return red_max(e) / 64;\n}"),
    "norm of the weights too small": ("q4[m >> 4] = std::max(q4[m >> 4], (int)q);", "q4[m >> 4] = std::max(q4[m >> 4], (int)(q / 64));"),
    "watched sums: no margin for the next window": ("o.most = 16777216.0f - b;", "o.most = 16777216.0f;"),
    "watched sums: window grows faster than its bound": ("{ o.step *= 2; b *= 2.0f; }", "{ o.step *= 8; b *= 2.0f; }"),
    "watched sums: nobody watches": ("if (!__any_sync(0xffffffffu, m > o.most)) return true;", "return true;"),
    "watched sums: full list ignored": ("return *o.count <= LIST;", "return true;"),
    "watched sums: list not added": ("if (n) {\n                    for (int k = lane;", "if (0) {\n                    for (int k = lane;"),
}
WIDE = ("watched sums: window grows faster than its bound",)
VARIANTS = [[1, 1, 2, 4, 1, 1, 3], [1, 2, 2, 1, 1, 2, 3], [1, 2, 4, 4, 2, 1, 0], [1, 4, 4, 4, 2, 1, 5], [1, 4, 4, 2, 2, 1, 5]]   # interval for all rows; interval per warp; watched sums


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wide")
    ap.add_argument("names", nargs="*")
    a = ap.parse_args()
    src = open(f"{HERE}/ivg.cu").read()
    bad = 0
    for name, (old, new) in MUTANTS.items():
        if a.names and name not in a.names:
            continue
        if name in WIDE and not a.wide:
            print(f"not run {name}: needs --wide", flush=True)
            continue
        what = ["--model", a.wide, "--kinds", "[3]", "--only", "gemm", "--variants", json.dumps(VARIANTS[3:4])] if name in WIDE else \
            ["--model", f"{ROOT}/data/tiny/tiny.imodel", "--only", "gemm,nearly", "--variants", json.dumps(VARIANTS)]
        if old and src.count(old) != 1:
            raise SystemExit(f"{name}: the line to spoil occurs {src.count(old)} times")
        with tempfile.TemporaryDirectory() as d:
            for f in os.listdir(HERE):
                if f.endswith(".h"):
                    shutil.copy(f"{HERE}/{f}", d)
            open(f"{d}/ivg.cu", "w").write(src.replace(old, new) if old else src)
            subprocess.run(["g++", "-std=c++17", "-O2", "-march=native", "-fopenmp", "-fPIC", "-shared", "-DEMU", "-w", "-x", "c++", f"{d}/ivg.cu", "-o", f"{d}/m.so"], check=True)
            r = subprocess.run([sys.executable, f"{HERE}/test_kernels.py", "--lib", f"{d}/m.so", "--maxrows", "128", "--pairs", "[]", *what, "--out", f"{d}/r.json"],
                               capture_output=True, text=True)
            stop = [q for q in r.stderr.splitlines() if q.startswith("emulator:")]
            diff = json.load(open(f"{d}/r.json"))["differing"] if os.path.exists(f"{d}/r.json") else None
        ok = (r.returncode == 0) == (name == "none")
        bad += not ok
        print(f"{'ok ' if ok else 'GAP'} {name}: {stop[0] if stop else f'{diff} integers differ' if diff is not None else 'stopped: ' + r.stderr.strip()[-200:]}", flush=True)
    sys.exit(bad > 0)


main()
