"""Random-weight models of the same family at any size, made with the prototype's exporter unchanged: tests, scaling fits.

usage: random_model.py NAME V D I L NH KV OUTDIR [w4]"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "third_party", "intllm-verify", "tools"))
import export_model as X  # noqa: E402


def make(name, V, D, I, L, NH, KV, out, w4=False, npos=512):
    w = X.TinyWeights(seed=11, V=V, D=D, I=I, L=L, NH=NH, KV=KV)
    hb = 512
    while I % hb:
        hb //= 2
    cal = np.random.default_rng(5).integers(3, V, size=(8, 64))
    cal[:, 0] = 1
    wr = X.RotatedWeights(w, had_block=hb, seed=0, fold=True, res_rot=True, block_had=True)
    os.makedirs(out, exist_ok=True)
    cb = X.calibrate(wr, cal)
    meta = {"profile": name, "source": "random weights, seed 11"}
    X.export(X.StaticIntModel(wr, X.recipe("C_pt_rms"), cb, npos), os.path.join(out, name + ".imodel"), dict(meta, recipe="C_pt_rms"))
    if w4:
        X.export(X.StaticIntModel(wr, X.recipe("C_pt_rms_w4", wbits=4), cb, npos), os.path.join(out, name + "_w4.imodel"), dict(meta, recipe="C_pt_rms with 4-bit weights"))
    return os.path.join(out, name + ".imodel")


if __name__ == "__main__":
    make(sys.argv[1], *map(int, sys.argv[2:8]), sys.argv[8], "w4" in sys.argv[9:])
