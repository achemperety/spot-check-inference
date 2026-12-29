#!/usr/bin/env python3
"""Build an integer model with the vendored qfid harness and export it as a flat `.imodel` file.

Two profiles:
  --profile real  --model-dir DIR   TinyLlama-1.1B (model.safetensors, config.json, tokenizer.json), recipe C_pt_rms
  --profile tiny                    random weights, 2 layers, width 256, same recipe (no download)

Besides the model it can dump what the harness simulator computes on a few sequences (`--ref`), which is the
ground truth the C engine is compared with (metric F1).
"""
import argparse
import hashlib
import json
import os
import struct
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "third_party", "integer-llm-fidelity"))
from qfid.io import SafeTensors, load_config  # noqa: E402
from qfid.llama import FloatWeights  # noqa: E402
from qfid.run import calibrate  # noqa: E402
from qfid.static_int import RotatedWeights, StaticIntModel, StaticRecipe  # noqa: E402

W_KEYS = ("wq", "wk", "wv", "wo", "wg", "wu", "wd")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


class TinyWeights:
    """Random float weights with the attributes of qfid.llama.FloatWeights."""

    def __init__(self, seed=11, V=1000, D=256, I=704, L=2, NH=4, KV=2):
        rng = np.random.default_rng(seed)
        hd = D // NH
        self.cfg = {"hidden": D, "inter": I, "layers": L, "heads": NH, "kv_heads": KV, "vocab": V, "eps": 1e-5,
                    "theta": 10000.0, "tied": False, "bos": 1, "eos": 2, "head_dim": hd}
        m = lambda *s: (0.08 * rng.standard_normal(s)).astype(np.float32)  # noqa: E731
        g = lambda n: (1.0 + 0.3 * rng.standard_normal(n)).astype(np.float32)  # noqa: E731
        self.embed = m(V, D)
        self.embed[1, :4] *= 40.0
        self.norm = g(D)
        self.lm_head = m(V, D)
        self.layers = [{"wq": m(D, D), "wk": m(KV * hd, D), "wv": m(KV * hd, D), "wo": m(D, D), "wg": m(I, D),
                        "wu": m(I, D), "wd": m(D, I), "n1": g(D), "n2": g(D)} for _ in range(L)]


def recipe(name, wbits=None):
    kw = {}
    if wbits:
        kw["w_bits"] = {k: wbits for k in ("wq", "wk", "wv", "wo", "wg", "wu", "wd", "lm")}
    return StaticRecipe(name, rotate=True, act_scale="per_token", rms_shift="per_token", **kw)


def export(m, path, meta):
    """Write StaticIntModel `m` (recipe: fold + rotations, per-token exponents) to `path`."""
    c, r = m.c, m.r
    assert r.fold and r.act_scale == "per_token" and r.rms_shift == "per_token" and r.norm_in_bits is None
    assert not r.bos_kv_const
    L, d, f, H, KV, hd, V = c["layers"], c["hidden"], c["inter"], c["heads"], c["kv_heads"], c["head_dim"], c["vocab"]
    lhd = int(round(np.log2(hd) / 2))
    if 2 ** (2 * lhd) != hd:
        raise ValueError(f"the recipe scales scores by the root of the head size, which must be a power of two: heads of {hd} values")
    tens, lay = [], []

    def add(name, a, dt):
        a = np.ascontiguousarray(a)
        b = a.astype(dt)
        if not np.array_equal(b.astype(np.int64), a.astype(np.int64)):
            raise ValueError(f"tensor {name}: a value does not fit its type")
        tens.append((name, b))

    add("E", m.E, np.int32)
    add("lm", m.lm, np.int16)
    add("c_lm", m.e_lm - m.e_lm.min(), np.int32)
    add("cos", m.cos_q, np.int16)
    add("sin", m.sin_q, np.int16)
    add("exp_tab", m.exp_tab, np.int16)
    e_x = m.e_emb
    gq = np.arange(-(1 << (r.act_bits - 1)), 1 << (r.act_bits - 1), dtype=np.int64)
    for l, q in enumerate(m.L):
        E = lambda nm: int(m.e[(nm, l)])  # noqa: E731
        for k in W_KEYS:
            add(f"{k}.{l}", q[k], np.int16)
        add(f"c_q.{l}", E("q") - q["e_wq"], np.int32)
        add(f"c_k.{l}", E("k") - q["e_wk"], np.int32)
        add(f"c_v.{l}", E("v") - q["e_wv"], np.int32)
        add(f"c_g.{l}", E("gate") - q["e_wg"], np.int32)
        add(f"c_u.{l}", E("up") - q["e_wu"], np.int32)
        add(f"c_o.{l}", E("add1") - (E("v") - r.prob_bits) - q["e_wo"], np.int32)
        add(f"c_d.{l}", E("add2") - (E("silu") + E("up")) - q["e_wd"], np.int32)
        gv = gq * 2.0 ** E("gate")      # the harness's own expression, evaluated on every possible input
        sil = np.clip(np.rint((gv / (1.0 + np.exp(-gv))) / 2.0 ** E("silu")).astype(np.int64),
                      -(1 << (r.act_bits - 1)), (1 << (r.act_bits - 1)) - 1)
        add(f"silu.{l}", sil, np.int16)
        lay.append({"sh_a1": E("add1") - int(e_x), "sh_a2": E("add2") - E("add1"),
                    "sh_rq": E("rope_q") - (E("q") + m.e_cs), "sh_rk": E("rope_k") - (E("k") + m.e_cs),
                    "sh_idx": -(E("rope_q") + E("rope_k") - lhd + r.exp_frac_bits),
                    "E": {nm: E(nm) for nm in ("q", "k", "v", "rope_q", "rope_k", "add1", "add2", "gate", "up", "silu")}})
        e_x = E("add2")
    hdr = {"format": "imodel-1", "meta": meta,
           "cfg": {"L": L, "d": d, "f": f, "H": H, "KV": KV, "hd": hd, "V": V, "N": int(m.N), "had_block": int(m.w.had_block)},
           "bits": {"act": r.act_bits, "resid": r.resid_bits, "qk": r.qk_bits, "prob": r.prob_bits,
                    "exp_index": r.exp_index_bits, "norm_trunc": r.norm_trunc_bits, "rsqrt": r.rsqrt_bits,
                    "w": r.w_bits},
           "e_emb": int(m.e_emb), "layers": lay, "tensors": {}}
    off = 0
    for name, b in tens:
        hdr["tensors"][name] = {"dtype": str(b.dtype), "shape": list(b.shape), "offset": off}
        off += (b.nbytes + 127) // 128 * 128
    hj = json.dumps(hdr).encode()
    pre = 16 + len(hj)
    pad = (-pre) % 4096
    with open(path, "wb") as fh:
        fh.write(b"IMODEL1\0" + struct.pack("<Q", len(hj) + pad) + hj + b" " * pad)
        for name, b in tens:
            fh.write(b.tobytes())
            fh.write(b"\0" * ((-b.nbytes) % 128))
    log(f"wrote {path}: {os.path.getsize(path) / 1e6:.1f} MB, {len(tens)} tensors")


def sim_trace(m, tokens):
    """Run the harness simulator on tokens [nb, T]; return the integer tensors the protocol commits and the logits."""
    c = m.c
    L, KV, H, hd = c["layers"], c["kv_heads"], c["heads"], c["head_dim"]
    X, O, SO, EXT = {}, {}, {}, {}
    o_ra, o_rq = m._residual_add, m._rq_token

    def ra(x, e_x, acc, e_acc, e_new, tag, layer, kind):
        out = o_ra(x, e_x, acc, e_acc, e_new, tag, layer, kind)
        if tag.startswith("add2."):
            X[layer] = np.array(out)
        return out

    def rq(v, e_in, bits, tag):
        out, e = o_rq(v, e_in, bits, tag)
        if tag.startswith("av."):
            l = int(tag[3:])
            O[l] = np.array(out)
            SO[l] = np.asarray(e - np.asarray(e_in))[..., 0]
            g = v.reshape(v.shape[0], v.shape[1], KV, (H // KV) * hd)
            EXT[l] = np.stack([g.max(-1), g.min(-1)], -1)        # [nb, T, KV, 2]
        return out, e

    m._residual_add, m._rq_token = ra, rq
    try:
        cache = m.new_cache(tokens.shape[0])
        logits = m.forward(tokens, cache)
    finally:
        m._residual_add, m._rq_token = o_ra, o_rq
    return {"X": np.stack([X[l] for l in range(L)], 1).astype(np.int32),            # [nb, L, T, d]
            "O": np.stack([O[l] for l in range(L)], 1).astype(np.int16),
            "SO": np.stack([SO[l] for l in range(L)], 1).astype(np.int32),          # [nb, L, T]
            "EXT": np.stack([EXT[l] for l in range(L)], 1).astype(np.int32),        # [nb, L, T, KV, 2]
            "K": np.stack([cache["k"][l] for l in range(L)], 1).astype(np.int16),   # [nb, L, KV, T, hd]
            "V": np.stack([cache["v"][l] for l in range(L)], 1).astype(np.int16),
            "logits": logits}


def sim_greedy(m, prompt, n_new):
    cache = m.new_cache(1)
    lg = m.forward(prompt[None], cache)
    nxt = int(np.argmax(lg[0, -1]))
    out = [nxt]
    for _ in range(n_new - 1):
        lg = m.forward(np.array([[nxt]]), cache)
        nxt = int(np.argmax(lg[0, -1]))
        out.append(nxt)
    return np.array(out, dtype=np.int64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", choices=("real", "tiny"), required=True)
    ap.add_argument("--model-dir")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--npos", type=int, default=512)
    ap.add_argument("--ref", type=int, default=0, help="dump simulator reference tensors for this many sequences")
    ap.add_argument("--ref-len", type=int, default=256)
    ap.add_argument("--ref-greedy", type=int, default=2)
    ap.add_argument("--w4", action="store_true", help="also export the same model with 4-bit weights (attack A2/A3)")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    N = a.npos
    if a.profile == "tiny":
        w = TinyWeights()
        cfg = w.cfg
        rng = np.random.default_rng(5)
        cal = rng.integers(3, cfg["vocab"], size=(8, 64))
        cal[:, 0] = cfg["bos"]
        seqs = rng.integers(3, cfg["vocab"], size=(max(a.ref, 4), a.ref_len))
        seqs[:, 0] = cfg["bos"]
        meta = {"profile": "tiny", "source": "random weights, seed 11", "recipe": "C_pt_rms"}
        name = "tiny"
    else:
        from tokenizers import Tokenizer
        from qfid.prompts import tokenise
        mp = os.path.join(a.model_dir, "model.safetensors")
        h = hashlib.sha256()
        with open(mp, "rb") as fh:
            for blk in iter(lambda: fh.read(1 << 24), b""):
                h.update(blk)
        cfg = load_config(os.path.join(a.model_dir, "config.json"))
        tok = Tokenizer.from_file(os.path.join(a.model_dir, "tokenizer.json"))
        tp = os.path.join(HERE, "..", "third_party", "integer-llm-fidelity")
        doc = json.load(open(os.path.join(tp, "prompts_e1.json")))
        prompts, domains, cal = tokenise(doc, tok, cfg["bos"])
        ref = json.load(open(os.path.join(tp, "reference_tokens.json")))
        if hashlib.sha256(prompts.tobytes()).hexdigest() != ref["token_ids_sha256"]:
            raise ValueError("this tokenizer gives other token ids for the prompts than the reference has")
        gen_ref = np.array(ref["gen_ref"], dtype=np.int64)
        seqs = np.concatenate([prompts, gen_ref], axis=1)
        np.savez_compressed(os.path.join(a.out_dir, "tokens.npz"), prompts=prompts, gen_ref=gen_ref,
                            domains=np.array(domains))
        w = FloatWeights(SafeTensors(mp), cfg)
        meta = {"profile": "real", "source": "TinyLlama/TinyLlama-1.1B-Chat-v1.0", "model_sha256": h.hexdigest(),
                "recipe": "C_pt_rms", "harness": "integer-llm-fidelity@ba71df9 e1c-harness"}
        name = "tinyllama"
        log("float weights loaded, model sha256", h.hexdigest())
    t0 = time.time()
    wr = RotatedWeights(w, had_block=512, seed=0, fold=True, res_rot=True, block_had=True)
    del w
    log(f"rotated weights in {time.time() - t0:.1f} s")
    calib = calibrate(wr, cal)
    log("calibrated")
    m = StaticIntModel(wr, recipe("C_pt_rms"), calib, N)
    export(m, os.path.join(a.out_dir, f"{name}.imodel"), meta)
    if a.ref:
        t0 = time.time()
        out = {"tokens": seqs[:a.ref, :a.ref_len]}
        tr = sim_trace(m, seqs[:a.ref, :a.ref_len])
        lg = tr.pop("logits")
        out.update(tr)
        out["argmax"] = np.argmax(lg, axis=-1)
        out["logits0"] = lg[0]                                   # full aligned logits of sequence 0
        out["logits_sha256"] = np.array([hashlib.sha256(np.ascontiguousarray(lg[i]).astype("<i8").tobytes()).hexdigest()
                                         for i in range(lg.shape[0])])
        log(f"simulator forward on {out['tokens'].shape} in {time.time() - t0:.1f} s")
        if a.ref_greedy:
            t0 = time.time()
            P = 96 if a.profile == "real" else 16
            out["greedy_prompts"] = seqs[:a.ref_greedy, :P]
            out["greedy"] = np.stack([sim_greedy(m, seqs[i, :P], 32) for i in range(a.ref_greedy)])
            log(f"simulator greedy decoding in {time.time() - t0:.1f} s")
        out["sat"] = np.array(json.dumps(m.sat))
        np.savez(os.path.join(a.out_dir, f"{name}_simref.npz"), **out)
        log("reference dump written")
    if a.w4:
        del m
        m4 = StaticIntModel(wr, recipe("C_pt_rms_w4", wbits=4), calib, N)
        export(m4, os.path.join(a.out_dir, f"{name}_w4.imodel"), dict(meta, recipe="C_pt_rms with 4-bit weights"))
    log("done")


if __name__ == "__main__":
    main()
