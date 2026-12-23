"""Fidelity bound of the real model (PROTOCOL.md 7.3): the circuit computes over the field and equals the integer engine when every
accumulator stays below p/2. Inputs of every matrix product are 10-bit (|h| <= 512), so a row's worst case is 512 times its L1 norm,
for any input. Logits carry the row exponent 2^c_lm and must stay below p/4 so that differences of two represent the integer difference."""
import numpy as np
from common import model, save

P = 2**31 - 2**24 + 1
m = model(fast=False)
L = m.L
out = {}
for nm in ("wq", "wk", "wv", "wg", "wu", "wo", "wd"):
    worst = max(int(np.abs(m.t[f"{nm}.{l}"].astype(np.int64)).sum(1).max()) for l in range(L))
    out[nm] = dict(max_row_l1=worst, worst_acc_log2=float(np.log2(512 * worst)))
lm = np.abs(m.t["lm"].astype(np.int64)).sum(1) << m.t["c_lm"].astype(np.int64)
out["lm"] = dict(max_row_l1_scaled=int(lm.max()), worst_logit_log2=float(np.log2(512 * int(lm.max()))))
out["limits_log2"] = dict(half_p=float(np.log2(P / 2)), quarter_p=float(np.log2(P / 4)))
ok_acc = all(v["worst_acc_log2"] < np.log2(P / 2) for k, v in out.items() if k.startswith("w"))
ok_lm = out["lm"]["worst_logit_log2"] < np.log2(P / 4)
out["verdict"] = dict(accumulators_below_half_p_for_every_input=bool(ok_acc), logits_below_quarter_p_for_every_input=bool(ok_lm))
for k, v in out.items():
    print(k, v)
save("weight_audit", out)
