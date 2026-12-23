"""Extrapolation of the final design (v2) to larger Llama-type shapes. Every output is a HYPOTHESIS: sizes follow from the
layout and are exact for a model that uses this recipe's bit widths; coded widths, times and gas are scaled from TinyLlama."""
import json, math, os
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
R = lambda n: json.load(open(os.path.join(ROOT, "results", "final", n + ".json")))  # noqa: E731
U, C, I = R("units"), R("chain"), R("iterations")
SHAPES = {  # L, d, f, heads, kv heads, head dim (Qwen2.5 shapes from config.json of Qwen/Qwen2.5-7B-, 32B- and 72B-Instruct on Hugging Face; TinyLlama as the check)
    "TinyLlama-1.1B": (22, 2048, 5632, 32, 4, 64), "7B": (28, 3584, 18944, 28, 4, 128), "32B": (64, 5120, 27648, 40, 8, 128), "70B class (72B)": (80, 8192, 29568, 64, 8, 128)}
lg = lambda n: math.ceil(math.log2(n) - 1e-12)  # noqa: E731
perms = lambda n: n // 136 + 1  # noqa: E731
paths = lambda L, T: (L + 1) * (3 * math.ceil(math.log(T, 4) - 1e-9) + 2) * 32  # noqa: E731
o_bits = (I["wire_bytes"]["128"]["column_rice"] - paths(22, 127)) * 8 / (22 * 2048)
key_bytes = U["v2"]["Ec2_fit"]["slope"] / 64            # wire bytes per key and head dimension
CPU_BW = 22 * (2048 ** 2 + 3 * 2048 * 5632) * 1.25 / (U["v2"]["Eb1_ms"] / 1e3)         # bytes/s achieved by one column
CPU_MAC = 22 * (2048 ** 2 + 3 * 2048 * 5632) / (U["v2"]["column_ms_by_batch"]["32"] / 1e3)  # MAC/s in a batch of 32
g_ = C["tx_gas_median"]                                # measured medians per kind of transaction
tx = {"open": g_["openTrace"], "reveal": g_["reveal"], "descend": g_["descend"], "tape": g_["postTape"], "leaves": g_["revealLeaves"], "step": g_["step"]}


def model(L, d, f, H, KV, hd, T, q=0.05):
    r = {}
    kv = KV * hd * (12 + 10) / 8
    o = KV * (d / KV * 10 / 8 + 5)
    r["bytes_per_cell"] = kv + o
    r["bytes_per_cell_v1"] = 6 * d + 128 + 4 * KV * hd
    r["MB_per_token"] = (L * (kv + o) + o) / 1e6
    r["perms_per_cell"] = KV * (perms(hd * 12 // 8) + perms(hd * 10 // 8) + perms(int(d / KV * 10 / 8) + 5)) + KV
    r["column_KB"] = (L * d * o_bits / 8 + paths(L, T)) / 1e3
    r["pair_KB_mean_t"] = key_bytes * hd * T / 2 / 1e3
    r["request_KB"] = r["column_KB"] + 2 * r["pair_KB_mean_t"] + 4 * d * 8.9 / 8 / 1e3
    mac = L * (d * d + 3 * d * f)
    r["column_GMAC"] = mac / 1e9
    r["column_s_single"] = mac * 1.25 / CPU_BW
    r["column_s_batched"] = mac / CPU_MAC
    r["weights_GB_10bit"] = (L * (2 * d * d + 2 * d * KV * hd + 3 * d * f)) * 1.25 / 1e9
    pad = lambda n: 1 << lg(math.ceil(n / 256))  # noqa: E731
    region = (d * pad(d) + 2 * f * pad(d) + d * pad(f)) / 32 + f * (2 / 64 + 3 / 32) + d * (2 / 32 + 2 / 128 + 2 / 256) + f / 256 + f / 512 + 8
    tail = d * pad(d) / 32 + d * T / 4 / 32 + 2.1 * H * T / 32 + d / 16
    D = lg(L * region + tail)
    tr = 2 * (math.ceil(math.log(L + 1, 4) - 1e-9) + math.ceil(math.log(T, 4) - 1e-9) + 2)
    rt, rp = math.ceil(tr / 4), math.ceil((D - 2) / 4)
    r["trace_bits"], r["tape_bits"], r["txs"] = tr, D, 1 + 2 * rt + 2 + 2 * (rp - 1) + 2
    r["gas_M"] = (tx["open"] + rt * (tx["reveal"] + tx["descend"]) + tx["tape"] + tx["descend"] + (rp - 1) * (tx["reveal"] + tx["descend"]) + tx["leaves"] + tx["step"]) / 1e6
    return r


out = {"tx_gas": tx, "measured_inputs": {"o_bits_on_wire": o_bits, "bytes_per_key_and_head_dim": key_bytes, "column_bandwidth_GBps": CPU_BW / 1e9, "column_batched_GMACps": CPU_MAC / 1e9},
       "T=128 check": model(*SHAPES["TinyLlama-1.1B"], 128), "T=4096": {k: model(*v, 4096) for k, v in SHAPES.items()}}
json.dump(out, open(os.path.join(ROOT, "results", "final", "extrapolation.json"), "w"), indent=1)
print(json.dumps(out["measured_inputs"])); print("check TinyLlama T=128:", {k: round(v, 3) for k, v in out["T=128 check"].items()})
for k, v in out["T=4096"].items():
    print(k, {a: round(b, 3) for a, b in v.items()})
