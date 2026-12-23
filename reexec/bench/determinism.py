"""D1, D2, D3, D5 on the 1.1B model (D4 is F1)."""
from common import *
from ivl import tree as T


def main():
    m, tok = load_real()
    p, out = prompt_for(tok, 128, 0), {}

    def run(model):
        t0 = time.perf_counter()
        gen, tr = greedy(model, p, GEN)
        return {"tokens": keccak_hex(gen), "v1": V1(model).commit(tr, 127).root.hex(), "v2": V2(model).commit(tr, 127).root.hex(), "s": time.perf_counter() - t0}

    def keccak_hex(a):
        return T.keccak(np.asarray(a, np.int32).tobytes()).hex()
    same = lambda rs: len({(r["tokens"], r["v1"], r["v2"]) for r in rs}) == 1  # noqa: E731
    d1 = [run(m) for _ in range(5)]
    out["D1"] = {"runs": d1, "identical": same(d1)}
    d2 = []
    for th in (1, 2):
        m.lib.ivl_threads(th)
        d2.append(run(m))
    out["D2"] = {"runs": d2, "identical": same(d2 + d1[:1])}
    lay = []
    for mask in range(4):
        m.lib.ivl_alt_use(mask)
        lay.append(run(m))
    m.lib.ivl_alt_use(3)
    out["layouts"] = {"runs": lay, "identical": same(lay + d1[:1])}
    d3 = {}
    for b in ("libivl.so", "libivl_sse2.so", "libivl_clang.so"):
        lib = load_lib(b)
        T.use_lib(lib)
        d3[lib.ivl_build().decode() + " / " + b] = run(m.with_lib(lib))
        print(b, d3[lib.ivl_build().decode() + " / " + b], flush=True)
    T.use_lib(load_lib())
    out["D3"] = {"runs": d3, "identical": same(list(d3.values()) + d1[:1])}
    rng, bad, names = np.random.default_rng(5), 0, [k for k in m.t if k[0] == "w"]
    for i in range(10000):
        W = m.t[names[int(rng.integers(len(names)))]]
        r = W[int(rng.integers(len(W)))].astype(np.int32)
        x = rng.integers(-512, 512, len(r)).astype(np.int32)
        t = r * x
        a = np.add.reduce(t[rng.permutation(len(t))], dtype=np.int32)
        bad += a != np.add.reduce(t, dtype=np.int32) or a != int(t.astype(np.int64).sum())
    out["D5"] = {"rows": 10000, "different": int(bad)}
    out["seed_free_worst_case_log2"] = float(np.log2(512 * 512 * m.f))
    print({k: v.get("identical", v) if isinstance(v, dict) else v for k, v in out.items()}, flush=True)
    save("determinism", out)


main()
