"""F1 (int16 engine and final engine) and F2 on the 1.1B model."""
from common import *
from f1_engine_vs_simulator import compare
from f2_rsqrt import run


def main():
    m, _ = load_real()
    out = {}
    for mask, nm in ((0, "int16"), (3, "packed + digits")):
        m.lib.ivl_alt_use(mask)
        bad, n = compare(m, os.path.join(DATA, "tinyllama_simref.npz"), verbose=False)
        out["F1 " + nm] = {"mismatches": bad, "integers": n}
        print(nm, bad, n, flush=True)
    out["F2"] = run(m.lib, 1_000_000)
    print("F2", out["F2"], flush=True)
    save("fidelity", out)


main()
