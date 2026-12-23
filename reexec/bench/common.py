import json, os, sys, time
import numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "py")); sys.path.insert(0, os.path.join(ROOT, "tests"))
from ivl.engine import *  # noqa
from ivl.v1 import V1  # noqa
from ivl.v2 import V2  # noqa
from ivl.protocol import *  # noqa
DATA = os.environ.get("IVL_DATA", os.path.join(ROOT, "data", "real"))
OUTDIR = os.path.join(ROOT, "results", "final")
SHAPES = {64: 8, 128: 8, 256: 4, 512: 4}
GEN = 32


def save(name, obj):
    os.makedirs(OUTDIR, exist_ok=True)
    with open(os.path.join(OUTDIR, name + ".json"), "w") as fh:
        json.dump(obj, fh, indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x))
    print("wrote", name, flush=True)


def load_real(alt=True):
    m = IntModel(os.path.join(DATA, "tinyllama.imodel"))
    if alt:
        assert m.accelerate(3) == 3
    return m, np.load(os.path.join(DATA, "tokens.npz"))["prompts"].astype(np.int32)


def prompt_for(tok, T, i):
    """Prompt i of shape T: T - 32 tokens, consecutive harness prompts concatenated where one is too short."""
    k = -(-(T - GEN) // 128)
    return np.concatenate([tok[(i * k + j) % 128] for j in range(k)])[:T - GEN]


def med(x):
    return float(np.median(x))


def timed(f, n=5):
    r = []
    for _ in range(n):
        t = time.perf_counter(); f(); r.append(time.perf_counter() - t)
    return med(r)


SCH = {"v1": (V1, ("D", "S"), 0), "v2": (V2, ("D2", "S2"), 3)}       # scheme class, plans, weight layouts in use
