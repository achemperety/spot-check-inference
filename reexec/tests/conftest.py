import os, subprocess, sys
import numpy as np
import pytest
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path[:0] = [os.path.join(ROOT, "py"), os.path.dirname(os.path.abspath(__file__))]
TINY = os.path.join(ROOT, "data", "tiny")


@pytest.fixture(scope="session")
def tiny_dir():
    """Random-weight model of the same family, quantised by the same harness recipe (no download)."""
    if not os.path.exists(os.path.join(TINY, "tiny_w4.imodel")):
        subprocess.run([sys.executable, os.path.join(ROOT, "tools", "export_model.py"), "--profile", "tiny", "--out-dir", TINY, "--ref", "4",
                        "--ref-len", "96", "--w4"], check=True)
    return TINY


@pytest.fixture(scope="session")
def m(tiny_dir):
    from ivl.engine import IntModel
    return IntModel(os.path.join(tiny_dir, "tiny.imodel"))


@pytest.fixture(scope="session")
def w4(tiny_dir, m):
    from ivl.engine import IntModel
    return IntModel(os.path.join(tiny_dir, "tiny_w4.imodel"), m.lib)


@pytest.fixture(scope="session")
def tok(tiny_dir):
    return np.load(os.path.join(tiny_dir, "tiny_simref.npz"))["tokens"].astype(np.int32)


@pytest.fixture(scope="session")
def side(m, tok):
    """An honest request: 60 prompt tokens, 32 generated."""
    from ivl.engine import greedy
    from ivl.game import Side, honest_trace
    from ivl.program import Program
    p = tok[1][:60]
    gen, _ = greedy(m, p, 32)
    tokens = np.concatenate([p, gen]).astype(np.int32)
    n = len(tokens) - 1
    return Side(Program(m), tokens, honest_trace(m, tokens, n), n)
