import os
import sys
import types

import numpy as np
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path[:0] = [os.path.join(ROOT, "py"), os.path.join(ROOT, "tools")]
import spotzk as sz  # noqa: E402
from spotzk import protocol as pt  # noqa: E402

DATA = os.environ.get("SPOT_DATA", os.path.join(ROOT, "data"))


def setup(name, path, T, preset=None, jw=0):
    """Model, prover with a weight commitment (made on first use), verifier built from public data only."""
    preset = preset or name
    wd = os.path.join(os.path.dirname(path), f"w{jw}" if jw else "w")
    m = sz.load_model(path)
    pr = sz.Prover(m, preset, T=T, jw=jw, lnw=sz.PRESETS[preset]["lnw"] - jw)
    if not os.path.exists(os.path.join(wd, "w.tree")):
        pr.make_weights(wd)
    pr.load_weights(wd)
    return types.SimpleNamespace(m=m, pr=pr, ver=sz.Verifier(pr.public()), T=T, wd=wd)


@pytest.fixture(scope="session")
def tiny_path():
    p = os.path.join(DATA, "tiny", "tiny.imodel")
    if not os.path.exists(p):
        import random_model
        random_model.make("tiny", 1000, 256, 704, 2, 4, 2, os.path.dirname(p), w4=True)
    return p


@pytest.fixture(scope="session")
def tiny(tiny_path):
    return setup("tiny", tiny_path, 128)


@pytest.fixture(scope="session")
def tiny_w4(tiny, tiny_path):
    """The same model with 4-bit weights, pretending to be the committed one: its prover opens the original's weight commitment."""
    m = sz.load_model(tiny_path.replace("tiny.imodel", "tiny_w4.imodel"))
    pr = sz.Prover(m, "tiny", T=128)
    pr.load_weights(tiny.wd)
    return types.SimpleNamespace(m=m, pr=pr)


@pytest.fixture(scope="session")
def prompts():
    p = np.random.default_rng(3).integers(3, 1000, size=(32, 96)).astype(np.int32)
    p[:, 0] = 1
    return p


@pytest.fixture(scope="session")
def served(tiny, prompts):
    return pt.serve(tiny.m, prompts[0], 32, 128)


@pytest.fixture()
def honest():
    """Switches every cheat off again after a test."""
    yield
    sz.lib().sz_cheat(0, 0, 0)
