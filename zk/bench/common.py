"""Paths, the real model, results as JSON. Everything measured goes through `save`."""
import json
import os
import platform
import subprocess
import sys
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "py"))
import spotzk as sz  # noqa: E402
from spotzk import protocol as pt  # noqa: E402
from spotzk.core import Trace  # noqa: E402

REAL = os.environ.get("SPOT_REAL", os.path.join(ROOT, "data", "real"))
OUT = os.path.join(ROOT, "bench", "results")


def commit_id():
    try:
        return subprocess.run(["git", "-C", ROOT, "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    except OSError:
        return "?"


def save(name, data):
    os.makedirs(OUT, exist_ok=True)
    cpu = next((x.split(":")[1].strip() for x in open("/proc/cpuinfo") if x.startswith("model name")), platform.processor())
    d = dict(data, _meta=dict(utc=time.strftime("%F %T", time.gmtime()), commit=commit_id(), cpu=cpu, threads=int(os.environ.get("OMP_NUM_THREADS", os.cpu_count()))))
    json.dump(d, open(os.path.join(OUT, name + ".json"), "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else o.tolist())
    print("saved", name, flush=True)


def load(name):
    return json.load(open(os.path.join(OUT, name + ".json")))


def model(name="tinyllama", fast=True):
    m = sz.load_model(os.path.join(REAL, name + ".imodel"))
    if fast:
        m.accelerate(1)
    return m


def sequences():
    """128 harness prompts of 128 tokens each, and 128 reference tokens that follow each of them."""
    z = np.load(os.path.join(REAL, "tokens.npz"))
    return z["prompts"].astype(np.int32), z["gen_ref"].astype(np.int32)


def prompt_of(i, length):
    """A prompt of any length up to 767 tokens made of harness text; starts with the fixed first token."""
    p, g = sequences()
    s = np.concatenate([p, g], 1)
    return np.concatenate([s[i % 128], s[(i + 1) % 128, 1:], s[(i + 2) % 128, 1:]])[:length].copy()
