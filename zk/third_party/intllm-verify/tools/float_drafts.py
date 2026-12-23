#!/usr/bin/env python3
"""Drafts for attack A5: greedy continuations of 96-token prompts by the float32 reference model of the harness."""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "third_party", "integer-llm-fidelity"))
from qfid.io import SafeTensors, load_config  # noqa: E402
from qfid.llama import FloatLlama, FloatWeights, greedy_generate  # noqa: E402

if __name__ == "__main__":
    model, out = sys.argv[1], sys.argv[2]
    w = FloatWeights(SafeTensors(os.path.join(model, "model.safetensors")), load_config(os.path.join(model, "config.json")))
    pr = np.load(os.path.join(out, "tokens.npz"))["prompts"]
    ix = [0, 20, 50, 90, 5, 15, 25, 35, 45, 55, 65, 75, 85, 95, 105, 115]
    np.savez(os.path.join(out, "draft96.npz"), idx=np.array(ix), draft=greedy_generate(FloatLlama(w, max_pos=256), pr[ix][:, :96], 32, chunk=16))
