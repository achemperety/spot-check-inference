"""Requests, receipts, the challenge, and the statement a proof is about.

Request: tokens of the prompt and H(seed). Answer: tokens, commitment to keys and values, signature over all of it. Then the client opens
its seed, and the columns to prove follow from H(seed, request, commitment). Position 0 (the fixed first token) is never drawn."""
import ctypes as C
import json
import math

import numpy as np
from ivl.engine import Trace, greedy, ptr, token_numbers  # noqa: F401

from .core import Request, lib


def keccak(b):
    """Keccak-256, the hash of the proofs and of the EVM."""
    out = C.create_string_buffer(32)
    b = bytes(b)
    lib().kk_hash(b, C.c_size_t(len(b)), out)
    return out.raw


def u32(*v):
    return b"".join(int(x).to_bytes(4, "big") for x in v)


class Served:
    """One finished request at the provider: N tokens, of which the first `plen` are the prompt; N - 1 positions have keys and values."""

    def __init__(self, tokens, plen, K, V, seed=None):
        self.tokens, self.plen = token_numbers(tokens), int(plen)
        self.n = len(self.tokens) - 1
        self.rq = Request(self.tokens, K, V, self.n, seed)

    def column(self, t, rq=0):
        if not 1 <= t < self.n:
            raise ValueError(f"position {t}: this request has columns 1 to {self.n - 1}")
        return (rq, int(t), int(self.tokens[t]), int(self.tokens[t + 1]), int(t + 1 >= self.plen))


def serve(m, prompt, new, Tmax=None):
    """Greedy decoding with the integer engine. A client writes the prompt and says how many tokens he wants: ValueError, before the engine reads anything,
    for a token that the model does not have, an empty prompt or answer, and more positions than the model or the trace has."""
    prompt = token_numbers(prompt, m.V)
    if new < 1 or len(prompt) + new - 1 > min(m.N, Tmax or m.N):
        raise ValueError(f"a prompt of {len(prompt)} tokens and an answer of {new} do not fit")
    tr = Trace(m, Tmax or len(prompt) + new, x=False, ext=False)
    out, tr = greedy(m, prompt, new, tr)
    tok = np.concatenate([prompt, out])
    return Served(tok, len(prompt), tr.K, tr.V)


def request_hash(prompt, seed_hash, new):
    return keccak(b"spot request" + u32(len(prompt), new) + u32(*token_numbers(prompt)) + seed_hash)


def challenge(seed, req_hash, root, tokens, n, k, order="sorted"):
    """k different positions of 1 .. n - 1, uniform, from Keccak in counter mode with rejection; sorted, or in the order drawn. ValueError if there are not
    that many, or none at all: the drawing would never end."""
    m, out, c = n - 1, [], 0
    if m < 1 or k > m:
        raise ValueError(f"cannot draw {k} different positions: there are {max(m, 0)}")
    lim = (1 << 64) // m * m
    base = keccak(b"spot challenge" + seed + req_hash + root + keccak(u32(*token_numbers(tokens))))
    while len(out) < k:
        h = keccak(base + u32(c))
        c += 1
        for i in range(4):
            v = int.from_bytes(h[8 * i:8 * i + 8], "big")
            if v < lim and 1 + v % m not in out and len(out) < k:
                out.append(1 + v % m)
    return sorted(out) if order == "sorted" else out


def detection(bad, n, k):
    """Probability that k of the n - 1 positions, drawn without repetition, hit one of `bad` inconsistent columns."""
    N = n - 1
    return 1 - math.exp(sum(math.log1p(-bad / (N - i)) if N - i > bad else -math.inf for i in range(k)))


def save_case(path, public, roots, ns, uses, cols, proof, **more):
    np.savez_compressed(path, **more, pub=public["pub"], cos=public["cos"], sin=public["sin"], wroot=np.frombuffer(public["wroot"], np.uint8), roots=np.frombuffer(b"".join(roots), np.uint8), ns=ns, uses=uses,
             cols=np.array(cols, np.int64), proof=np.frombuffer(proof, np.uint8))


def load_case(path):
    z = np.load(path)
    pub = dict(pub=z["pub"], cos=z["cos"], sin=z["sin"], wroot=z["wroot"].tobytes())
    r = z["roots"].tobytes()
    return pub, [r[i:i + 32] for i in range(0, len(r), 32)], [int(x) for x in z["ns"]], [int(x) for x in z["uses"]], [tuple(map(int, c)) for c in z["cols"]], z["proof"].tobytes()
