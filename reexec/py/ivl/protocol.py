"""Off-chain protocol: request with a hidden seed, one signed receipt, revealed seed, sampled checks, full re-execution.

chi = keccak(seed | request hash | trace root | token root). The provider signs the receipt before he can know the seed,
and may sign only one receipt per request, so he has no second try. Every draw is keccak(chi | counter).
"""
import time
from dataclasses import dataclass

import numpy as np

from . import tree as T
from .engine import F_NO_LM, Trace, greedy
from .tape import token_tree


def k256(*b):
    return T.keccak(b"".join(b))


@dataclass
class Request:
    model: bytes
    prompt: np.ndarray
    gen: int
    seed_hash: bytes
    nonce: bytes
    expiry: int = 0

    def hash(self):
        return k256(b"ivl-request-1", self.model, token_tree(self.prompt).root, len(self.prompt).to_bytes(4, "big"), self.gen.to_bytes(4, "big"),
                    self.seed_hash, self.nonce, self.expiry.to_bytes(8, "big"))


@dataclass
class Receipt:
    request: bytes
    token_root: bytes
    trace_root: bytes
    rows: int
    prompt: int
    time: int = 0

    def fields(self):
        """In the order of the Solidity struct."""
        return (self.request, self.token_root, self.trace_root, self.rows, self.prompt, self.time)


class Draws:
    """Uniform draws from the challenge. 256-bit numbers reduced mod n: bias below 2^-200."""

    def __init__(self, seed, rc):
        self.chi, self.i = k256(seed, rc.request, rc.trace_root, rc.token_root), 0

    def below(self, n):
        self.i += 1
        return int.from_bytes(k256(self.chi, self.i.to_bytes(8, "big")), "big") % n

    def distinct(self, n, k):
        s = []
        while len(s) < min(k, n):
            x = self.below(n)
            if x not in s:
                s.append(x)
        return sorted(s)

    def coin(self, q):
        return self.below(1 << 64) < q * 2.0 ** 64


def plan_units(plan, m, rc, d):
    """Units of a request. Plans D, S: scheme v1. Plans D2, S2: scheme v2."""
    n, P, L, KV = rc.rows, rc.prompt, m.L, m.KV
    out = list(range(P - 1, n))
    if plan == "D":
        pm = [("PM", x // L, x % L) for x in d.distinct(n * L, 4)]
        a = [("A", x // (L * KV), x // KV % L, x % KV) for x in d.distinct(n * L * KV, 2)]
        return pm + a + [("O", out[i]) for i in d.distinct(len(out), 4)]
    if plan == "S":
        pm = [("PM", d.below(n), l) for l in range(L)]
        a = [("A", x // (L * KV), x // KV % L, x % KV) for x in d.distinct(n * L * KV, 4)]
        return pm + a + [("O", t) for t in out]
    t = d.below(n)
    prs = tuple((x // KV, x % KV) for x in d.distinct(L * KV, 2 if plan == "D2" else 4))
    return [("C", t, prs)] + [("O", x) for x in (out if plan == "S2" else [out[i] for i in d.distinct(len(out), 4)])]


class Provider:
    """Serves honestly. Attack classes override `run`."""

    def __init__(self, m, scheme, model_root=b"\0" * 32):
        self.m, self.s, self.root = m, scheme, model_root

    def run(self, prompt, gen):
        """-> (generated tokens, trace)"""
        return greedy(self.m, prompt, gen, x=self.s.name == "v1", ext=self.s.name == "v1")

    def serve(self, req, commit=True):
        t0 = time.perf_counter()
        gen, tr = self.run(req.prompt, req.gen)
        t1 = time.perf_counter()
        self.tokens = np.concatenate([req.prompt, gen]).astype(np.int32)
        self.tr, self.n = tr, len(self.tokens) - 1
        self.t_infer = t1 - t0
        if not commit:
            return self.tokens
        self.tree = self.s.commit(tr, self.n)
        self.tok = token_tree(self.tokens)
        self.t_commit = time.perf_counter() - t1
        return self.tokens, Receipt(req.hash(), self.tok.root, self.tree.root, self.n, len(req.prompt))

    def replay(self, tokens, n):
        """Trace and tree of a past answer from its tokens alone."""
        tr = Trace(self.m, n, x=self.s.name == "v1", ext=self.s.name == "v1")
        tr.forward(tokens[:n], F_NO_LM)
        return tr, self.s.commit(tr, n)

    def open(self, units):
        return self.s.open(self.tree, self.tr, self.n, units, self.tokens)


class Client:
    """Verifier side of one model release."""

    def __init__(self, m, scheme, plan, q=0.05, model_root=b"\0" * 32):
        self.m, self.s, self.plan, self.q, self.root = m, scheme, plan, q, model_root

    def request(self, prompt, gen, seed, nonce=b"\0" * 32):
        self.seed = seed
        return Request(self.root, np.asarray(prompt, np.int32), gen, k256(seed), nonce)

    def accept(self, req, tokens, rc):
        """Checks before anything is revealed: the receipt is for this request and for exactly the tokens served, and the
        tokens are ones this model can produce (they index tables on the client's side)."""
        tokens = np.asarray(tokens)
        if tokens.ndim != 1 or not len(tokens) or tokens.dtype.kind not in "iu" or tokens.min() < 0 or tokens.max() >= self.m.V or rc.rows > self.m.N:
            return False
        return (rc.request == req.hash() and len(tokens) == len(req.prompt) + req.gen and rc.rows == len(tokens) - 1
                and rc.prompt == len(req.prompt) and np.array_equal(tokens[:rc.prompt], req.prompt) and token_tree(tokens).root == rc.token_root)

    def challenge(self, rc, seed=None):
        d = Draws(seed or self.seed, rc)
        return plan_units(self.plan, self.m, rc, d), d.coin(self.q)

    def check(self, rc, tokens, units, opening):
        return self.s.verify(rc.trace_root, rc.rows, units, tokens, opening)

    def audit(self, rc, tokens):
        """Full re-execution, a teacher-forced pass over the served tokens. Returns (claim, own trace, own tree); the
        claim is None, ("root",) or ("token", t): what the provider's signature on the receipt can be disputed with."""
        n, P = rc.rows, rc.prompt
        tr = Trace(self.m, n, x=self.s.name == "v1", ext=self.s.name == "v1")
        tr.forward(tokens[:n], F_NO_LM)                     # one pass over the weights, logits only where a token follows
        off = np.flatnonzero(self.m.lm_argmax(np.ascontiguousarray(tr.HF[P - 1:n])) != tokens[P:n + 1])
        tree = self.s.commit(tr, n)
        return ("root",) if tree.root != rc.trace_root else ("token", P - 1 + int(off[0])) if len(off) else None, tr, tree

    def reexecute(self, rc, tokens):
        return self.audit(rc, tokens)[0] is None
