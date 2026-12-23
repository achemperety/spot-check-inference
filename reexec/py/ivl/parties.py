"""Provider and client with keys, a chain and each other: one request from the order to payment or slash.

What either side checks before it does something is here; what is computed is in protocol.py, v2.py and game.py.
"""
import json
import os

import numpy as np
from eth_abi import encode as abi_encode

from . import tree as T
from .game import VOUCHER_T, Column, Dispute, Side, k256, receipt_hash, sign, signer
from .protocol import Draws, Receipt, Request, plan_units

SLACK = 300                      # seconds a receipt's time may be off


class Refused(Exception):
    pass


def voucher(client, provider, epoch, total):
    return k256(abi_encode(["bytes32", "address", "address", "uint256", "uint256"], [VOUCHER_T, client, provider, epoch, total]))


class Server:
    """A provider. `provider` computes (a cheater overrides `run`), `P` is the program of the model he really runs.

    `store` is a file that holds, for every receipt he has signed, what he needs to defend it: request, tokens, receipt,
    signature. It is written before the receipt leaves the house. The trace is not kept: it follows from the tokens."""

    def __init__(self, net, acct, provider, P=None, price=10 ** 15, credit=1, store=None):
        self.net, self.acct, self.pr, self.P, self.price = net, acct, provider, P or net.P, price
        self.credit, self.store = credit, store                 # requests he serves ahead of payment
        self.done, self.owed, self.held = {}, {}, {}            # request hash -> answer; (buyer, epoch) -> amount due; -> best voucher
        if store and os.path.exists(store):
            with open(store) as fh:
                for line in fh:
                    self._load(json.loads(line))

    def _save(self, buyer, epoch, req, tokens, rc, sig):
        if self.store:
            r = {"buyer": buyer, "epoch": epoch, "prompt": np.asarray(req.prompt).tolist(), "gen": req.gen, "expiry": req.expiry, "nonce": req.nonce.hex(), "seed_hash": req.seed_hash.hex(),
                 "tokens": tokens.tolist(), "roots": [rc.token_root.hex(), rc.trace_root.hex()], "time": rc.time, "sig": sig.hex()}
            with open(self.store, "a") as fh:
                fh.write(json.dumps(r) + "\n")
                fh.flush()
                os.fsync(fh.fileno())

    def _load(self, r):
        h = bytes.fromhex
        req = Request(self.net.P.root, np.array(r["prompt"], np.int32), r["gen"], h(r["seed_hash"]), h(r["nonce"]), r["expiry"])
        rc = Receipt(req.hash(), h(r["roots"][0]), h(r["roots"][1]), len(r["tokens"]) - 1, len(r["prompt"]), r["time"])
        self.done[req.hash()] = (req, np.array(r["tokens"], np.int32), rc, h(r["sig"]), None, None)
        k = (r["buyer"], r["epoch"])
        self.owed[k] = self.owed.get(k, 0) + self.price

    def record(self, h):
        """Everything about a past answer. After a restart the trace is computed again from the stored tokens."""
        req, tokens, rc, sig, tree, tr = self.done[h]
        if tr is None:
            tr, tree = self.pr.replay(tokens, rc.rows)
            self.done[h] = (req, tokens, rc, sig, tree, tr)
        return self.done[h]

    def channel(self, buyer):
        """(deposit, paid, close time, key of the current epoch)"""
        d, paid, close_at, epoch = self.net.escrow.functions.channels(buyer, self.acct.address).call()
        return d, paid, close_at, (buyer, epoch)

    def take(self, buyer, total, sig):
        """Keep a voucher if it is good: signed by the buyer for this epoch of the channel, covered, worth more than the last."""
        deposit, paid, _, k = self.channel(buyer)
        if signer(self.net.dom, voucher(buyer, self.acct.address, k[1], total), sig) != buyer or not max(paid, self.held.get(k, (0,))[0]) < total <= deposit:
            raise Refused("voucher")
        self.held[k] = (total, sig)

    def handle(self, req, sig, buyer):
        """Serve one request and sign one receipt for it."""
        net, h, m = self.net, req.hash(), self.net.P.m
        if signer(net.dom, h, sig) != buyer:
            raise Refused("signature")
        if h in self.done:                                      # a retry gets the same bytes
            return self.done[h][1:4]
        p = np.asarray(req.prompt)
        if (req.model != net.P.root or req.expiry < net.now() or req.gen < 1 or not 1 <= len(p) <= m.N or len(p) + req.gen - 1 > m.N
                or p.min() < 0 or p.max() >= m.V):              # token ids index the embedding table
            raise Refused("request")
        deposit, paid, close_at, k = self.channel(buyer)
        due = self.owed.get(k, 0)
        if close_at or deposit < due + self.price or due - max(paid, self.held.get(k, (0,))[0]) >= self.credit * self.price:
            raise Refused("payment")
        tokens, rc = self.pr.serve(req)
        rc.time = net.now()
        s = sign(self.acct, net.dom, receipt_hash(rc.fields(), net.P.root))
        self.done[h] = (req, tokens, rc, s, self.pr.tree, self.pr.tr)
        self.owed[k] = due + self.price
        self._save(*k, req, tokens, rc, s)
        return tokens, rc, s

    def open(self, h, seed, plan):
        """Answer a revealed seed. The units follow from it, so a client cannot ask for anything else."""
        req, tokens, rc, _, tree, tr = self.record(h)
        if k256(seed) != req.seed_hash:
            raise Refused("seed")
        return self.pr.s.open(tree, tr, rc.rows, plan_units(plan, self.net.P.m, rc, Draws(seed, rc)), tokens)

    def side(self, h):
        """What he defends himself with in a dispute."""
        _, tokens, rc, _, tree, tr = self.record(h)
        return Side(self.P, tokens, tr, rc.rows, tree=tree)

    def settle(self, buyer):
        return self.net.ch.send(self.net.escrow.functions.settle(buyer, *self.held[self.channel(buyer)[3]]), self.acct.address)


class Buyer:
    """A client who holds the weights. He only deals with providers whose bond is at least `need`."""

    def __init__(self, net, acct, client, need=None):
        self.net, self.acct, self.c, self.need, self.seeds = net, acct, client, net.bond if need is None else need, {}

    def order(self, prompt, gen, seed, nonce=b"\0" * 32):
        req = self.c.request(prompt, gen, seed, nonce)
        req.expiry = self.net.now() + 600
        self.seeds[req.hash()] = seed
        return req, sign(self.acct, self.net.dom, req.hash())

    def accept(self, req, tokens, rc, sig, server):
        """Is this an answer worth a payment: signed just now by a provider with enough at stake, for this request?"""
        net = self.net
        return (signer(net.dom, receipt_hash(rc.fields(), net.P.root), sig) == server and net.escrow.functions.accepting(server, self.need).call()
                and abs(rc.time - net.now()) <= SLACK and self.c.accept(req, tokens, rc))

    def examine(self, rc, tokens, opening):
        units, audit = self.c.challenge(rc, self.seeds[rc.request])
        return self.c.s.examine([(rc.trace_root, rc.rows, units, tokens, opening or b"")], nodes=True)[0], audit

    def claim(self, rc, tokens, finding=None):
        """What to dispute and with which knowledge: (kind, position, Side), or None if nothing is wrong.

        A failed K, V or HF cell can be named at once: the opening holds every committed value its tape reads. A failed
        attention output cannot, because its tape reads the keys and values of all groups and the opening has those of
        one. That case, an unusable opening and an audit all lead to full re-execution and a claim about the root."""
        P, s, m, n = self.net.P, self.c.s, self.net.P.m, rc.rows
        if finding is not None and finding.authentic:
            col = lambda: Side(P, tokens, Column(m, finding.rows), n, tree=T.Known(2, s.depth(n), None, finding.nodes))  # noqa: E731
            for f in finding.faults:
                if f[0] == "HF":
                    return "cell", s.slot_o(s.tau(n), m.L, f[1], f[2]), col()
                if f[0] in ("K", "V"):
                    return "cell", s.slot_kv(s.tau(n), f[1], "KV".index(f[0]), f[2], f[3]), col()
                if f[0] == "T" and ("HF", f[1]) in finding.rows:
                    return "token", f[1], col()
        c, tr, tree = self.c.audit(rc, tokens)
        return c and (c[0], c[1] if len(c) > 1 else None, Side(P, tokens, tr, n, tree=tree))

    def dispute(self, claim, rc, sig, server_side):
        """Plays the claim against the provider's side to the end."""
        kind, at, own = claim
        D = Dispute(self.net, server_side, own, rc.fields(), sig, chal_acct=self.acct)
        if kind == "token":
            D.open_token(at)
            return D, D.play(token=at)
        slot = D.open_trace() if kind == "root" else D.open_cell(at)
        return D, "slashed" if slot is None else D.play(slot)

    def pay(self, server, total):
        epoch = self.net.escrow.functions.channels(self.acct.address, server).call()[3]
        return sign(self.acct, self.net.dom, voucher(self.acct.address, server, epoch, total))
