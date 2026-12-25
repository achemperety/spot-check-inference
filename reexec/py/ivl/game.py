"""Receipts, and the two parties of a dispute played on a local chain."""
import copy

import numpy as np
from eth_abi import encode as abi_encode
from eth_account import Account

from . import tree as T
from .chain import Chain, build, raw_args
from .engine import F_LM_ALL, Trace
from .program import AO, HF, KV, OUT, Program
from .tape import LENGTH, StepProver, Tape, token_depth, token_tree
from .v2 import V2

Account.enable_unaudited_hdwallet_features()
MNEMONIC = "test test test test test test test test test test test junk"      # anvil's published test accounts


def key(i):
    return Account.from_mnemonic(MNEMONIC, account_path=f"m/44'/60'/0'/0/{i}")


def k256(b):
    return T.keccak(b)


RECEIPT_T = k256(b"Receipt(bytes32 request,bytes32 model,bytes32 tokenRoot,bytes32 traceRoot,uint32 rows,uint32 prompt,uint64 time)")
VOUCHER_T = k256(b"Voucher(address client,address provider,uint256 epoch,uint256 total)")


def domain(chain_id, escrow):
    return k256(abi_encode(["bytes32"] * 3 + ["uint256", "address"], [
        k256(b"EIP712Domain(string name,string version,uint256 chainId,address verifyingContract)"), k256(b"ivl"), k256(b"1"), chain_id, escrow]))


def receipt_hash(r, model):
    return k256(abi_encode(["bytes32"] * 5 + ["uint32", "uint32", "uint64"], [RECEIPT_T, r[0], model, r[1], r[2], r[3], r[4], r[5]]))


def sign(acct, dom, struct_hash):
    s = acct.unsafe_sign_hash(k256(b"\x19\x01" + dom + struct_hash))
    return s.r.to_bytes(32, "big") + s.s.to_bytes(32, "big") + bytes([s.v])


HALF = 0x7FFFFFFFFFFFFFFFFFFFFFFFFFFFFFFF5D576E7357A4501DDFE92F46681B20A0      # half the order of secp256k1, as in Receipts.recover


def signer(dom, struct_hash, sig):
    """Address behind a signature, or None. As strict as Receipts.recover: 65 bytes, v of 27 or 28, the smaller of the two s. Whoever took more here would
    hold receipts he cannot dispute, or vouchers he cannot cash."""
    if len(sig) != 65 or sig[64] not in (27, 28) or int.from_bytes(sig[32:64], "big") > HALF:
        return None
    try:
        return Account._recover_hash(k256(b"\x19\x01" + dom + struct_hash), signature=sig)
    except Exception:                                      # noqa: BLE001  any malformed signature
        return None


class Net:
    """All contracts of one model release on a fresh anvil."""

    def __init__(self, P, move=3600, window=86400, cbond=10 ** 17, bond=10 * 10 ** 18, fans=(4, 4), price_cap=10 ** 11):
        build()
        self.P, self.ch = P, Chain()
        c = self.ch
        self.owner, self.prov, self.chal, self.client = (key(i) for i in range(4))
        self.registry, self.vm, self.adapter = c.deploy("VerifierRegistry"), c.deploy("StepVM"), c.deploy("IntStepAdapter")
        self.escrow = c.deploy("Escrow", 14 * 86400, move, window, price_cap)
        slots = [P.out_slot(KV, "K"), P.out_slot(KV, "V"), P.out_slot(AO, "O"), P.out_slot(HF, "O"), P.out_slot(OUT, "T")]
        self.game = c.deploy("DisputeGame", (self.escrow.address, self.registry.address, self.adapter.address, self.vm.address, P.dir.root, P.params,
                                             cbond, fans[0], fans[1], slots))
        c.send(self.escrow.functions.setGame(self.game.address), self.owner.address)
        assert self.game.functions.model().call() == P.root
        self.dom = domain(c.w3.eth.chain_id, self.escrow.address)
        self.cbond, self.bond, self.move, self.fans = cbond, bond, move, fans
        self.fund()

    def fund(self):
        self.ch.send(self.escrow.functions.deposit(), self.prov.address, value=self.bond)

    def reset_provider(self, i):
        """A slashed provider is out for good: continue with a fresh account."""
        self.prov = key(i)
        self.ch.rpc("anvil_setBalance", self.prov.address, hex(10 ** 21))
        self.ch.rpc("anvil_impersonateAccount", self.prov.address)
        self.fund()

    def now(self):
        return self.ch.w3.eth.get_block("latest").timestamp

    def receipt(self, tok_tree, tree, rows, prompt, request=b"\x11" * 32, acct=None):
        r = (request, tok_tree.root, tree.root, rows, prompt, self.now())
        return r, sign(acct or self.prov, self.dom, receipt_hash(r, self.P.root))

    def deposit_for(self, r):
        """What a client pays in when he demands the output of receipt r."""
        e = self.escrow.functions
        return e.revealGas(r).call()[0] * e.priceCap().call()

    def close(self):
        self.ch.close()


def honest_trace(m, tokens, n):
    tr = Trace(m, n, x=False, ext=False)
    tr.forward(tokens[:n], F_LM_ALL)
    return tr


class Side:
    """What one party knows about a request: program, tokens, trace, trace tree, and tapes on demand. The program of a
    cheating provider may belong to the model he really ran."""

    def __init__(self, P, tokens, tr, n, fault=None, tree=None):
        self.P, self.tokens, self.tr, self.n, self.fault = P, np.asarray(tokens), tr, n, fault
        self.scheme = V2(P.m)
        self.tree = tree or self.scheme.commit(tr, n)
        self.tok = token_tree(self.tokens)
        self.tape = None

    def make_tape(self, unit, layer, g, t, defend=True):
        """defend: the provider's tape, which has to end in what he committed; else what this party thinks is right."""
        tp = self.tape = Tape(self.P, unit, layer, g, t, self.tr, self.tokens, self.fault if defend else None)
        if defend:
            m, tr = self.P.m, self.tr
            row = lambda o, a, b: np.concatenate([np.concatenate([p, [a, b, 0, 0]]) for p in np.asarray(o).reshape(m.KV, m.gd)])  # noqa: E731
            want = ({"K": tr.K[layer, g, t], "V": tr.V[layer, g, t]} if unit == KV else {"O": row(tr.O[layer, t], tr.SO[layer, t], tr.GS[layer, t])} if unit == AO
                    else {"HF": row(tr.HF[t], 0, 0)} if unit == HF else {"tok": [self.tokens[t + 1]]})
            if any(not np.array_equal(tp.values(nm)[:len(a)], a) for nm, a in want.items()):
                tp.end_in(want)
        return tp


class Column:
    """Committed rows of one token as an authentic opening shows them: all that a KV, HF or OUT tape needs of a trace."""

    def __init__(self, m, rows):
        cols = {k[1]: v for k, v in rows.items() if k[0] == "s"}
        self.O = {(k[1], k[2]): v for k, v in rows.items() if k[0] == "o"}
        self.SO = {(l, t): int(v[l]) >> 2 for t, v in cols.items() for l in range(m.L)}
        self.GS = {(l, t): int(v[l]) & 3 for t, v in cols.items() for l in range(m.L)}
        self.HF = {k[1]: v for k, v in rows.items() if k[0] == "HF"}


def kids_of(tree, a, height, index, bits):
    """2^bits hashes `bits` below the node at `height` bits above the leaves."""
    lv = (height - bits) // a
    return [tree.node(lv, (index << bits) + j) for j in range(1 << bits)]


def small_path(kids, a, pick):
    """Siblings from child `pick` up to the root of `kids`."""
    out, lv, w = [], list(kids), 1 << a
    while len(lv) > 1:
        p = pick >> a
        out += [lv[(p << a) + j] for j in range(w) if (p << a) + j != pick]
        lv = [k256(b"".join(lv[i:i + w])) for i in range(0, len(lv), w)]
        pick = p
    return b"".join(out)


class Dispute:
    """Plays one dispute. The challenger proves his step from three sources only: the published model, his own tape and
    trace, and the provider's nodes he has seen in calldata (`trace`, `tape`) or in an authentic opening (then his tree
    is a `Known`). His own values stand in for the provider's wherever they must be equal: left of the first difference."""

    def __init__(self, net, prov, chal, receipt, sig, chal_acct=None):
        self.net, self.p, self.c, self.r, self.sig = net, prov, chal, receipt, sig
        self.P = net.P
        self.rh = receipt_hash(receipt, self.P.root)
        self.pa, self.ca = net.prov.address, (chal_acct or net.chal).address
        self.f = net.game.functions
        self.gas, self.txs = {"provider": 0, "challenger": 0}, []
        self.sc = chal.scheme
        self.trace, self.tape, self.kind = T.Known(2, self.sc.depth(receipt[3]), chal.tree), None, None

    def tx(self, who, fn, value=0, label=None):
        r = self.net.ch.send(fn, self.pa if who == "provider" else self.ca, value, label)
        self.gas[who] += r["gasUsed"]
        self.txs.append((label or fn.fn_name, who, r["gasUsed"]))
        self.last = r
        return r

    def seen(self, field):
        """An argument of the provider's last transaction, read back from the chain."""
        data = bytes(self.net.ch.w3.eth.get_transaction(self.last["transactionHash"])["input"])
        return raw_args(self.net.game.get_function_by_selector(data[:4]).abi, data)[field]

    def bits(self, tape, height):
        left = height - 2 if tape else height
        return min(self.net.fans[1 if tape else 0], left)

    # ---- opening moves
    def open_trace(self):
        self.tx("challenger", self.f.openTrace(self.r, self.sig), self.net.cbond)
        a, h, index = 2, 2 * self.p.tree.depth, 0
        while h:
            b = self.bits(False, h)
            self.tx("provider", self.f.reveal(self.rh, self.ca, b"".join(kids_of(self.p.tree, a, h, index, b))))
            index, h = self.pick(self.c.tree, a, h, index, b)
            if h == 0 and not self.net.game.functions.states(self.key()).call()[4]:
                return None
        return index

    def open_cell(self, slot):
        self.tx("challenger", self.f.openCell(self.r, self.sig, slot), self.net.cbond)
        return slot

    def open_token(self, t):
        at, path = t + 1, b"".join(self.c.tok.path((t + 1) >> 5))
        self.tx("challenger", self.f.openToken(self.r, self.sig, t, self.c.tok.data[at >> 5].tobytes(), path), self.net.cbond)

    def key(self):
        return k256(abi_encode(["bytes32", "address", "address"], [self.rh, self.pa, self.ca]))

    def choose(self, own_tree, a, h, index, b, kids):
        own = kids_of(own_tree, a, h, index, b)
        d = [j for j, k in enumerate(kids) if k != own[j]]
        return d[0] if d else 0                             # no difference: a false challenge goes left

    def pick(self, own_tree, a, h, index, b):
        kids = self.seen("kids")
        kids = [kids[i:i + 32] for i in range(0, len(kids), 32)]
        (self.trace if a == 2 else self.tape).put((h - b) // a, index << b, kids)
        j = self.choose(own_tree, a, h, index, b, kids)
        self.tx("challenger", self.f.descend(self.rh, self.pa, j, kids[j], small_path(kids, a, j)))
        return (index << b) | j, h - b

    def note_path(self, slot, leaf, path):
        """The provider's answer to a named cell shows him every node beside the way up."""
        for k in range(self.trace.depth):
            j, sib = slot & 3, [path[96 * k + 32 * i:96 * k + 32 * i + 32] for i in range(3)]
            self.trace.put(k, slot - j, sib[:j] + [leaf] + sib[j:])
            slot >>= 2
            leaf = self.trace.node(k + 1, slot)

    # ---- the tape
    def unit_of(self, slot):
        tau = self.sc.tau(self.r[3])
        layer, quad = slot >> (2 * tau + 4), (slot >> (2 * tau + 2)) & 3
        if quad < 2:
            return KV, layer, (slot >> 2 * tau) & 3, slot & ((1 << 2 * tau) - 1), ("K", "V")[quad], 0
        t, part = (slot & ((4 << 2 * tau) - 1)) >> 2, slot & 3
        return (HF, 0, 0, t, "O", part) if layer == self.P.m.L else (AO, layer, 0, t, "O", part)

    def play(self, slot=None, token=None):
        """From a disputed trace slot (or token position) to the end. Returns the provider's fate."""
        P = self.P
        unit, layer, g, t, which, part = self.unit_of(slot) if token is None else (OUT, 0, 0, token, "T", 0)
        pt = self.p.make_tape(unit, layer, g, t)
        out = P.out_slot(unit, which, part)
        phase = self.net.game.functions.states(self.key()).call()[4]
        leaf = pt.tree.node(0, out)
        tpath = b"".join(self.p.tree.path(slot)) if phase == 4 else b""
        b = self.bits(True, P.D)
        self.tx("provider", self.f.postTape(self.rh, self.ca, leaf, tpath, pt.root, b"".join(pt.tree.path(out)), b"".join(kids_of(pt.tree, 1, P.D, 0, b))))
        if phase == 4:
            self.note_path(slot, self.seen("leaf"), self.seen("tracePath"))
        ct = self.c.make_tape(unit, layer, g, t, False)
        self.tape = T.Known(1, P.D, ct.tree)
        h, index = P.D, 0
        while True:
            index, h = self.pick(ct.tree, 1, h, index, self.bits(True, h))
            if h == 2:
                break
            self.tx("provider", self.f.reveal(self.rh, self.ca, b"".join(kids_of(pt.tree, 1, h, index, self.bits(True, h)))))
        lv = [pt.leaf((index << 2) + j) for j in range(4)]
        self.tx("provider", self.f.revealLeaves(self.rh, self.ca, sum(len(x) << (16 * j) for j, x in enumerate(lv)), b"".join(lv)))
        return self.final(ct, index)

    def final(self, ct, index):
        """The challenger's step: first differing element of the first differing leaf."""
        P, data, ln = self.P, self.seen("data"), self.seen("lengths")
        lv, o = [], 0
        for j in range(4):
            n = ln >> (16 * j) & 0xffff
            lv.append(bytes(data[o:o + n]))
            o += n
        own = [ct.leaf((index << 2) + j) for j in range(4)]
        j = next((j for j in range(4) if lv[j] != own[j]), None)
        if j is None:                                         # nothing is wrong: the best a false challenger can do
            j = next(j for j in range(4) if lv[j])
        slot = (index << 2) + j
        e = P.find(slot, ct.unit, ct.layer)
        nl = ct.lanes(e)
        hs = [k256(x) if x else bytes(32) for x in lv]
        self.tape.put(0, index << 2, hs)
        sp = StepProver(ct, self.sc, self.trace, self.r[3], self.c.tok, self.tape)
        if len(lv[j]) != len(own[j]):
            sp.slot = slot
            lane, (value, blob) = LENGTH, sp.prove(slot, LENGTH)
            blob += lv[j]
        else:
            from .tape import lane as rd
            lane = next((i for i in range(nl) if rd(lv[j], e.bits, i) != rd(own[j], e.bits, i)), 0)
            value, blob = sp.prove(slot, lane, lv[j])
        n = [k256(hs[0] + hs[1]), k256(hs[2] + hs[3])]
        self.kind = e.kind if lane != LENGTH else "LENGTH"
        self.step_blob = len(blob)
        self.tx("challenger", self.f.step(self.r, self.pa, j, lane, value, [hs[j ^ 1], n[1 - (j >> 1)]], blob), label="step")
        return self.outcome()

    def outcome(self):
        assert self.net.game.functions.states(self.key()).call()[4] == 0
        return "slashed" if self.net.escrow.functions.bonds(self.pa).call()[2] else "kept"


def cheat(P, tokens, n, tr, unit, layer, g, t, fault):
    """A provider whose tape has one wrong value and who commits what follows from it. Returns (Side, disputed trace
    slot or None, token position or None), or None if the fault does not reach the output."""
    tp = Tape(P, unit, layer, g, t, tr, tokens, fault)
    out, sc = tp.output(), V2(P.m)
    tau, m = sc.tau(n), P.m
    if unit == OUT:
        if out == int(tokens[t + 1]) or not 0 <= out < m.V:
            return None
        tk = np.array(tokens)
        tk[t + 1] = out
        s = Side(P, tk, honest_trace(m, tk, n), n, fault)
        return s, None, t
    t2 = copy.copy(tr)
    if unit == KV:
        w = "K" if not np.array_equal(out["K"], tr.K[layer, g, t]) else "V"
        if w == "V" and np.array_equal(out["V"], tr.V[layer, g, t]):
            return None
        t2.K, t2.V = np.array(tr.K), np.array(tr.V)
        t2.K[layer, g, t], t2.V[layer, g, t] = out["K"], out["V"]
        slot = sc.slot_kv(tau, layer, "KV".index(w), g, t)
    else:
        row, so, gs = out
        ref = tr.HF[t] if unit == HF else tr.O[layer, t]
        d = np.flatnonzero(row != ref)
        if unit == HF:
            if not len(d):
                return None
            t2.HF = np.array(tr.HF)
            t2.HF[t] = row
            slot = sc.slot_o(tau, m.L, t, int(d[0]) // m.gd)
        else:
            same = (so, gs) == (int(tr.SO[layer, t]), int(tr.GS[layer, t]))
            if same and not len(d):
                return None
            t2.O, t2.SO, t2.GS = np.array(tr.O), np.array(tr.SO), np.array(tr.GS)
            t2.O[layer, t], t2.SO[layer, t], t2.GS[layer, t] = row, so, gs
            slot = sc.slot_o(tau, layer, t, 0 if not same else int(d[0]) // m.gd)
    return Side(P, tokens, t2, n, fault), slot, None


def random_cheat(P, tokens, n, tr, unit, layer, g, t, ten, rng, tries=80):
    """One random fault in tape tensor `ten` that changes the committed output of the unit, or None."""
    m = P.m
    from .program import COL
    for _ in range(tries):
        nl = (m.gd + 4) if ten.wide else 1 << ten.lg
        e = int(rng.integers(ten.n * (nl if ten.wide else 1)))
        nm = ten.name
        if ten.kind == "DOT":
            e = (e >> ten.p0 << ten.p0) + int(rng.integers(ten.p1))
        if nm in ("sc", "ex", "pp"):                          # aim at keys the attention really reads
            e = int(rng.integers(m.H)) * P.S + int(rng.integers(t + 1))
        if nm == "mix":
            e = int(rng.integers(m.d)) * (P.S // 4) + int(rng.integers(t // 4 + 1))
        if nm == "mx":
            e = int(rng.integers(m.H)) * (P.S // 32) + int(rng.integers(t // 32 + 1))
        if ten.wide and e % nl >= m.gd:
            continue
        d = int(rng.choice([1, -1])) * (1 << int(rng.integers(0, {10: 8, 12: 10, 16: 9, 20: 17, 32: 20, 64: 24}[ten.bits])))
        if nm in ("np", "so", "sp", "ms", "sog"):
            d = 1
        if nm == "tok":
            d = int(rng.integers(1, 50))
        try:
            c = cheat(P, tokens, n, tr, unit, layer, g, t, (nm, e, d, ten.layer) if ten.unit == COL else (nm, e, d))
        except (AssertionError, OverflowError, ValueError):    # the fault left the number format of a later tensor
            continue
        if c:
            return c
    return None
