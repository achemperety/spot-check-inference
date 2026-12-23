"""On-chain scenarios shared by the tests and the final matrix: tampered tapes, false challenges, deadlines, payments."""
import os
from collections import Counter

import numpy as np
from eth_abi import encode as abi_encode

from . import tree as T
from .game import *  # noqa: F401,F403
from .chain import raw_args
from .game import AO, HF, KV, OUT, Dispute, Side, VOUCHER_T, k256, key, random_cheat, receipt_hash, sign
from .parties import Buyer, Server
from .program import COL, Program
from .protocol import Client, Provider
from .tape import StepProver
from .v2 import V2


def tamper_all(net, H, prompt, rng, modes=("trace", "cell"), log=None):
    """One dispute per tape tensor, faults at random places. Returns a list of dicts."""
    P, m, n, res, acct = net.P, net.P.m, H.n, [], 10
    done = set()
    deep = min(2, m.L - 1)
    for unit, layer in ((KV, deep), (AO, deep), (HF, 0), (OUT, 0)):
        for ten in P.tensors(unit, layer):
            if ten.unit == COL and ten.layer > 1 or (ten.unit == COL and ten.name in done):
                continue
            c = None
            for _ in range(4):
                t = int(rng.integers(prompt - 1, n)) if unit == OUT else int(rng.integers(n // 4, n))
                g = int(rng.integers(m.KV)) if unit == KV else 0
                c = random_cheat(P, H.tokens, n, H.tr, unit, layer, g, t, ten, rng)
                if c:
                    break
            r = {"tensor": ten.name, "unit": {KV: "KV", AO: "AO", HF: "HF", OUT: "OUT"}[unit], "kind": ten.kind}
            if not c:
                res.append(dict(r, fate="no visible fault"))
                continue
            if ten.unit == COL:
                done.add(ten.name)
            side, slot, tk = c
            rc, sig = net.receipt(side.tok, side.tree, n, prompt)
            D = Dispute(net, side, H if tk is None else Side(P, side.tokens, side.tr, n), rc, sig)
            if tk is not None:
                mode, _ = "token", D.open_token(tk)
                fate = D.play(token=tk)
            else:
                mode = modes[len(res) % len(modes)]
                s = D.open_trace() if mode == "trace" else D.open_cell(slot)
                assert s == slot
                fate = D.play(slot)
            res.append(dict(r, mode=mode, fate=fate, step=D.kind, txs=len(D.txs), gas=sum(D.gas.values()), provider=D.gas["provider"],
                            challenger=D.gas["challenger"], step_gas=D.txs[-1][2], step_bytes=D.step_blob))
            acct += 1
            net.reset_provider(acct)
            if log:
                log(res[-1])
    return res


class Aimed(Dispute):
    """A false challenger who goes where he likes instead of following a difference."""

    def aim(self, trace_slot=None, tape_slot=None):
        self.ts, self.ps = trace_slot, tape_slot
        return self

    def choose(self, own_tree, a, h, index, b, kids):
        return ((self.ts if a == 2 else self.ps) >> (h - b)) & ((1 << b) - 1)


def false_challenges(net, H, prompt, rng):
    """S3 / A9: five false challenges against an honest provider."""
    P, m, n, sc, out = net.P, net.P.m, H.n, H.scheme, []
    tau, bal = sc.tau(n), lambda: net.ch.w3.eth.get_balance(net.prov.address)

    def tape_slot(unit, layer):
        ts = P.tensors(unit, layer)
        t = ts[int(rng.integers(len(ts)))]
        return t.base + int(rng.integers(t.leaves))
    for i in range(5):
        rc, sig = net.receipt(H.tok, H.tree, n, prompt, request=bytes([i + 1]) * 32)
        D = Aimed(net, H, H, rc, sig)
        b0, l = bal(), int(rng.integers(m.L))
        if i == 0:
            s = sc.slot_kv(tau, l, 1, int(rng.integers(m.KV)), int(rng.integers(n)))
            fate = D.aim(s, tape_slot(KV, l)).play(D.open_trace())
        elif i == 1:
            s = sc.slot_o(tau, l, int(rng.integers(n)), 1)
            fate = D.aim(s, tape_slot(AO, l)).play(D.open_trace())
        elif i == 2:
            fate = D.aim(None, tape_slot(AO, l)).play(D.open_cell(sc.slot_o(tau, l, int(rng.integers(n)), 0)))
        elif i == 3:
            t = int(rng.integers(prompt - 1, n))
            D.open_token(t)
            fate = D.aim(None, tape_slot(OUT, 0)).play(token=t)
        else:                                                     # gives up half-way: the deadline decides
            D.aim(None, tape_slot(HF, 0)).open_cell(sc.slot_o(tau, m.L, n - 1, 0))
            pt = H.make_tape(HF, 0, 0, n - 1)
            o, bt = P.out_slot(HF, "O"), D.bits(True, P.D)
            D.tx("provider", D.f.postTape(D.rh, D.ca, pt.tree.node(0, o), b"".join(H.tree.path(sc.slot_o(tau, m.L, n - 1, 0))), pt.root,
                                          b"".join(pt.tree.path(o)), b"".join(pt.tree.node(P.D - bt, j) for j in range(1 << bt))))
            net.ch.warp(net.move + 1)
            D.tx("provider", D.f.timeout(D.rh, D.pa, D.ca))
            fate = D.outcome()
        gasprice = 0
        out.append({"claim": ["root, K/V cell", "root, attention cell", "named cell", "token", "named cell, then silent"][i], "fate": fate,
                    "provider_gas": D.gas["provider"], "challenger_gas": D.gas["challenger"], "txs": len(D.txs),
                    "provider_won_bond": bal() > b0 + net.cbond // 2})
    return out


def wrong_steps(net, H, prompt, rng, k=20):
    """A false challenger at the last move submits wrong values and damaged proofs: nothing but a revert may happen."""
    P, n, sc = net.P, H.n, H.scheme
    rc, sig = net.receipt(H.tok, H.tree, n, prompt, request=b"\x77" * 32)
    D = Aimed(net, H, H, rc, sig)
    slot = sc.slot_o(sc.tau(n), 0, n - 1, 0)
    ten = P.by[(AO, 0, "sc")]
    captured, why = {}, Counter()
    final = D.final

    def spy(ct, index):
        lv = [H.tape.leaf((index << 2) + j) for j in range(4)]
        hs = [k256(x) if x else bytes(32) for x in lv]
        nn = [k256(hs[0] + hs[1]), k256(hs[2] + hs[3])]
        sp = StepProver(H.tape, H.scheme, H.tree, n, H.tok)
        j = next(j for j in range(4) if lv[j])
        v, blob = sp.prove((index << 2) + j, 0)
        lp, rej = [hs[j ^ 1], nn[1 - (j >> 1)]], 0
        for i in range(k):
            if i % 2:
                b = bytearray(blob)
                b[int(rng.integers(len(b)))] ^= 1 << int(rng.integers(8))
                rej += net.ch.reverts(D.f.step(rc, D.pa, j, 0, v, lp, bytes(b)), D.ca)
                why[net.ch.why] += 1
            else:
                rej += net.ch.reverts(D.f.step(rc, D.pa, j, 0, v + int(rng.integers(1, 1000)), lp, blob), D.ca, why="StepRejected")
                why[net.ch.why] += 1
        captured["rejected"] = rej
        return final(ct, index)
    D.final = spy
    fate = D.aim(None, ten.base).play(D.open_cell(slot))
    return {"tries": k, "reverted": captured["rejected"], "reasons": dict(why), "fate": fate}


def forged_context(net, H, prompt):
    """A challenger puts bits above the 32-bit lane, where the context holds slot, rows and token. Before the lane was
    limited, the executor then proved a true value of another slot and an honest provider was slashed."""
    P, n, sc = net.P, H.n, H.scheme
    rc, sig = net.receipt(H.tok, H.tree, n, prompt, request=b"\x78" * 32)
    D = Aimed(net, H, H, rc, sig)
    ten, off, res = P.by[(AO, 0, "aq")], 98 + 32 * P.dir.depth, {}
    slot = next(x for x in range(ten.base, ten.base + ten.leaves - 1) if x & 1 == 0)
    final = D.final

    def spy(ct, index):
        lv = [H.tape.leaf((index << 2) + j) for j in range(4)]
        hs = [k256(x) if x else bytes(32) for x in lv]
        nn = [k256(hs[0] + hs[1]), k256(hs[2] + hs[3])]
        sp, j = StepProver(H.tape, sc, H.tree, n, H.tok), slot & 3
        ln = next(x for x in range(32) if sp.prove(slot | 1, x)[0])
        v, blob = sp.prove(slot | 1, ln)
        own = H.tape.leaf(slot)
        forged = blob[:off] + own + blob[off + len(own):]
        sel = bytes(D.f.step(rc, D.pa, j, ln, v, [hs[j ^ 1], nn[1 - (j >> 1)]], forged)._encode_transaction_data()[2:10], "ascii")
        types = ["(bytes32,bytes32,bytes32,uint32,uint32,uint64)", "address", "uint256", "uint256", "int256", "bytes32[2]", "bytes"]
        for name, wide in (("slot", 1 << 32), ("rows", 1 << 64), ("token", 1 << 96), ("unit", 1 << 250), ("none", 0)):
            data = bytes.fromhex(sel.decode()) + abi_encode(types, [rc, D.pa, j, ln | wide, v, [hs[j ^ 1], nn[1 - (j >> 1)]], forged])
            res[name] = net.ch.raw_reverts(net.game.address, data, D.ca)
        return final(ct, index)
    D.final = spy
    fate = D.aim(None, slot).play(D.open_cell(sc.slot_o(sc.tau(n), 0, n - 1, 0)))
    return {"reverted": res, "fate": fate}


def malformed_leaves(net, H, prompt, rng):
    """A provider who hides a wrong value behind a leaf no step can open: wrong length, missing, or in an unused slot."""
    P, m, n, out = net.P, net.P.m, H.n, []
    for i, how in enumerate(("too short", "too long", "missing", "unused slot filled", "longer than allowed")):
        g, t, unused = 0, int(rng.integers(n // 2, n)), how == "unused slot filled"
        # for the unused slot the value fault sits behind it (in the tail), so that the garbage is the first difference
        layer, ten = (0, P.by[(KV, 0, "yk")]) if unused else (min(1, m.L - 1), P.by[(COL, 1, "x1")])
        side, slot, _ = random_cheat(P, H.tokens, n, H.tr, KV, layer, g, t, ten, rng)
        rc, sig = net.receipt(side.tok, side.tree, n, prompt, request=bytes([0x60 + i]) * 32)
        make = side.make_tape

        def bad_tape(unit, layer, g_, t_, faulty=True):
            tp = make(unit, layer, g_, t_, faulty)
            i0 = ten.idx
            a, b = H.make_tape(unit, layer, g_, t_, False), None
            k = int(np.flatnonzero((tp.data[i0] != a.data[i0]).any(1))[0]) if how != "unused slot filled" else 0
            s = ten.base + k if how != "unused slot filled" else P.by[(COL, 1, "x2")].base   # layer 0 is not part of KV(0, ..)
            leaf = tp.leaf(s) if how != "unused slot filled" else b""
            b = {"too short": leaf[:-1], "too long": leaf + b"\0", "missing": b"", "unused slot filled": b"garbage", "longer than allowed": leaf + bytes(5000)}[how]
            sl, hs = (np.array(x) for x in tp.tree.levels[0])
            hb = np.frombuffer(T.keccak(b) if b else bytes(32), np.uint8)
            j = int(np.searchsorted(sl, s))
            if j < len(sl) and sl[j] == s:
                hs[j] = hb
            else:
                sl, hs = np.insert(sl, j, np.uint64(s)), np.insert(hs, j, hb, 0)
            tp.tree = T.Tree(1, P.D, sl, hs)
            tp.root, old = tp.tree.root, tp.leaf
            tp.leaf = lambda q, _s=s, _b=b, _o=old: _b if q == _s else _o(q)
            return tp
        side.make_tape = lambda *a_, **k_: setattr(side, "tape", bad_tape(*a_, **k_)) or side.tape
        D = Dispute(net, side, H, rc, sig)
        D.kind, late = None, how == "longer than allowed"
        try:
            fate = D.play(D.open_cell(slot))
        except RuntimeError as e:                 # the provider cannot publish such a leaf: his deadline passes
            assert late and "revealLeaves" in str(e)
            net.ch.warp(net.move + 1)
            D.tx("challenger", D.f.timeout(D.rh, D.pa, D.ca))
            fate, D.kind = D.outcome(), "timeout"
        out.append({"leaf": how, "fate": fate, "decided_by": D.kind})
        net.reset_provider(500 + i + int(rng.integers(1000)) * 10)
    return out


def deadlines(net, H, prompt):
    """S4: stop at every waiting state and let the deadline pass."""
    P, m, n, sc, out, acct = net.P, net.P.m, H.n, H.scheme, [], 200
    tau = sc.tau(n)
    slot = sc.slot_kv(tau, 0, 0, 0, 1)
    third = key(5).address
    for i, stop in enumerate(("reveal", "descend", "tape", "path", "leaves", "step")):
        rc, sig = net.receipt(H.tok, H.tree, n, prompt, request=bytes([0x40 + i]) * 32)
        D = Aimed(net, H, H, rc, sig).aim(slot, P.tail)
        loser = "provider" if stop in ("reveal", "tape", "path", "leaves") else "challenger"
        if stop == "path":
            D.open_cell(slot)
        elif stop == "reveal":
            D.tx("challenger", D.f.openTrace(rc, sig), net.cbond)
        else:
            stopper = {"descend": 1, "tape": 0, "leaves": 0, "step": 0}[stop]
            if stopper:
                D.tx("challenger", D.f.openTrace(rc, sig), net.cbond)
                h, b = 2 * H.tree.depth, D.bits(False, 2 * H.tree.depth)
                D.tx("provider", D.f.reveal(D.rh, D.ca, b"".join(H.tree.node((h - b) // 2, j) for j in range(1 << b))))
            elif stop == "tape":
                D.open_trace()
            else:
                class Stop(Exception):
                    pass
                real, want = D.tx, stop

                def tx(who, fn, value=0, label=None):
                    if (want == "leaves" and fn.fn_name == "revealLeaves") or (want == "step" and (label or fn.fn_name) == "step"):
                        raise Stop
                    return real(who, fn, value, label)
                D.tx = tx
                try:
                    D.play(D.open_cell(slot))
                except Stop:
                    pass
                D.tx = real
        phase = net.game.functions.states(D.key()).call()[4]
        early = net.ch.reverts(net.game.functions.timeout(D.rh, D.pa, D.ca), third, why="WrongPhase")
        net.ch.warp(net.move + 1)
        late = net.ch.reverts(D.f.descend(D.rh, D.pa, 0, bytes(32), b""), D.ca, why="WrongPhase") and net.ch.reverts(D.f.reveal(D.rh, D.ca, b""), D.pa, why="WrongPhase")
        ch0 = net.ch.w3.eth.get_balance(D.ca)
        net.ch.send(net.game.functions.timeout(D.rh, D.pa, D.ca), third)
        fate = D.outcome()
        gained = net.ch.w3.eth.get_balance(D.ca) - ch0
        ok = early and late and (fate == "slashed") == (loser == "provider") and (gained == net.cbond + net.bond * net.escrow.functions.REWARD_BPS().call() // 10000) == (loser == "provider")
        out.append({"waiting_for": stop, "phase": phase, "loser": loser, "early_timeout_rejected": early, "late_move_rejected": late, "fate": fate, "ok": ok})
        if fate == "slashed":
            acct += 1
            net.reset_provider(acct)
    return out


def payments(net, H, prompt):
    """Ed5, A7, A10: channel settlement, seed withheld, output demanded and revealed, output withheld."""
    c, e, n, w3 = net.ch, net.escrow.functions, H.n, net.ch.w3
    cl, pv, price, out = net.client, net.prov, 10 ** 15, {}
    out["openChannel_gas"] = c.send(e.openChannel(pv.address), cl.address, value=100 * price)["gasUsed"]
    vh = lambda total, ep=0: k256(abi_encode(["bytes32", "address", "address", "uint256", "uint256"], [VOUCHER_T, cl.address, pv.address, ep, total]))  # noqa: E731
    b0 = w3.eth.get_balance(pv.address)
    r1 = c.send(e.settle(cl.address, 40 * price, sign(cl, net.dom, vh(40 * price))), pv.address)
    paid = w3.eth.get_balance(pv.address) - b0 + r1["gasUsed"] * r1["effectiveGasPrice"]
    r2 = c.send(e.settle(cl.address, 60 * price, sign(cl, net.dom, vh(60 * price))), pv.address)
    out.update(settle_first_gas=r1["gasUsed"], settle_next_gas=r2["gasUsed"], paid_exact=paid == 40 * price,
               old_voucher_rejected=c.reverts(e.settle(cl.address, 50 * price, sign(cl, net.dom, vh(50 * price))), pv.address, why="Panic"),
               forged_voucher_rejected=c.reverts(e.settle(cl.address, 90 * price, sign(net.chal, net.dom, vh(90 * price))), pv.address, why="BadSignature"))
    # A7: the client never reveals the seed. Nothing the provider needs depends on it; a dispute without a wrong trace is lost.
    rc, sig = net.receipt(H.tok, H.tree, n, prompt, request=b"\x31" * 32)
    late = Aimed(net, H, H, rc, sig, chal_acct=net.client).aim(None, net.P.tail)
    fate = late.play(late.open_cell(H.scheme.slot_kv(H.scheme.tau(n), 0, 0, 0, 0)))
    out["seed_withheld"] = {"provider_paid": True, "client_dispute": fate, "slashed": bool(e.bonds(pv.address).call()[2])}
    # A10: output withheld or different: forced reveal of the committed one
    root, bal = net.P.root, w3.eth.get_balance
    rc, sig = net.receipt(H.tok, H.tree, n, prompt, request=b"\x32" * 32)
    fee = net.deposit_for(rc)
    first, rh = prompt >> 5, receipt_hash(rc, root)
    leaves = b"".join(H.tok.data[i].tobytes() for i in range(first, (n >> 5) + 1))
    left = T.tail_proof(H.tok, first)
    # somebody else signs the same receipt and demands first: must not get in the client's way
    puppet = key(8)
    c.send(e.deposit(), puppet.address, value=1)
    c.send(e.demandOutput(root, rc, sign(puppet, net.dom, rh)), puppet.address, value=fee)
    out["free_demand_rejected"] = c.reverts(e.demandOutput(root, rc, sig), cl.address, why="NotAllowed")
    out["demand_gas"] = c.send(e.demandOutput(root, rc, sig), cl.address, value=fee)["gasUsed"]
    bad = bytearray(leaves)
    bad[5] ^= 1
    out["false_output_rejected"] = c.reverts(e.revealOutput(root, rc, pv.address, bytes(bad), left), pv.address, why="BadOpening")
    out["short_output_rejected"] = c.reverts(e.revealOutput(root, rc, pv.address, leaves[:-128], left), pv.address, why="BadOpening")
    b0, b1 = bal(pv.address), bal(cl.address)
    r = c.send(e.revealOutput(root, rc, pv.address, leaves, left), pv.address)
    est, base = e.revealGas(rc).call()[0], w3.eth.get_block(r["blockNumber"]).baseFeePerGas
    out["provider_reimbursed"] = bal(pv.address) - b0 + r["gasUsed"] * r["effectiveGasPrice"] == est * base
    out["rest_returned"] = bal(cl.address) - b1 == fee - est * base
    out["reveal_gas_estimate"] = est
    ev = net.escrow.events.OutputRevealed().process_receipt(r)[0]["args"]["tokens"]
    got = np.frombuffer(ev, ">i4")[prompt - 32 * first:n + 1 - 32 * first]
    out.update(reveal_gas=r["gasUsed"], revealed_tokens_match=bool(np.array_equal(got, H.tokens[prompt:n + 1])))
    out["second_demand_rejected"] = c.reverts(e.demandOutput(root, rc, sig), cl.address, fee, why="NotAllowed")
    out["timeout_after_reveal_rejected"] = c.reverts(e.outputTimeout(root, rc, pv.address), cl.address, why="TooEarly")
    rc, sig = net.receipt(H.tok, H.tree, n, prompt, request=b"\x33" * 32)
    c.send(e.demandOutput(root, rc, sig), cl.address, value=fee)
    c.warp(net.move + 1)
    b0, b1 = bal(cl.address), bal(net.chal.address)
    r = c.send(e.outputTimeout(root, rc, pv.address), net.chal.address)          # a passer-by calls, the client is rewarded
    out["silent_provider_slashed"] = bool(e.bonds(pv.address).call()[2])
    out["reward_and_fee_to_the_client"] = bal(cl.address) - b0 == fee + net.bond * e.REWARD_BPS().call() // 10000 and bal(net.chal.address) < b1
    out["second_timeout_rejected"] = c.reverts(e.outputTimeout(root, rc, pv.address), cl.address, why="TooEarly")
    return out


def odd_calldata(net, H, prompt, rng):
    """A cheater encodes his moves in ways the contract accepts and a strict ABI decoder does not: byte strings in any
    order, gaps between them, garbage as padding. The challenger must still read them."""
    P, w3, strict = net.P, net.ch.w3, 0
    side, slot, _ = random_cheat(P, H.tokens, H.n, H.tr, KV, 1, 0, H.n // 2, P.by[(KV, 1, "V")], rng)
    rc, sig = net.receipt(side.tok, side.tree, H.n, prompt, request=b"\x36" * 32)
    D = Dispute(net, side, H, rc, sig)
    plain = D.tx

    def tx(who, fn, value=0, label=None):
        nonlocal strict
        if who != "provider":
            return plain(who, fn, value, label)
        data, abi = bytes.fromhex(fn._encode_transaction_data()[2:]), fn.abi
        args, k = raw_args(abi, data), len(abi["inputs"])
        head, tail, order = {}, b"", [i for i, a in enumerate(abi["inputs"]) if a["type"] == "bytes"]
        for i in rng.permutation(order):
            tail += rng.bytes(32 * int(rng.integers(3)) + 5)                          # a gap, not even word-aligned
            b = args[abi["inputs"][i]["name"]]
            head[i] = (32 * k + len(tail)).to_bytes(32, "big")
            tail += len(b).to_bytes(32, "big") + b + rng.bytes(-len(b) % 32 + 3)      # garbage as padding
        odd = data[:4] + b"".join(head.get(i, data[4 + 32 * i:36 + 32 * i]) for i in range(k)) + tail
        r = w3.eth.wait_for_transaction_receipt(w3.eth.send_transaction({"from": D.pa, "to": net.game.address, "data": odd, "gas": 5_000_000}))
        assert r.status == 1
        D.last = r
        D.gas["provider"] += r.gasUsed
        try:
            net.game.decode_function_input(odd)
        except Exception:                                      # noqa: BLE001  any refusal of the strict decoder
            strict += 1
        return r
    D.tx = tx
    return {"fate": D.play(D.open_trace()), "strict_decoder_fails": strict}


def hidden_calldata(net, H, prompt):
    """A provider whose account delegates to code could publish masked data. The game only takes plain transactions."""
    c, w3, pv = net.ch, net.ch.w3, net.prov
    hide = c.deploy("HiddenSender")

    def delegate(to):
        nonce = w3.eth.get_transaction_count(pv.address)
        t = {"chainId": w3.eth.chain_id, "nonce": nonce, "to": key(9).address, "value": 0, "gas": 200_000, "maxFeePerGas": 10 ** 11, "maxPriorityFeePerGas": 10 ** 9, "data": b"",
             "authorizationList": [pv.sign_authorization({"chainId": w3.eth.chain_id, "address": to, "nonce": nonce + 1})]}
        assert w3.eth.wait_for_transaction_receipt(w3.eth.send_raw_transaction(pv.sign_transaction(t).raw_transaction)).status == 1
    delegate(hide.address)
    rc, sig = net.receipt(H.tok, H.tree, H.n, prompt, request=b"\x35" * 32)
    D = Dispute(net, H, H, rc, sig)
    D.tx("challenger", D.f.openTrace(rc, sig), net.cbond)
    h = 2 * H.tree.depth
    fn = D.f.reveal(D.rh, D.ca, b"".join(kids_of(H.tree, 2, h, 0, D.bits(False, h))))
    data, mask = bytes.fromhex(fn._encode_transaction_data()[2:]), int.from_bytes(k256(b"mask"), "big")
    masked = bytes(x ^ y for x, y in zip(data, mask.to_bytes(32, "big") * (len(data) // 32 + 1)))
    me = w3.eth.contract(address=pv.address, abi=hide.abi)
    out = {"masked_rejected": c.reverts(me.functions.go(net.game.address, mask, masked), pv.address, why="HiddenCalldata"),
           "direct_but_delegated_rejected": c.reverts(fn, pv.address, why="HiddenCalldata")}
    delegate("0x" + "00" * 20)
    out["plain_accepted"] = not c.reverts(fn, pv.address)
    return out


def late_demand(net, H, prompt):
    """Outputs need not be kept for ever: a receipt older than the dispute window can neither be demanded nor disputed."""
    rc, sig = net.receipt(H.tok, H.tree, H.n, prompt, request=b"\x34" * 32)
    net.ch.warp(net.escrow.functions.window().call() + 1)
    return {"demand_rejected": net.ch.reverts(net.escrow.functions.demandOutput(net.P.root, rc, sig), net.client.address, net.deposit_for(rc), why="TooLate"),
            "dispute_rejected": net.ch.reverts(net.game.functions.openTrace(rc, sig), net.chal.address, net.cbond, why="BadReceipt")}


def channel_reuse(net):
    """A voucher of a closed channel is worthless in the next one; exit rules of the bond."""
    c, e, w3 = net.ch, net.escrow.functions, net.ch.w3
    cl, pv, price = key(6), net.prov, 10 ** 15
    vh = lambda total, ep: k256(abi_encode(["bytes32", "address", "address", "uint256", "uint256"], [VOUCHER_T, cl.address, pv.address, ep, total]))  # noqa: E731
    c.send(e.openChannel(pv.address), cl.address, value=10 * price)
    old = sign(cl, net.dom, vh(6 * price, 0))
    c.send(e.settle(cl.address, 6 * price, old), pv.address)
    early = c.reverts(e.reclaim(pv.address), cl.address, why="TooEarly")
    c.send(e.closeChannel(pv.address), cl.address)
    c.warp(14 * 86400 + 1)
    c.send(e.reclaim(pv.address), cl.address)
    c.send(e.openChannel(pv.address), cl.address, value=10 * price)
    replay = c.reverts(e.settle(cl.address, 6 * price, old), pv.address, why="BadSignature")
    fresh = not c.reverts(e.settle(cl.address, 6 * price, sign(cl, net.dom, vh(6 * price, 1))), pv.address)
    a0 = e.accepting(pv.address, net.bond).call()
    c.send(e.requestExit(), pv.address)
    open_to = lambda: e.disputable(pv.address).call({"from": net.game.address})  # noqa: E731
    a1, still = e.accepting(pv.address, net.bond).call(), open_to()
    soon = c.reverts(e.withdraw(), pv.address, why="TooEarly")
    c.warp(14 * 86400 + 1)
    c.send(e.withdraw(), pv.address)
    return {"early_reclaim_rejected": early, "replayed_voucher_rejected": replay, "new_voucher_accepted": fresh, "accepting_before_exit": a0,
            "not_accepting_during_exit": not a1, "still_disputable_during_exit": still, "early_withdraw_rejected": soon, "inactive_after_withdraw": not open_to()}


class Cheater(Provider):
    """Serves what one of the attacks of attacks.py produces: `make(prompt, gen)` returns (tokens, trace, ...)."""

    def __init__(self, m, scheme, root, make):
        super().__init__(m, scheme, root)
        self.make, self.memo = make, {}

    def run(self, prompt, gen):
        k = (bytes(prompt), gen)
        if k not in self.memo:
            r = self.make(prompt, gen)
            self.memo[k] = np.asarray(r[0][len(prompt):], np.int32), r[1]
        return self.memo[k]


def natural_cheaters(m, w4, layer, at, group=0):
    """The registered attacks as whole providers: name -> (program of the model he runs, make)."""
    from .attacks import QKV, continue_from, flip_attention, flip_row, full_trace, run_model, single_token
    L, own = m.L, lambda mx: Program(mx, encode=False)
    shift, one, qkv = (m.variant(x) for x in ([(m, (l + 1) % L) for l in range(L)], [(w4 if l == layer else m, l) for l in range(L)],
                                              [(w4, l, QKV) if l == layer else (m, l) for l in range(L)]))

    def drafted(p, gen):
        tk = run_model(w4, m, p, gen)[0]                # a cheap model's tokens, then an honest pass over them
        return tk, full_trace(m, tk, len(tk) - 1)
    return {"A1": (own(shift), lambda p, g: run_model(shift, m, p, g)), "A2": (own(w4), lambda p, g: run_model(w4, m, p, g)),
            "A3": (own(one), lambda p, g: run_model(one, m, p, g)), "A3q": (own(qkv), lambda p, g: run_model(qkv, m, p, g)),
            "A4": (None, lambda p, g: single_token(m, p, g, at)), "A4b": (None, lambda p, g: flip_row(m, "v2", p, g, at)),
            "A4c": (None, lambda p, g: flip_attention(m, p, g, at, group)), "A5": (None, drafted)}


def end_to_end(net, m, cheaters, prompt, gen, plan="D2", tries=400, acct=700, log=None):
    """Whole requests between a client and providers who cheat in the registered ways, or not at all. Every cheater meets
    two clients: one who relies on samples (up to `tries` requests with fresh seeds) and one who audits at once."""
    s, e, out, price = V2(m), net.escrow.functions, [], 10 ** 15
    buyer = Buyer(net, net.client, Client(m, s, plan, model_root=net.P.root))
    b = net.client.address
    for name, (Px, make) in {"honest": (None, None), **cheaters}.items():
        for by in ("sample", "audit"):
            net.reset_provider(acct)
            acct += 1
            pr = Provider(m, s, net.P.root) if make is None else Cheater(m, s, net.P.root, make)
            srv, addr = Server(net, net.prov, pr, Px, price), net.prov.address
            net.ch.send(e.openChannel(addr), b, value=(tries + 1) * price)
            srv.credit = tries                  # one cheater meets many fresh seeds; payment is not the subject here
            r, c, n = {"provider": name, "found_by": by}, None, 0
            while c is None and n < (tries if by == "sample" and make else 1):
                n += 1
                seed = b"seed %d" % n
                req, rs = buyer.order(prompt, gen, seed, n.to_bytes(32, "big"))
                tokens, rc, sig = srv.handle(req, rs, b)
                assert buyer.accept(req, tokens, rc, sig, addr), name
                if by == "audit":
                    c = buyer.claim(rc, tokens)
                    continue
                f, _ = buyer.examine(rc, tokens, srv.open(req.hash(), seed, plan))
                assert f.authentic, name
                c = buyer.claim(rc, tokens, f) if f.faults else None
            r["requests"] = n
            if c is None:
                srv.take(b, n * price, buyer.pay(addr, n * price))
                b0 = net.ch.w3.eth.get_balance(addr)
                g = srv.settle(b)
                r.update(claim=None, fate="paid" if net.ch.w3.eth.get_balance(addr) - b0 + g["gasUsed"] * g["effectiveGasPrice"] == n * price else "not paid")
            else:
                D, fate = buyer.dispute(c, rc, sig, srv.side(req.hash()))
                r.update(claim=c[0], fate=fate, step=D.kind, txs=len(D.txs), gas=sum(D.gas.values()), fault=str(f.faults[0]) if by == "sample" else None)
            out.append(r)
            if log:
                log(r)
    return out


def server_rules(net, m, prompt):
    """What a provider refuses, what a client refuses, and that a restart costs an honest provider nothing."""
    import tempfile
    from .parties import Refused
    s, e, b, pv = V2(m), net.escrow.functions, net.client, net.prov
    fresh = lambda store=None: Server(net, pv, Provider(m, s, net.P.root), store=store)  # noqa: E731
    srv, buyer, out = fresh(), Buyer(net, b, Client(m, s, "D2", model_root=net.P.root)), {}
    net.ch.send(e.openChannel(pv.address), b.address, value=3 * srv.price)

    def refused(why, f):
        try:
            f()
            return False
        except Refused as x:
            return str(x) == why

    def order(p, k, gen=4, **kw):
        req, sig = buyer.order(p, gen, b"%d" % k, k.to_bytes(32, "big"))
        for a, v in kw.items():
            setattr(req, a, v)
        return (req, sign(b, net.dom, req.hash())) if kw else (req, sig)
    for name, v in (("negative", -1), ("beyond_vocabulary", m.V), ("huge", 2 ** 31 - 1)):
        p = prompt.copy()
        p[5] = v
        req, _ = buyer.order(prompt, 4, b"x")
        req.prompt = p
        out["token_id_" + name] = refused("request", lambda: srv.handle(req, sign(b, net.dom, req.hash()), b.address))
    out["too_long"] = refused("request", lambda: srv.handle(*order(prompt, 1, gen=m.N), b.address))
    out["expired"] = refused("request", lambda: srv.handle(*order(prompt, 1, expiry=net.now() - 1), b.address))
    req, sig = order(prompt, 1)
    out["not_signed_by_buyer"] = refused("signature", lambda: srv.handle(req, sign(net.chal, net.dom, req.hash()), b.address))
    t, rc, rs = srv.handle(req, sig, b.address)
    out["accepted"] = buyer.accept(req, t, rc, rs, pv.address)
    out["bond_too_small"] = not Buyer(net, b, buyer.c, need=net.bond + 1).accept(req, t, rc, rs, pv.address)
    out["retry_same_bytes"] = srv.handle(req, sig, b.address)[2] == rs
    out["second_request_before_payment"] = refused("payment", lambda: srv.handle(*order(prompt, 2), b.address))
    out["voucher_of_a_stranger"] = refused("voucher", lambda: srv.take(b.address, srv.price, sign(net.chal, net.dom, b"\0" * 32)))
    srv.take(b.address, srv.price, buyer.pay(pv.address, srv.price))
    srv.handle(*order(prompt, 2), b.address)
    out["served_after_payment"] = True
    # restart without records: the client asks again, and both receipts are honest
    net.ch.warp(5)
    t2, rc2, rs2 = fresh().handle(req, sig, b.address)
    out["restart_not_slashable"] = rc2.time != rc.time and net.ch.reverts(e.equivocation(net.P.root, rc.fields(), rs, net.P.root, rc2.fields(), rs2), b.address, why="NotAllowed")
    # restart with records: same answer as before, and enough to win a dispute although the trace was never stored
    with tempfile.TemporaryDirectory() as d:
        f = os.path.join(d, "receipts.jsonl")
        net.ch.send(e.openChannel(pv.address), b.address, value=3 * srv.price)
        one = fresh(f)
        req, sig = order(prompt, 7, gen=8)
        t, rc, rs = one.handle(req, sig, b.address)
        two = fresh(f)
        out["record_bytes"] = os.path.getsize(f)
        out["restart_same_answer"] = two.handle(req, sig, b.address)[2] == rs
        out["restart_remembers_debt"] = refused("payment", lambda: two.handle(*order(prompt, 8), b.address))
        out["restart_opens"] = buyer.examine(rc, t, two.open(req.hash(), b"7", "D2"))[0].ok
        own = two.side(req.hash())
        D = Aimed(net, own, own, rc.fields(), rs, chal_acct=b).aim(None, net.P.tail)
        out["restart_wins_dispute"] = D.play(D.open_cell(s.slot_kv(s.tau(rc.rows), 0, 0, 0, 0))) == "kept"
    net.ch.send(e.closeChannel(pv.address), b.address)
    out["closing_channel"] = refused("payment", lambda: fresh().handle(*order(prompt, 3), b.address))
    return out


def equivocation(net, H, prompt, other_root):
    """A6 (iii): two receipts for one request."""
    r1, s1 = net.receipt(H.tok, H.tree, H.n, prompt, request=b"\x51" * 32)
    r2 = (r1[0], r1[1], other_root) + r1[3:]
    s2 = sign(net.prov, net.dom, receipt_hash(r2, net.P.root))
    e, c = net.escrow.functions, net.ch
    root, deny = net.P.root, lambda a, sa, b, sb: c.reverts(e.equivocation(root, a, sa, root, b, sb), net.client.address, why="NotAllowed")  # noqa: E731
    same = deny(r1, s1, r1, s1)
    r3, s3 = net.receipt(H.tok, H.tree, H.n, prompt, request=b"\x52" * 32)
    diff = deny(r1, s1, r3, s3)
    r4 = r1[:5] + (r1[5] + 77,)                              # an honest provider who lost his records signs again
    again = deny(r1, s1, r4, sign(net.prov, net.dom, receipt_hash(r4, root)))
    g = c.send(e.equivocation(root, r1, s1, root, r2, s2), net.client.address)["gasUsed"]
    return {"slashed": bool(e.bonds(net.prov.address).call()[2]), "gas": g, "one_receipt_twice_rejected": same, "two_requests_rejected": diff, "same_content_later_rejected": again}
