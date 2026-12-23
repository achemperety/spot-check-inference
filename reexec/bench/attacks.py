"""A1 to A6 and A8, A10 (off-chain part): cheating providers on four prompts, T = 128, both schemes."""
from common import *
from ivl.attacks import *
from scipy.stats import beta

PROMPTS = [0, 20, 50, 90]
ORDER = ("A1", "A2", "A3", "A3q", "A4", "A4b", "A4c", "A5")


def ci(k, n):
    return [float(beta.ppf(.025, k, n - k + 1)) if k else 0.0, float(beta.ppf(.975, k + 1, n - k)) if k < n else 1.0]


def main():
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 10000
    m, tok = load_real()
    w4 = IntModel(os.path.join(DATA, "tinyllama_w4.imodel"), m.lib)
    dr = np.load(os.path.join(DATA, "draft96.npz"))
    draft = {int(i): d.astype(np.int32) for i, d in zip(dr["idx"], dr["draft"])}
    rng, L = np.random.default_rng(11), m.L
    schemes = {"v1": V1(m), "v2": V2(m)}
    plans = {"v1": ("D", "S"), "v2": ("D2", "S2")}
    res = {s: {a: [] for a in ORDER} for s in schemes}
    for pi in PROMPTS:
        p = prompt_for(tok, 128, pi)
        lay, lay2, at = int(rng.integers(L)), int(rng.integers(L)), int(rng.integers(3, 28))
        make = {
            "A1": lambda s: run_model(m.variant([(m, (l + 1) % L) for l in range(L)]), m, p, GEN),
            "A2": lambda s: run_model(w4, m, p, GEN),
            "A3": lambda s: run_model(m.variant([(w4 if l == lay else m, l) for l in range(L)]), m, p, GEN),
            "A3q": lambda s: run_model(m.variant([(w4, l, QKV) if l == lay2 else (m, l) for l in range(L)]), m, p, GEN),
            "A4": lambda s: single_token(m, p, GEN, at),
            "A4b": lambda s: flip_row(m, s, p, GEN, at),
            "A4c": lambda s: flip_attention(m, p, GEN, at, int(rng.integers(4))),
            "A5": lambda s: (np.concatenate([p, draft[pi]]), full_trace(m, np.concatenate([p, draft[pi]]), 127))}
        for a in ORDER:
            shared = None
            for s, sc in schemes.items():
                r = make[a](s) if a == "A4b" or shared is None else shared
                shared = r
                if r is None:
                    print(pi, a, s, "no flip found", flush=True)
                    continue
                tk, tr = np.asarray(r[0], np.int32), r[1]
                n = len(tk) - 1
                lab = label(m, s, tr, tk, n)
                tree, tt = sc.commit(tr, n), token_tree(tk)
                rc = Receipt(k256(b"req", bytes([pi])), tt.root, tree.root, n, 96)
                row = {"prompt": pi, "bad_units": {k: int((~v).sum()) if k != "O" else int((~v[95:n]).sum()) for k, v in lab.items()}}
                if a in ("A3", "A3q"):
                    row["layer"] = lay if a == "A3" else lay2
                for plan in plans[s]:
                    hit = agree = 0
                    for i in range(N):
                        u = plan_units(plan, m, rc, Draws(b"%d" % i, rc))
                        c = caught(lab, u)
                        hit += c
                        if i < 5:                       # the real verifier on real openings
                            ok = sc.verify(tree.root, n, u, tk, sc.open(tree, tr, n, u, tk))
                            assert ok == (not c), (a, s, plan, i)
                            agree += 1
                    row[plan] = {"p_exact": float(exact_ps(lab, plan, 96, n)), "hits": hit, "n": N, "end_to_end_agree": agree}
                if pi == PROMPTS[0]:                    # full re-execution catches every one of them
                    row["reexecution_rejects"] = not Client(m, sc, plans[s][0]).reexecute(rc, tk)
                res[s][a].append(row)
                print(pi, a, s, row["bad_units"], {q: (round(row[q]["p_exact"], 5), row[q]["hits"] / N) for q in plans[s]}, row.get("reexecution_rejects", ""), flush=True)
    out = {"per_prompt": res, "summary": {}}
    for s in schemes:
        for a in ORDER:
            rows = res[s][a]
            for q in plans[s]:
                k, nn = sum(r[q]["hits"] for r in rows), sum(r[q]["n"] for r in rows)
                ps = float(np.mean([r[q]["p_exact"] for r in rows]))
                out["summary"][f"{a}/{q}"] = {"p_s": ps, "freq": k / nn, "ci95": ci(k, nn), "p_with_q": 1 - (1 - ps) * 0.95, "prompts": len(rows)}
    # A5 on 16 prompts
    b = []
    for i, d in draft.items():
        tk = np.concatenate([tok[i][:96], d])
        tr = Trace(m, 127, x=False, ext=False)
        tr.forward(tk[:127], F_NO_LM)
        b.append(int((m.lm_argmax(np.ascontiguousarray(tr.HF[95:127])) != tk[96:128]).sum()))
    out["A5_16_prompts"] = {"mismatches_of_32": b, "rate": sum(b) / (32 * len(b)), "p_s_D": float(np.mean([1 - comb(32 - x, 4) / comb(32, 4) for x in b])), "p_s_S": float(np.mean([x > 0 for x in b]))}
    print("A5 on 16 prompts", out["A5_16_prompts"], flush=True)
    # A6: grinding
    g = {}
    for s, a, plan in (("v1", "A3", "D"), ("v2", "A3q", "D2")):
        tk, tr = run_model(m.variant([(w4, l) if l == 9 and a == "A3" else (w4, l, QKV) if l == 9 else (m, l) for l in range(L)]), m, prompt_for(tok, 128, 0), GEN)
        lab, base = label(m, s, tr, tk, 127), None
        base = float(exact_ps(lab, plan, 96, 127))
        mk = lambda root: Receipt(b"\1" * 32, b"\2" * 32, root, 127, 96)  # noqa: E731
        ev = 0
        for i in range(1000):                           # (i) strawman: challenge = H(root, provider's salt), 64 tries
            ev += any(not caught(lab, plan_units(plan, m, mk(k256(b"r%d" % i)), Draws(b"salt%d" % j, mk(k256(b"r%d" % i))))) for j in range(64))
        hit = 0
        for i in range(10000):                          # (ii) real protocol: best of 64 roots against guessed seeds, then the true seed
            for j in range(64):
                rc = mk(k256(b"cand%d-%d" % (i, j)))
                if not caught(lab, plan_units(plan, m, rc, Draws(b"guess%d" % i, rc))):
                    break
            hit += caught(lab, plan_units(plan, m, rc, Draws(b"true%d" % i, rc)))
        g[s] = {"attack": a, "plan": plan, "p_s": base, "strawman_evasion": ev / 1000, "real_detection": hit / 10000, "difference": hit / 10000 - base}
        print("A6", s, g[s], flush=True)
    out["A6"] = g
    # A8: malformed openings, 8 classes x 100; honest trace
    p = prompt_for(tok, 128, 0)
    tk, tr = run_model(m, m, p, GEN)
    tk2, tr2 = run_model(m, m, prompt_for(tok, 128, 20), GEN)
    names = ["row bit", "path bit", "truncated", "extended", "two hashes swapped", "opening of other units", "opening of another request", "valid code, wrong value"]
    out["A8"] = {}
    for s, sc in schemes.items():
        tree, treeb = sc.commit(tr, 127), sc.commit(tr2, 127)
        cnt = [0] * 8
        for i in range(100):
            rc = Receipt(b"\3" * 32, token_tree(tk).root, tree.root, 127, 96)
            u, u2 = (plan_units(plans[s][0], m, rc, Draws(b"m%d-%d" % (i, z), rc)) for z in (0, 1))
            op = sc.open(tree, tr, 127, u, tk)
            np_ = 32 * len(tree.prove(np.arange(1)))    # any lower bound works: the last 32 bytes are always a path hash
            rows = len(op) - 32
            def flip(b, lo, hi):
                b = bytearray(b); b[int(rng.integers(lo, hi))] ^= 1 << int(rng.integers(8)); return bytes(b)
            x, y = op[-32:], op[-64:-32]
            wrong = tr.O if s == "v2" else tr.X
            cells = [z for z in u if z[0] in ("C", "PM")][0]
            key_ = (int(rng.integers(L)), cells[1]) if s == "v2" else ((cells[2] - 1, cells[1]) if cells[2] else (cells[2], cells[1]))
            arr = tr.O if s == "v2" or cells[2] == 0 else tr.X
            j = int(rng.integers(2048)); old = int(arr[key_][j]); arr[key_][j] = old - 1 if old > 0 else old + 1
            lie = sc.open(tree, tr, 127, u, tk); arr[key_][j] = old
            muts = [flip(op, 0, 2000), flip(op, len(op) - 64, len(op)), op[:-int(rng.integers(1, 33))], op + rng.bytes(32), op[:-64] + x + y,
                    sc.open(tree, tr, 127, u2, tk), sc.open(treeb, tr2, 127, u, tk2), lie]
            for c, b in enumerate(muts):
                cnt[c] += not sc.verify(tree.root, 127, u, tk, b)
            if i < 3:
                assert sc.verify(tree.root, 127, u, tk, op)
        out["A8"][s] = dict(zip(names, cnt), total=sum(cnt))
        print("A8", s, out["A8"][s], flush=True)
    # A10: a different output than the committed one, checked by the client before anything else
    c = Client(m, schemes["v2"], "D2"); req = c.request(p, GEN, b"z"); rc = Receipt(req.hash(), token_tree(tk).root, b"\0" * 32, 127, 96)
    assert c.accept(req, tk, rc)
    r = 0
    for i in range(1000):
        t = tk.copy(); j = int(rng.integers(96, 128)); t[j] = (t[j] + int(rng.integers(1, 31999))) % 32000; r += not c.accept(req, t, rc)
    out["A10_offchain"] = {"tries": 1000, "rejected": r}
    print("A10", out["A10_offchain"], flush=True)
    save("attacks", out)


main()
