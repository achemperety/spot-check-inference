# The sentences of REPORT_GPU.md. Executed by render_report.py, whose names it uses.
f2, f3 = (lambda v: f"{v:.2f}"), (lambda v: f"{v:.3f}")
SESSIONS = [703, 1910, 426, 485, 1639, 1129, 1274, 1361, 1389, 2137, 3550, 1213, 60]          # length of the GPU sessions in seconds, from their logs; the tenth is the final run, the last a check of the card before the first
F |= {"COMMIT": "ded15b7", "HOURS": f"{sum(SESSIONS) / 3600:.1f}", "VLLM": FIN[0]["args"]["version"]}
STOP = "The effort ended by the registered rule: rounds 5 and 6, two in a row, gained less than 3% of J."
DEVS = "two, nos. 16 and 17 in `DEVIATIONS.md`, written before the final run: exact products on the FP16 tensor cores, and FP32 sums that are checked instead of emptied. No prediction, threshold or metric changed."
VL = m["vLLM FP16"]
i8 = {k: x["E2int8"][k] / VL[k] for k in "PDJ"}
ph = s["phases"]
smi = {k: [np.median([b["smi"][q][1] for b in FIN[0][k]]) for q in ("clock_mhz", "power_w", "temp_c")] for k in ("exact", "vllm")}
MACS = {"P": 32 * 256 * 22 * (2048 * (2560 + 2048 + 11264) + 5632 * 2048), "D": 32 * (22 * (2048 * (2560 + 2048 + 11264) + 5632 * 2048) + 2048 * 32000)}
BYTES = MACS["D"] / 32 * 1.25
gp, gd = sum(v for k, v in p.items() if k.startswith("gemm")), sum(v for k, v in d.items() if k.startswith("gemm"))
lim = [S(n, "limits_gpu0.json") for n in (5, 6)]
rate = lambda k, q: sorted(r[k][q] for r in lim)  # noqa: E731
blas, cpu = S(3, "blas_rates.json"), S(3, "cpu_hash.json")

F["VERDICT"] = f"""On a T4, exact serving that keeps and hashes every committed row takes **{f2(R16['P'])} times** as long as vLLM FP16 in prefill, **{f2(R16['D'])} times** in decode and **{f2(R16['J'])} times** for the whole job (R16). **V**
All 1,632 golden roots match bit for bit, on both cards. **V**

The registered mapping to FP8 puts this traffic into the zone {F['ZJ']}, prefill alone into {F['ZP']}, decode alone into {F['ZD']}; s is the gain that vLLM gets from FP8. **H**
The mapping is kind to the exact engine, because vLLM's decode is weak on this old card. A second estimate that does not use vLLM's times gives R8 of about {f2(F8['J'])} for this job and {f2(F8['P'])} for prefill alone (section 5), where 1.5 is the limit for "continue" and 1.9 the one for "stop". **H**
**I would make the FP8 measurement on an H100, and treat its outcome as open.**"""

fails, one_reason = [], [i for i in ("G1", "G4", "G7", "G8") if i in nfail]
if one_reason:
    fails.append(f"**{', '.join(one_reason)} fail for one reason: the exact prefill is faster than I predicted.** I had counted three int8 products per matrix product, as the task describes. The FP16 tensor cores compute the same exact integers in one "
                 f"(deviations 16 and 17). With int8 products only, R16 would be {f2(i8['P'])} in prefill, {f2(i8['D'])} in decode and {f2(i8['J'])} for the job. The error is in the favourable direction; the predictions were still wrong.")
for i in nfail:
    if i not in one_reason:
        fails.append(f"**{i} fails:** predicted {rows[i][2]}, measured {rows[i][4]}.")
F["FAILTEXT"] = "\n\n".join(fails) if fails else "No prediction failed."

F["TIMESTEXT"] = (f"Throughput on GPU 0: E2 {8192 / m['E2']['P']:,.0f} prompt tokens and {32 * STEPS / m['E2']['D']:,.0f} generated tokens per second; vLLM {8192 / VL['P']:,.0f} and {32 * STEPS / VL['D']:,.0f}. "
                  f"Every block on GPU 0 ran at {smi['exact'][2]:.0f} °C (median).")
b1 = [{k: med([FIN[1][w][i] if w == "vllm" else FIN[1][w][i]["E2"]])[k] for k in "PDJ"} for i in (0, 1) for w in ("exact", "vllm")]          # GPU 1, block by block
t1 = [FIN[1][w][i]["smi"]["temp_c"][1] for i in (0, 1) for w in ("exact", "vllm")]
def turns(n):  # noqa: E302
    """a later session: J of plain vLLM and of E2, the paired ratios, and vLLM as in the final run against plain vLLM"""
    q = S(n, "harness.json")["phases"]["with the exact engine"]
    e, v = (q["blocks"][k] for k in ("E2", "vLLM"))
    f = {"P": lambda b: np.median(b["P"]), "J": lambda b: np.median(b["J"]), "D": lambda b: np.median(b["J"]) - np.median(b["P"])}
    w = q["medians"]["vLLM, profiler configured, sampled"]
    return [f3(q["medians"][k]["J"]) for k in ("vLLM", "E2")] + [f2(float(np.median([f[k](a) / f[k](b) for a, b in zip(e, v)]))) for k in "PDJ"], (w["P against vLLM"] - 1, w["J against vLLM"] - 1)
T11, T12 = turns(11), turns(12)
F["TIMESTEXT"] += f"""

**My set-up did not slow vLLM down.** In the final run vLLM needed {f3(VL['J'])} s for the job; in the runs that chose it as the baseline, on other cards, {' and '.join(f3(j) for j in sorted(r['J'] for n in (5, 6) for r in S(n, 'vllm_choice.json') if r['version'] == FIN[0]['args']['version'] and r['variant'] == FIN[0]['args']['variant']))} s.
In two later sessions undisturbed vLLM took turns with vLLM as in the final run (profiler configured, clock sampled, exact engine loaded next to it). That set-up cost at most {pct(max(T11[1][0], T12[1][0]))} of P and {pct(max(T11[1][1], T12[1][1]))} of J, and no other condition tested more than 1.2%. The cards differ; R16 hardly does:

{table(["T4", "vLLM, J", "E2, J", "R16: P", "D", "J"], [
    ["Final run, GPU 0 (decides)", f3(VL["J"]), f3(m["E2"]["J"])] + [f2(R16[k]) for k in "PDJ"],
    [f"Final run, GPU 1, second pair of blocks, {t1[2]:.0f} °C", f3(b1[3]["J"]), f3(b1[2]["J"])] + [f2(b1[2][k] / b1[3][k]) for k in "PDJ"],
    ["Session 11, exploratory", *T11[0]], ["Session 12, exploratory", *T12[0]]])}

GPU 1 was still cool at first: its first exact block ran at {t1[0]:.0f} °C, vLLM's at {t1[1]:.0f} °C. That is why the medians over both pairs of blocks favour the exact engine there."""

assert 1.5 < F8["J"] <= 1.9                      # the paragraph below says so
F["ZONES"] = table(["Phase", "R16", "R16g", "R8, registered mapping", "Zone", "R8, second estimate"],
                   [[n, f2(v["R16"]), f2(v["R16g"]), f2(v["R8 at s = 1.6 (HYPOTHESIS)"]), v["zone"], f2(F8[k])] for (n, v), k in zip(Z.items(), "PDJ")])
F["SECOND"] = f"""**The second estimate does without vLLM's times.** The registered mapping assumes that the ratio carries over from a T4 to an H100. Two facts speak against that, both in the unfavourable direction:

- On an H100, exact FP16 products run at half the FP8 rate and read 1.25 times the bytes. On the T4 they run at the baseline's rate and read 0.63 times its bytes.
- vLLM's decode is far from what the T4 can do. My engine with ordinary FP16 products reads the same bytes as vLLM and decodes in {f2(x[PL]['D'])} s; vLLM needs {f2(VL['D'])} s.

So I take that engine and assume that FP8 halves the time of each matrix product and changes nothing else: {f3(f8['P'])} s for the prefill, {f3(f8['D'])} s for the decode, {f3(f8['J'])} s for the job. E2 against it gives the last column: this job would be in the band where only decode-heavy traffic is worth pursuing. The estimate keeps my integer norms, attention and activation; a floating-point server may be quicker there."""

F["LIMITS"] = f"""For this table every kernel is followed by a wait, about 4 µs each. Without waits the prefill takes {m['E2']['P'] * 1e3:.0f} ms and a decode step {m['E2']['D'] / STEPS * 1e3:.2f} ms.

**The power limit decides.** The exact engine draws {ph['prefill']['power_w']:.0f} W in prefill and {ph['decode']['power_w']:.0f} W in decode, of 70 W allowed, and the clock settles at {ph['prefill']['clock_mhz']:.0f} and {ph['decode']['clock_mhz']:.0f} MHz, of 1,590 possible. vLLM draws {smi['vllm'][1]:.0f} W as well. **V**
Every joule counts, whichever unit spends it: fewer instructions and fewer loads per product helped, reading ahead to keep the memory busy did not. The prefill's products run at {MACS['P'] / gp * 1e3 / 1e12:.1f} T/s; NVIDIA's own FP16 library
reached {blas['fp16 N=8192']['T_MAC_per_s']:.1f} in another session. In decode, reading the weights alone takes {BYTES / rate('memory read', 'TB_per_s')[-1] / 1e9:.1f} to {BYTES / rate('memory read', 'TB_per_s')[0] / 1e9:.1f} of the {m['E2']['D'] / STEPS * 1e3:.1f} ms per step. **V**

{table(["What this card type sustains on its own", "Rate", "The exact engine"], [
    ["FP16 tensor cores, operands in registers", f"{rate('tensor cores, FP16', 'T_MAC_per_s')[0]:.0f} to {rate('tensor cores, FP16', 'T_MAC_per_s')[-1]:.0f} T products/s", f"{MACS['P'] / gp * 1e3 / 1e12:.1f} T/s in the prefill's matrix products"],
    ["cuBLAS in FP16, the same shapes", f"{blas['fp16 N=8192']['T_MAC_per_s']:.1f} T products/s in prefill, {blas['fp16 N=32']['seconds'] * 1e3:.1f} ms per decode step", f"{gd:.1f} ms per decode step"],
    ["Reading memory, nothing else", f"{rate('memory read', 'TB_per_s')[0] * 1e3:.0f} to {rate('memory read', 'TB_per_s')[-1] * 1e3:.0f} GB/s", f"{BYTES / gd * 1e3 / 1e9:.0f} GB/s of weights in the decode's matrix products"],
    ["Starting a kernel", f"{rate('empty kernel, 128 blocks', 'us_per_launch')[0]:.1f} to {rate('empty kernel, 128 blocks', 'us_per_launch')[-1]:.1f} µs", "181 kernels per decode step"],
    ["Hashing on Kaggle's 4 CPU cores", f"{cpu['seconds_per_job_of_32']:.2f} s per job", f"{sum(v[0] for k, v in job.items() if k in ('leaf_kv', 'leaf_o', 'nodes')) * 1e3:.0f} ms on the GPU, so it stays there"]])}

Those rates come from other sessions, and two T4s are not equally fast: the same kernels held 690 MHz on one card and 810 on another, at the same temperature. Only ratios taken in turns on one card can be trusted to a few percent."""

# ---- the kernel log
AB = {n: S(n, "ab.json") for n in (7, 8, 9)}
def pair(n, new):  # noqa: E302
    """medians of a version and of the one before it, which took turns with it, and the median of the paired ratios"""
    e = AB[n]["medians"]
    return e[list(e)[list(e).index(new) - 1]], e[new], e[new]["J_ratio"] - 1
def cell(q): return " / ".join(f3(q[k]) for k in "PDJ")  # noqa: E302,E704
rr = [["0", "K and V cache packed to 12 and 10 bits", "1.545 / 2.904 / 4.449", "1.530 / 2.855 / 4.384", "−1.5%", "3, not in turns"],
      ["1", "First version on the card (int8 products); then the weights of the next 64 columns loaded ahead, and a kernel shape per matrix", "1.357 / 2.722 / 4.079", "1.344 / 1.558 / 2.903", "−28.8%", "2, not in turns"]]
for r_no, what, n in (("2", "Exact products on the FP16 tensor cores instead of three int8 products; small matrices split over their columns; a decode attention that keeps a row in one block", 7),
                      ("3", "Operands of 64 columns loaded at once in decode; one 16-byte load per lane; cheaper norm", 7),
                      ("4", "Short way out of a block: four results per store, right shifts only; two tiles of rows per warp in decode", 7),
                      ("5", "A sixth fewer instructions in the attention; loads without look-ahead", 8),
                      ("6", "Prefill products whose FP32 sums are watched, not emptied: twice the tiles per warp, fewer loads per product", 9)):
    o_, n_, g_ = pair(n, f"round {r_no}")
    rr.append([r_no, what, cell(o_), cell(n_), sgn(g_), str(n)])
F["ROUNDS"] = f"""Seconds P / D / J of E2 on GPU 0. Every variant tried is recorded in `results/gpu/session*/`; each session has a README.

{table(["Round", "Change", "Before", "After", "J", "Session"], rr)}

- From session 7 on, versions took turns on one card. Session 6 had shown why: the clock depends on the temperature (810 MHz at 78 °C, 765 at 81 °C).
- Tried and dropped: the library's matrix-load instruction, other chunk sizes, more warps per head group, reading the next matrix ahead, four tiles of rows per warp in decode (kept for the lm head only).
- {STOP}

**Why FP16 tensor cores give exact integers.** A 10-bit integer is an exact FP16 number. The product of two is an exact FP32 number of at most 2^18, and an FP32 sum stays exact while no partial sum passes 2^24, in any order of addition. The
Cauchy-Schwarz bound √Σw² · √Σx² over the columns ahead limits every such partial sum. The kernels take it from the weights and from each token's norm, and either empty the FP32 sums into int32 in time, or check that they are small enough
for the next columns. A CPU emulator runs the same source and stops at any product that could round in some order. With ten deliberately wrong bounds the tests failed ten times (`gpu/mutants.py`). **V**"""

# ---- the baseline
vb = [(5, r) for r in S(5, "vllm_choice.json")] + [(6, r) for r in S(6, "vllm_choice.json") if r["variant"].get("eager")]
def says(v):  # noqa: E302
    v = dict(v)
    return ", ".join([{"FLASHINFER": "FlashInfer attention", "TRITON_ATTN": "Triton attention", None: "default attention"}[v.get("backend")], "prefill in one step" if v.get("mnbt") else "default chunks"]
                     + (["CUDA graphs off"] if v.get("eager") else []) + (["async scheduling"] if v.get("async") else []))
bl = sorted(([r["version"], says(r["variant"]), f3(r["P"]), f3(r["D"]), f3(r["J"]), str(n)] for n, r in vb if "J" in r), key=lambda r: float(r[4]))
bl.append(["0.35.0", "default attention, prefill in one step, CUDA graphs off", "1.152", "4.811", "5.963", "2"])
F["NVARIANTS"] = str(len(bl))
F["BASELINE"] = f"""Registered rule: the newest release that runs unpatched and up to two older ones, CUDA graphs on or off, prefill in one step or in default chunks; the shortest whole job wins.

{table(["vLLM", "Variant", "P", "D", "J", "Session"], bl)}

- 0.35.0 is the newest release. On this GPU type it refuses FlashInfer attention (its source calls FlashInfer broken on Turing for now) and falls back to Triton, and it runs Llama through its Transformers backend.
- In 0.18.1 FlashInfer works here: all 128 tokens equal those of the Triton variant in 28 of 32 requests and those of 0.35.0 in 29. Between any two releases or attention backends it is 26 to 30.
- vLLM ran unpatched. The linker got a folder with a link to `libcuda.so`, which Kaggle's image has only under its versioned name.
- 30 of the 32 first tokens equal those of the integer model: both systems run the same model."""

F["H100"] = f"""{table(["Measure", "Why", ""], [
    ["A new locked pre-registration", "The limits of section 9 of `REPORT.md`, 1.5 and 1.9, then apply directly", ""],
    ["All golden roots on that card, before any timing", "First test on another GPU generation. The source compiles unchanged for `sm_90`; it has not run there", "V: compiles. H: equal roots"],
    ["vLLM in FP8 on the same card, newest release, same prompts", "It gives R directly and replaces section 5", ""],
    ["A model of 7B or more, with golden roots from the CPU engine", "TinyLlama would measure launches: reading its 1.29 GB takes 0.4 ms per step at 3.35 TB/s, and starting 181 kernels at 2.4 µs takes as long", "H"],
    ["Batches of 32, 128 and 512", "By data-sheet rates exact decode reads 1.25 times the bytes of FP8 up to about 185 requests at once, and needs twice the time from about 295", "H"],
    ["Prefill and decode apart, two traffic mixes", "In prefill the exact products run at half the FP8 rate at best, which alone is beyond the stop limit of 1.9. The verdict depends on the mix", "H"],
    ["A kernel round for that card", "50 MB of L2 cache instead of 4, and 700 W instead of 70, change the best shapes", "H"],
    ["int8 next to FP16 products", "int8 runs at the FP8 rate there; three int8 products cost 1.5 times one in FP16", "H"],
    ["Hashing again", "It has to keep up with serving that is 10 to 20 times as fast", "H"]])}"""

F["CAVEATS"] = f"""- **Determinism across GPU generations is still untested: all cards are Tesla T4.** Kaggle gave each session two other cards; over all sessions the golden roots matched on 16 different T4s. That no step rounds is a reason to expect equal roots on other types (**H**), not evidence.
- **FP8 was not measured;** a T4 has none. Section 5 is an extrapolation.
- One model, one job shape, greedy decoding, equal prompt lengths, a fixed batch. The exact engine has no scheduler; vLLM's host code costs {pct(VL['J'] / FIN[0]['vllm_busy']['J']['busy']['sum'] - 1, 0)} of the job here.
- The integer model's agreement with the float model was not measured again.
- Not timed: copying the captured rows to the host, 28 MB per request, for a provider who keeps them instead of computing them again.
- **Session 4 failed and timed nothing.** The driver refused two new kernels that did not fit the card, my code did not notice, and the tests read old results. They reported the differences; now every launch is checked. Session 11 spent 40 minutes, a seventh of all GPU time, waiting for an installation from PyPI.
- Deviations of this stage: {DEVS}
- All 15 Kaggle kernels are private: without a login their pages answer 404. No dataset was made, nothing was published, no paid service was used."""

F["REPRO"] = """| Step | Command |
| --- | --- |
| Tests without a GPU | `gpu/README.md`: build the emulator, then `gpu/test_kernels.py`, `gpu/test_roots.py --tiny`, `gpu/mutants.py` |
| A private Kaggle session | `python gpu/kaggle/build.py DIR SLUG 10_final.json --user KAGGLE_USER --gpu --internet --no-dataset --export --kernel-source intllm-verify-prepare`, then push `DIR` |
| Verdicts, tables, this report | `python gpu/evaluate.py && python gpu/tables.py && python gpu/render_report.py` |

Final run: `results/gpu/*.json`. Exploratory sessions: `results/gpu/session*/`."""
