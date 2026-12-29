# spotzk: zero-knowledge spot-check proofs for integer LLM inference

A provider commits to the keys and values of every token position of a request while serving it; a position is drawn after the
commitment; the provider proves that position's whole computation (all 22 layers of the bit-exact integer TinyLlama-1.1B,
attention over every earlier position included) in zero knowledge, so the weights stay hidden. One such proof can also be checked
on chain through an ERC-8535 adapter.

- `PREREGISTRATION.md` — predictions and thresholds, written before the code; never edited.
- `DEVIATIONS.md` — every departure from it.
- `PROTOCOL.md` — the protocol as built, threat model, soundness and zero-knowledge arguments.
- `REPORT.md` — results against the pre-registration, answers to the design questions, extrapolation, kill criteria.
- `docs/REVIEW.md` — the soundness and zero-knowledge review by a separate AI agent, of an earlier commit (`429012c`); PROTOCOL.md 11 says what changed.

## Layout

| Path | What |
| --- | --- |
| `prover/` | C++ prover and verifier (one script for both sides): field and transcript (`kb.h`, `code.h`), circuit and witness (`circuit.h`, `witness.h`), LogUp-GKR (`gkr.h`), sumchecks and claims (`proto.h`, `run.h`), polynomial commitment, inner levels, registration (`open.h`, `levels.h`, `commit.h`, `register.h`), weight pass (`pass.h`, `fastpass.h`), C interface (`capi.cpp`) |
| `py/spotzk/` | Python driver: parameter sets and `security()` (`core.py`), request flow and challenges (`protocol.py`), chain driver (`chain.py`) |
| `contracts/src/` | Solidity: `SpotAdapter` (ERC-8535 adapter: transcript, openings, inner levels), `SpotAlgebra` + `SpotAlgebra2` (claim arithmetic), `SpotShape`/`Shape` (layout from public integers), `SpotCheck` (example consumer: commit, open the seed, prove a drawn position), `erc8535/` (reference implementation, unmodified, CC0) |
| `tests/` | `test_proofs.py` (honest proofs), `test_attacks.py` (false statements, tampered proofs, cheating provers), `test_zk.py` (masking, budgets, uniformity), `test_chain.py` (Solidity against the native verifier on anvil, gas under the EIP-7825 cap); `fixtures/` (chain-profile proofs) |
| `bench/` | the measurements of REPORT.md; results in `bench/results/*.json` |
| `tools/` | `random_model.py` (random-weight models of the same family), `chain_fixtures.py`, `report_tables.py` (results table from the JSON files), `extrapolate.py` (X3 and the extrapolation to larger models), `sampling.py` (columns per request for a detection target, and their cost) |
| `third_party/intllm-verify/` | the prototype this builds on: integer engine, exporter, recompute-based protocol. Unchanged but for eleven files fixed after publication, see [HISTORY.md](../HISTORY.md#2026-12-24-and-29-eighteen-defects-fixed) |

## Set-up

Linux on x86-64 with AVX-512 (F, BW, DQ) and VAES (AMX is used when present), g++ ≥ 13, Python 3.11+ with numpy, pytest, web3, pycryptodome; Foundry
(`forge`, `anvil` 1.7) and solc 0.8.28, on `PATH` or in `~/tools/bin` with `FOUNDRY_SOLC` set. The tests need only the 4.6 MB test
model in `data/tiny/` (included). The benchmarks need the integer TinyLlama-1.1B in `data/real/` (`tinyllama.imodel`,
`tinyllama_w4.imodel`, `tokens.npz`, made with `integer-llm-fidelity`'s exporter) and about 40 GB of disk for its weight codeword.

## Commands

```
make test        # build the library and the contracts, run every test (about 4 minutes on 2 cores, build included)
make bench       # every measurement of REPORT.md (several hours on 2 cores), then the tables
make tables      # only the tables, from bench/results/*.json: table.md, extrapolation.md, sampling.md
```

Two parameter sets share one weight commitment and every request commitment: `real` (client profile: rate 1/4, 16-bit grinding)
and `real-chain` (chain profile: rate 1/16 for the prover's own matrices, 28-bit grinding, about 310 KB).
