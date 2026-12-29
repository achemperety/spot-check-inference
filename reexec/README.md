# intllm-verify

Prototype: verifiable inference of the integer TinyLlama-1.1B by commitments, sampled recomputation, full re-execution of a
share of requests, and an on-chain dispute that ends in one integer step.

| Read | For |
| --- | --- |
| `REPORT.md` | Results against the pre-registration, attacks, efficiency, extrapolation, kill criteria |
| `REPORT_GPU.md` | Speed of exact serving against vLLM FP16 on a Tesla T4: results against the second pre-registration |
| `SPEC.md` | Protocol, threat model, bond formula, dispute game |
| `PREREGISTRATION.md`, `PREREGISTRATION_GPU.md`, `DEVIATIONS.md` | What was predicted, and every departure from it with its reason. The first two are never edited |
| `results/RESULTS.md`, `results/ITERATIONS.md` | Generated tables; raw numbers in `results/final/*.json`, those of the first complete run in `results/first_run/` |

## Set-up

Linux on x86-64 with gcc, g++, clang, Python 3.11 or newer, Node. AVX-512 (VNNI, VBMI) and AMX are used if present; everything also runs, slowly, on plain SSE2.

```bash
pip install numpy scipy cffi pytest tokenizers==0.23.3 web3 pycryptodome
mkdir -p ~/tools/bin && cd ~/tools
npm install --no-audit --no-fund @foundry-rs/forge @foundry-rs/anvil @foundry-rs/cast      # 1.7.1 was used
for b in forge cast anvil; do ln -sf ../node_modules/@foundry-rs/$b-linux-amd64/bin/$b bin/$b; done
curl -sSL -o solc-0.8.28 https://github.com/ethereum/solidity/releases/download/v0.8.28/solc-static-linux && chmod +x solc-0.8.28
```

The Python code finds `forge` and `anvil` on the PATH or in `~/tools/bin`, and the compiler in `~/tools/solc-0.8.28` or where
`FOUNDRY_SOLC` points.

## Run

```bash
make test          # one command: builds everything, exports a tiny random model, runs all tests (about two minutes)
make export-real   # exports the 1.1B model; needs MODEL=<dir with model.safetensors, config.json, tokenizer.json>
make matrix        # repeats every measurement, then writes RESULTS.md, ITERATIONS.md, SPEC.md, REPORT.md (about 35 minutes, 15 GB of memory)
make report        # only the last part, from the JSON files in results/final
```

Exported models go to `data/real`; set `IVL_DATA` to keep them elsewhere. `make export-real` expects TinyLlama-1.1B-Chat-v1.0 at revision `fe8a4ea1ffedaf415f4da2f062534de366a451e6`; the SHA-256 of
`model.safetensors` is `6e6001da2106d4757498752a021df6c2bdc332c650aae4bae6b0c004dcf14933`.

## Layout

| Path | Content |
| --- | --- |
| `engine/` | `engine.c` inference, kernels, Freivalds helpers; `keccak.c`; `commit.c` leaf packing, trees, Rice code |
| `py/ivl/` | `engine` binding; `v1`, `v2` schemes; `protocol`; `attacks`; `program`, `tape` dispute program and step reference; `game` one dispute; `parties` provider and client with keys and a chain; `scenarios`, `fuzz` hostile behaviour; `freivalds` light client |
| `contracts/src/` | `StepVM`, `IntStepAdapter`, `DisputeGame`, `Escrow`, `Receipts`; `erc8535/` is third-party reference code, unmodified |
| `tests/`, `bench/` | Tests on the tiny model; measurements on the real one |
| `gpu/` | The CUDA port, its emulator and tests, the Kaggle jobs, the GPU evaluation; see `gpu/README.md` |
| `third_party/` | Vendored harness |

`REPORT.md` and `SPEC.md` are generated: edit `docs/*.tmpl.md` and run `make report`. `REPORT_GPU.md` comes from `gpu/render_report.py`.

For a local devnet only. The contracts are not audited; section 6 of the report shows why that matters. Default anvil accounts, no real keys.

Own code: MIT. `contracts/src/erc8535`: CC0-1.0. `third_party/integer-llm-fidelity`: MIT for code, CC BY 4.0 for texts and results. `contracts/lib/forge-std`: MIT or Apache-2.0.
