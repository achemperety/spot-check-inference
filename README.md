# spot-check-inference

Check that a provider ran the language model it promised, by checking one random token position.

1. While serving, the provider commits to the keys and values of every position.
2. A random position is drawn after the commitment.
3. That position's whole computation is checked against the committed model.

| Part | Weights | How the position is checked |
| --- | --- | --- |
| [`zk/`](zk/README.md) | hidden | the provider proves it in zero knowledge; a client or a Solidity contract verifies the proof |
| [`reexec/`](reexec/README.md) | open | the client recomputes it; a dispute game on chain settles disagreements |

`reexec/` was developed as intllm-verify and `zk/` as spotzk.

> **Warning.** This is a research prototype. It is not audited, no human cryptographer has reviewed it, and it must not be used with real funds. The code was written by AI agents (Claude) under my direction.

## Results

Model: TinyLlama-1.1B in a bit-exact integer form.

| Measurement | Result | Source |
| --- | --- | --- |
| Proving one position of a 128-token request, 2 CPU cores | 0.677 s, 0.284 of the request's CPU serving time | [report](zk/REPORT.md), [raw](zk/bench/results/proving.json) |
| Proof size | 379 KB | [raw](zk/bench/results/proving.json) |
| Client check, one thread | 7.6 ms | [raw](zk/bench/results/verify1.json) |
| Proof check in one transaction, local devnet | 16.14-16.19 M gas | [raw](zk/bench/results/gas.json) |
| Re-execution dispute, local devnet | 1.06 M gas in 21 transactions | [report](reexec/REPORT.md), [raw](reexec/results/final/chain.json) |
| Exact serving with commitment on a T4, against vLLM FP16 | 0.67 of the time | [report](reexec/REPORT_GPU.md), [raw](reexec/results/gpu/verdicts.json) |

Predictions and thresholds were written down before the measurements: [zk](zk/PREREGISTRATION.md), [reexec](reexec/PREREGISTRATION.md), [GPU](reexec/PREREGISTRATION_GPU.md). [HISTORY.md](HISTORY.md) says what the dates are worth.

## Limits

- **Proving is slow next to GPU serving.** A proof takes roughly 15 times as long as one request in a batch of 32 on a T4: 0.85 s, estimated on 2 CPU cores, against 0.058 s.
- A position can attend to at most 509 positions.
- Greedy decoding only.
- One integer model of 1.1B parameters.
- One edited token is caught with probability 0.8% per proof. Swapping the model or a layer changes every position.
- The security argument is not machine-checked.
- The bond contract exists only in `reexec/`.

## Prior and concurrent work

- Cankaya and Berrang ([code](https://github.com/NaciCankaya/hardware_rounding_error_zkp_poc), [post](https://lucidcomputing.substack.com/p/hardware-aligned-zkps-become-viable)): zero-knowledge proofs of sampled pieces, with GPU rounding errors emulated exactly
- [FlashProve-Next](https://arxiv.org/abs/2611.33741): commits first, then proves sampled parts of production serving
- [Sampled Layerwise Proofs](https://arxiv.org/abs/2609.27367): proves a sampled subset of committed layer chunks
- [zk-Sable](https://arxiv.org/abs/2612.01392): zero-knowledge proofs per client from a batched proof of bit-exact inference
- [CommitLLM](https://github.com/lambdaclass/CommitLLM): commit and audit for open-weight models, checked on CPU
- [Canonifier](https://arxiv.org/abs/2612.08359): deterministic inference across different GPUs

## Running the tests

Both parts need x86-64 Linux, Foundry (`forge`, `anvil`) 1.7.1 and solc 0.8.28. `zk/` also needs a CPU with AVX-512 (F, BW, DQ) and VAES, such as Intel Ice Lake or AMD Zen 4. No model download is needed.

| | `reexec/` | `zk/` |
| --- | --- | --- |
| Compiler | gcc and clang (used: 12.2.0, 14.0.6) | gcc and g++ 13 or newer |
| Python | 3.11 or newer (used: 3.12.16) | 3.11 or newer |

```bash
git clone https://github.com/achemperety/spot-check-inference && cd spot-check-inference
python3 -m venv .venv && . .venv/bin/activate
pip install numpy==2.5.5 scipy==1.18.1 cffi==2.1.1 pytest==9.2.0 tokenizers==0.23.3 web3==8.0.0 pycryptodome==3.24.1
# forge and anvil on PATH or in ~/tools/bin; solc here:
export FOUNDRY_SOLC=$HOME/tools/solc-0.8.28
make -C reexec test
make -C zk test
```

## Related

- [ERC-8535](https://ethereum-magicians.org/t/erc-8535-content-addressed-proof-verifier-registry/30598), the verifier registry both parts use on chain
- [integer-llm-fidelity](https://github.com/achemperety/integer-llm-fidelity), how often the integer model agrees with the float model

## Licence

MIT, see [LICENSE](LICENSE). Third-party parts keep their own licences, see [NOTICE](NOTICE).
