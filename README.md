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

## Defects found after publication

AI agents found eighteen defects during follow-up work on the published code. All eighteen are fixed, and each fix has a regression test that fails on the published commit `9b9f7ac`. No number in the table above changes, but one side measurement had a wrong label: [HISTORY.md](HISTORY.md#2026-12-24-and-29-eighteen-defects-fixed) has the details. The GPU measurements were not repeated after the change to the GPU code, because no GPU was available.

| What was wrong | Who is affected | Fixed in |
| --- | --- | --- |
| **`zk/`: false proofs were possible for larger models.** With a context of 1,024 tokens or more, with a width of 4,096 at 512 tokens, or with a width of 8,192 or more, one check in the normalisation step no longer pinned down the result. A provider could prove a wrong answer, and the verifier accepted it. Prover, verifier and contract now refuse such models. | Whoever checked proofs for a model of that size. The shipped ones are smaller and not affected. | `f94b429` |
| **`reexec/`: two different signature checks.** The Python code accepted four forms of a signature that the contract refuses. A provider could give out receipts that count for nothing on chain, and a client could pay with vouchers that nobody can cash. | Clients and providers who relied on the Python check | `f0b9a1f` |
| **Engine: weights of a model that was already gone.** A program that dropped one model and loaded another of the same shape could compute the second one with the first one's weights. Only on CPUs with AMX and AVX-512 VBMI. | Programs that load several models in turn | `e85f981` |
| **Engine: two libraries mixed up.** `libivl.so`, loaded after `libspot.so`, called functions of `libspot.so` instead of its own. | Programs that load both. No script in this repository did. | `5879ae4` |
| **`reexec/`: a client could waste the provider's gas.** When a provider has to reveal an answer on chain, the contract returns the rest of the deposit to the client. A client contract could burn nearly all the gas of that transaction, at the provider's cost. No bond was at risk. | Providers | `095ca1a` |
| **`zk/`: the contracts called honest proofs invalid.** This happened for model shapes and settings that were never shipped. An escrow that trusts such an answer would take the deposit of an honest provider. The contracts now answer that they cannot decide. | Whoever registers a model of another shape. [PROTOCOL.md](zk/PROTOCOL.md#10-on-chain-erc-8535) lists what the contracts can judge. | `98c099f` |
| **Engine: too little room for some models.** With more than 16 key-value heads, the engine wrote past the end of an array at every token. With more than 13 heads sharing one key-value head, it did so when `reexec/` committed to a run. The engine now has room for every model it loads and refuses the others. | Whoever runs other models with it. The shipped ones have 4 and 2 key-value heads, shared by 8 and 2 heads each. | `1e1524a` |
| **`zk/`: a bad key could stop the verifier.** A client gets the key from the provider, and the verifier computed with its numbers before it checked them. Some keys made it crash, never answer, or ask for more than 12 GB of memory. Every number is now checked first. | Clients who check proofs from a provider they do not trust | `cc5494b` |
| **`zk/`: one setting made the prover crash.** With the setting `mf` below 4, the prover wrote past the end of its arrays. The contract refused such a key, but the prover and the verifier took it. Now all three refuse it. | Providers who choose their own settings. The shipped values are 5, 8 and 9. | `839863b` |
| **`zk/`: hidden weights could reach the public key.** The key goes to every client. It holds a table with one row for each of T positions. If the model file had fewer positions than T, the prover filled the missing rows with what comes next in the file, and that includes the model's weights. It now refuses such a T. No published key is affected: all 35 in this repository were checked. | Providers who made a key with a T above the number of positions in their model file. That number is 512 unless they chose another, so their keys for T = 1,024 and 2,048 hold weights. | `dbeb43d` |
| **`reexec/`: scheme v1 lost parts of wide models.** The older of the two commitment schemes has room for rows of 4,096 values. In wider models the rows overlapped: at a width of 8,192, half of the attention outputs and of the residual rows could change without changing the commitment. It now refuses such models. The contracts use scheme v2, which is not affected. | Whoever used scheme v1 with a model wider than 4,096. No script in this repository did. | `f9fc435` |
| **`zk/`: a prompt could make the engine read the hidden weights, or crash it.** A prompt is a list of token numbers, and nobody checked them. A client could send a number outside the vocabulary, and the engine read outside its embedding table. In the model file the weights follow that table. So the client could pick a piece of them to be used as a token, and he got an answer computed from it. How much that tells him was not tried. Larger numbers ended the provider's process. Such prompts, and empty or too long ones, are now refused before the engine reads anything. | Providers who answer prompts from other people with `zk/`. The provider in `reexec/` checks the numbers himself. That did not hold for its GPU code, see below. | `2666f64` |
| **`reexec/`: scheme v1 lost the last layers of deep models.** It has room for 64 layers. Whatever a provider computed in later layers could change without changing the commitment. It now refuses such models. Scheme v2 is not affected. | Whoever used scheme v1 with a model of more than 64 layers. No script in this repository did. | `e73a94d` |
| **Engine: a model file that contradicts itself.** The engine believed the sizes in the header of a model file. If the tables in the file were smaller, it read past their ends. The loader now compares every table with the header and with the size of the file. | Whoever loads a damaged or hand-made model file. The exporter writes files that fit. | `f16c46d` |
| **Checks that `python -O` leaves out.** Some checks of input were asserts, which Python skips with the option `-O`. One of them kept models with more than four key-value heads out of scheme v2, which has no room for them. These checks now always run. | Whoever runs Python with `-O`. No script in this repository does, and the published code could not load a model file that way. | `038d7ae` |
| **GPU code: a client could learn a token of somebody else.** The GPU code works on many requests at a time, each in a slot. Inside, the token number −1 means "the last token computed in this slot", and nobody kept a client from writing −1 into his prompt. His answer was then computed from the last token of the request that had the slot before him, and by comparing answers he could find out which token that was. Such prompts are now refused, and −1 only works for the request that computed the token itself. | Whoever answers prompts from other people with `reexec/gpu/`. In this repository only tests and measurements use it. | `3c30c09` |
| **`zk/`: a draw that never ended.** The function that draws the positions to check went on for ever when it was asked for more positions than the answer has. It now refuses. | Whoever draws for a short answer, or lets the other side choose how many positions | `0cda11d` |
| **Engine: numbers in a model file that the engine cannot work with.** The header of a model file also holds a block size, the widths of the number formats, and shifts. The engine took them as they were. A wrong block size made it crash, or answer the same prompt differently each time. With some other widths it computed another model than the one in the file. The loader now checks every one of these numbers. | Whoever loads a damaged or hand-made model file, or exports a model with another recipe. The published models are not affected. | `81974c6` |

## Limits

- **Proving is slow next to GPU serving.** A proof takes roughly 15 times as long as one request in a batch of 32 on a T4: 0.85 s, estimated on 2 CPU cores, against 0.058 s.
- A position can attend to at most 509 positions.
- `zk/` takes contexts of at most 512 tokens and models at most 4,096 wide, at 512 tokens at most 2,048. Its contracts judge only shapes close to the shipped ones ([list](zk/PROTOCOL.md#10-on-chain-erc-8535)).
- The proof for the chain has 312 KB. go-ethereum's transaction pool refuses transactions above 128 KB, so this proof cannot travel through a default public mempool. The check was only ever run on a local devnet.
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
| Compiler | gcc, g++ and clang (used: 12.2.0, 14.0.6) | gcc and g++ 13 or newer |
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
