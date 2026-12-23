"""B2, B3: the two other ways to bind a proof to the request root, on data of the right size (bench/hash_in_circuit.cpp): commitment
while serving with a plain Keccak tree or a Poseidon2 tree, and a lower bound on proving those hashes inside the proof. 2 threads."""
import json
import os
import subprocess

from common import ROOT, save

exe = os.path.join(ROOT, "bench", "hash_in_circuit")
res = {}
for T in (64, 128, 256, 512):
    runs = [json.loads(subprocess.run([exe, str(T - 1)], capture_output=True, text=True, check=True).stdout) for _ in range(3)]
    res[T] = dict(runs=runs, **{k: sorted(r[k] for r in runs)[1] for k in ("keccak_tree_s", "poseidon2_tree_s", "poseidon2_proof_s", "keccak_proof_s")})
    print(T, {k: res[T][k] for k in ("keccak_tree_s", "poseidon2_tree_s", "poseidon2_proof_s", "keccak_proof_s")}, flush=True)
save("hashes", res)
