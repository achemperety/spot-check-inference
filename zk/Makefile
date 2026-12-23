PY  ?= python3
CXX ?= g++
FLAGS = -std=c++20 -O3 -Wno-parentheses -march=native -fopenmp -fPIC -Wall -Wno-unused-function -Wno-misleading-indentation
ENG = third_party/intllm-verify
# Foundry (forge, anvil) and solc 0.8.28: on PATH, or in ~/tools/bin with FOUNDRY_SOLC pointing at solc
export FOUNDRY_SOLC ?= $(wildcard $(HOME)/tools/solc-0.8.28)
export PATH := $(HOME)/tools/bin:$(PATH)

prover/libspot.so: prover/capi.cpp $(wildcard prover/*.h) prover/keccak.c $(ENG)/engine/engine.c
	gcc -O3 -march=native -fopenmp -fPIC -w -c -o prover/engine.o $(ENG)/engine/engine.c
	gcc -O3 -march=native -fPIC -c -o prover/keccak.o prover/keccak.c
	$(CXX) $(FLAGS) -shared -o $@.new prover/capi.cpp prover/engine.o prover/keccak.o && mv $@.new $@

contracts: $(wildcard contracts/src/*.sol contracts/src/*/*.sol)
	cd contracts && forge build --sizes | grep -E "Spot|Registry|Shape"

bench/hash_in_circuit: bench/hash_in_circuit.cpp $(wildcard prover/*.h) prover/keccak.c
	gcc -O3 -march=native -fPIC -c -o prover/keccak.o prover/keccak.c
	$(CXX) -std=c++20 -O3 -march=native -fopenmp -w -Iprover -o $@ bench/hash_in_circuit.cpp prover/keccak.o

# One command: build everything, then every test (native prover and verifier, attacks, zero knowledge, Solidity on a local devnet)
test: prover/libspot.so contracts
	$(PY) -m pytest -q tests

# The measurements of REPORT.md, in the order they were run; each writes bench/results/<name>.json. Needs data/real (see README).
# p5_weights.py builds the weight commitment (36.8 GB) that the later steps use
bench: prover/libspot.so contracts bench/hash_in_circuit
	cd bench && $(PY) weight_audit.py && $(PY) p5_weights.py && $(PY) serving.py && $(PY) proving.py && $(PY) verify1.py \
	  && $(PY) hashes.py && $(PY) gas.py && $(PY) agree.py && $(PY) tests_summary.py && $(PY) coverage.py \
	  && $(PY) detection.py 16 && $(PY) x3_random.py
	$(MAKE) tables

# Tables of REPORT.md from bench/results/*.json: results against the pre-registration, X3 and the extrapolation, sampling
tables:
	$(PY) tools/report_tables.py > bench/results/table.md
	$(PY) tools/extrapolate.py > bench/results/extrapolation.md
	$(PY) tools/sampling.py > bench/results/sampling.md

clean:
	rm -f prover/*.o prover/*.so bench/hash_in_circuit
.PHONY: clean test bench tables contracts
