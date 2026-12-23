# make test      : one-command test runner on the tiny profile (no download)
# make engine    : the three engine builds used by the determinism tests
PY      ?= python3
DATA    ?= $(CURDIR)/data
SRC      = engine/engine.c engine/keccak.c engine/commit.c
HDR      = engine/ivl.h engine/keccak.h
LIBS     = engine/libivl.so engine/libivl_sse2.so engine/libivl_clang.so
CLANG_OMP := $(shell echo 'int main(){return 0;}' | clang -fopenmp -x c - -o /dev/null 2>/dev/null && echo -fopenmp)

engine: $(LIBS)
engine/libivl.so: $(SRC) $(HDR)
	gcc -O3 -march=native -fopenmp -fPIC -shared -Wall -o $@ $(SRC)
engine/libivl_sse2.so: $(SRC) $(HDR)
	gcc -O2 -march=x86-64 -mno-sse3 -fopenmp -fPIC -shared -Wall -o $@ $(SRC)
engine/libivl_clang.so: $(SRC) $(HDR)
	clang -O3 -march=native $(CLANG_OMP) -fPIC -shared -Wall -Wno-unknown-pragmas -Wno-pass-failed -o $@ $(SRC)
clean:
	rm -f $(LIBS)
.PHONY: engine clean

test: engine
	$(PY) -m pytest -q tests

# Real-model runs: need the 2.2 GB checkpoint in MODEL (see README.md), about 15 GB of RAM and 35 minutes.
MODEL ?= $(HOME)/models/tinyllama
export IVL_DATA ?= $(DATA)/real
export-real:
	$(PY) tools/export_model.py --profile real --model-dir $(MODEL) --out-dir $(IVL_DATA) --ref 4 --ref-len 256 --w4
	$(PY) tools/float_drafts.py $(MODEL) $(IVL_DATA)
# every measurement of the report in one pass, then the generated tables and REPORT.md
MEASURE = fidelity system units sparsity chain calldata attacks determinism safety iterations golden
matrix: engine
	@date -u +"start %F %T UTC"
	@for b in $(MEASURE); do echo "== $$b"; $(PY) bench/$$b.py || exit 1; done
	@date -u +"end %F %T UTC"
	$(MAKE) report
report:
	@for b in table extrapolate iterlog report; do $(PY) bench/$$b.py || exit 1; done
.PHONY: test export-real matrix report
