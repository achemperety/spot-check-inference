# The GPU port

| File | What it is |
| --- | --- |
| `ivg.cu` | All kernels (exact matrix products on the int8 or the FP16 tensor cores, norms, attention, activation, argmax, leaf packing, Keccak tree) and the C interface. One source for nvcc and for the emulator |
| `settings.json` | The kernels in use. Tests, measurements and the final run all start from it; `tune.py` proposes changes |
| `emu.h` | CPU emulator for the CUDA subset used: fibers, barriers in random order, shared memory with junk and guards, warp operations, tensor-core instructions. Stops if an FP32 accumulator could round in any order of addition |
| `ivg.py` | Python binding; `serve()` runs requests with continuous batching. Refuses token numbers that the model does not have |
| `test_kernels.py` | Check C1: every kernel against the CPU engine or written-out 64-bit formulas |
| `mutants.py` | Spoils the bounds that keep the FP32 sums exact, one at a time, and checks that the tests notice |
| `test_roots.py` | Checks C2 and C3: golden roots, argmax digests, tokens, at batch 1, 8, 32, alone and mixed |
| `make_refs.py` | CPU reference values for the speed requests (C4) and for the "other" requests of the mixed batches |
| `speed.py`, `serve_vllm.py`, `vllm_setup.py`, `final.py` | Speed of both systems, choice of the baseline, the final alternating run |
| `ab.py` | Several versions of the engine in turns on one card: the before and after numbers of the optimisation log |
| `limits.cu`, `blas_rates.py`, `cpu_hash.py` | What the card can sustain; what NVIDIA's BLAS reaches on the same shapes; what hashing on the CPU would cost |
| `evaluate.py`, `tables.py` | Verdicts of `PREREGISTRATION_GPU.md`; further tables from the final run |
| `render_report.py`, `report_text.py` | Write `REPORT_GPU.md` from `docs/REPORT_GPU.tmpl.md` and the result files |
| `pack_model.py` | Lossless packing of the 2.3 GB model file for transport |
| `kaggle/` | Builds a private kernel that carries this code, and the job runner inside it |

Emulator build and tests (no GPU; the kernel list takes about ten minutes on two cores, `--variants '[]'` is the quick one):

    cd gpu && g++ -std=c++17 -O2 -march=native -fopenmp -fPIC -shared -DEMU -x c++ ivg.cu -o libivg_emu.so && cd ..
    python gpu/test_kernels.py --lib gpu/libivg_emu.so --model data/tiny/tiny.imodel --maxrows 512
    python gpu/test_roots.py --lib gpu/libivg_emu.so --tiny --nprompts 24

`make test` in `reexec/` builds the emulator too, for the regression test of what `ivg.py` and `ivg_forward` refuse.

GPU build: `nvcc -arch=sm_75 -O3 -std=c++17 --shared -Xcompiler -fPIC gpu/ivg.cu -o libivg_cuda.so`
