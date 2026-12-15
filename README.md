# Decoding MX Weights at the Bandwidth Limit: Fused 4-bit GEMV Kernels for LLM Decoding on Consumer Blackwell GPUs

Code, data and figures for the paper of the same title, NTU-PP-MiniConf 2026.
Authors: Kai-Hao Chuang and Yu-Chun Wang (National Taiwan University).

## Overview

Kernels, test suite, benchmark harness and measurement data for `y = W x` with a 4-bit weight matrix `W` (N x K), FP16 activations
`x` ([B][K], B = 1..8 in the main experiments) and FP16 output, on an RTX 5070 Ti (GB203, compute capability 12.0).
Formats: MXFP4 (OCP E2M1 + E8M0 scale per 32), MXINT4 (custom, **not** an OCP standard), INT4 with FP16 scale and zero point (group 32 and 128).

## Contents
| path | what |
|---|---|
| `src/` | kernels V0-V3 (SIMT) and V4 (tensor core, `mma.sync.m16n8k16`), decode functions, host packer/reference (`src/pack`, `src/ref`), benchmark harness (`src/bench`), split-K and persistent kernels (`src/splitk`), baseline glue (`src/baselines`, `src/kernels`) |
| `tests/` | `test_a/` and `test_b/` (`run_tests`), `golden/` vectors, `tolerance.json`, `d2_expect.json`, `tools/` (ncu matrix, SASS checks), `TEST_PLAN.md` |
| `scripts/` | experiment drivers `run_E1.sh` ... `run_E7*.sh`, `plot_E*.py`, `paper_figures.py`, `scripts/baselines/` (benchmarks and `INSTALL.md` for FLUTE / Marlin / vLLM) |
| `results/` | measurement CSVs (see below) |
| `figures/paper/` | the paper figures (PDF/PNG) and `CAPTIONS.md` |
| `docs/`, `TUNABLES.md` | weight layouts (`PACKING.md`), V4 notes, known issues, instantiated parameter grids |
| `docker/Dockerfile` | build/run environment (CUDA 13.2) |

## Build (no GPU needed to compile)
CMake (benchmark driver, `run_tests`, split-K, baselines glue):
```bash
cmake -S . -B build-cmake -DCMAKE_BUILD_TYPE=Release && cmake --build build-cmake -j
```
Makefile (kernel library `build/libgemv.a` and the kernel-side test programs): `make`, `make v4`.
Requires CUDA 13.x with `sm_120` support, CMake >= 3.24, a C++17 host compiler. Python: `requirements.txt` (plots), `requirements-baselines.txt` (baselines).
Tests and experiments need the GPU: `./build-cmake/run_tests`, `scripts/run_E1.sh` etc. (see the header of each script; `scripts/check_gpu_idle.sh` is run before every measurement).

## Measurement method
Cold L2 (flush buffer larger than L2), CUDA events around a single call enqueued behind a sleep kernel, median of 50 iterations, time-based warm-up of 3 s;
timer resolution about 2 us. Bandwidth percentages are relative to the measured read-only peak (`results/peak_bw_read_RTX_5070_Ti.csv`); GB/s figures count nominal bytes
(weights + scales (+ zeros) + x + y), not measured DRAM traffic. The `_w3_` files are the data of the paper ("run 1"); `_w3_run2_` is the repeat with reversed kernel order ("run 2").

## Data
- `results/E1*`, `E2*`, `E4*`, `E5*`, `E6*` (`_w3_`, `_w3_run2_`): main results on the RTX 5070 Ti; `E7*`: parameter sweep used to select (block_threads, rows_per_warp) and its checks.
- `results/ncu/20261202_d3774b8/`: Nsight Compute exports (E3 ablation; build of tag `V4-Freeze` = commit `d3774b8`).
- `results/tc/5070ti_20261201/`: tensor-core accumulation model check and error measurement. `results/correctness/`: correctness outputs. `results/correctness/splitk_check/` was produced on the RTX 5070 Ti; the other subdirectories are correctness runs from development.
- `results/env/`: environment record, `peak_bw_*.csv`: bandwidth peaks.

## External baselines and licenses
FLUTE, Marlin, CUTLASS and vLLM are not included; versions, licenses (Apache-2.0 / BSD-3-Clause) and install steps: `scripts/baselines/INSTALL.md`.

## License
MIT, see `LICENSE`. Third-party projects (FLUTE, Marlin, CUTLASS, vLLM) keep their own licenses.

## Notes on the sources
- Code comments and documents mention `orchestration_a/`, `orchestration_b/`, `CLAUDE.md`, `PROMPT_A`, `STATE.md` and `PLAN_*`: these are internal planning documents that are not part of this repository.
- "member A" = Yu-Chun Wang (kernels V0-V4, shared interface and test specification, frozen at tag `V4-Freeze`, commit `d3774b8`);
  "member B" = Kai-Hao Chuang (tests, benchmark harness, baselines, split-K / persistent kernels, experiments E1-E7, figures).
