# TUNABLES (kernel freeze, Member A)

- Tag: `kernel-freeze` (lightweight, branch `member-a`; commit hash in `orchestration_a/REPORT_4.md`). `GEMV_API_VERSION 1`
  (unchanged; `src/gemv_api.h` untouched). Build flags: `results/env/raw/compile_flags.txt` + `-Isrc` (Makefile).
- After the freeze only correctness bugs are fixed, and B is told (via the owner) when that happens.
- V4 integration (after the freeze, owner-approved): `GEMV_API_VERSION 2` (`Layout::MMA16 = 2` added, every version-1
  value unchanged), 4 V4 entries registered (48 entries). V0-V3 sources and the V0-V3 sections below are unchanged; V4 is
  documented in sec. 10. `kernel-freeze` still points at the V0-V3 freeze; a new freeze tag covering V4 is an owner decision
  (not created).

## 1. Entries

| entry | format | decode path | accumulation | XS policy | version | headline |
|---|---|---|---|---|---|---|
| `gemv_mxfp4_v3_bitopx4acc32` | MXFP4 | bit-op | FP32 (4 chains) | production | 3 | yes |
| `gemv_mxint4_v3_magicx4acc32` | MXINT4 | XOR + magic 1032 | FP32 (4 chains) | production | 3 | yes |
| `gemv_int4g32_v3_magicx4acc32` | INT4_G32 | magic (1024 + zp) | FP32 (4 chains) | production | 3 | yes |
| `gemv_int4g128_v3_magicx4acc32` | INT4_G128 | magic (1024 + zp) | FP32 (4 chains) | production | 3 | yes |
| `gemv_mxfp4_v3_bitopx4` | MXFP4 | bit-op | FP16 (4 HFMA2 chains) | production | 3 | no |
| `gemv_mxint4_v3_magicx4` | MXINT4 | XOR + magic 1032 | FP16 (4 HFMA2 chains) | production | 3 | no |
| `gemv_int4g32_v3_magicx4` | INT4_G32 | magic | FP16 (4 HFMA2 chains) | production | 3 | no (K-2) |
| `gemv_int4g128_v3_magicx4` | INT4_G128 | magic | FP16 (4 HFMA2 chains) | production | 3 | no |
| `<each of the 8 above>xl1` | same | same | same | B = 8 only, x through L1 | 3 | no (ablation) |

All V3 entries read the REPACKED layout (`docs/PACKING.md` sec. 3.2), apply the scale late (FP32, once per 32-element
unit) and reduce with `__shfl_xor_sync` (no shared memory, no barrier in the hot loop or the reduction). V0-V2 entries
(28, unchanged) remain registered for the ablation; `./build/list_kernels` prints all 48 (44 V0-V3 + 4 V4, sec. 10).

## 2. Instantiated grid (every V3 production entry; `xl1` entries: the B = 8 L1 row only)

| B | R (rows per warp) | BD (block_threads) | XS (activation source) |
|---|---|---|---|
| 1, 2, 4 | 1, 2, 4, 8 | 64, 128, 256 | REG (fragment loaded once per unit, reused for R rows) |
| 8 | 1, 2, 4, 8 | 64, 128, 256 | SMEM if `16*K <= 101376` (K <= 6336; whole x staged once per block, 1 barrier before the loop), else L1 |
| 16, 32 | 1, 2 | 64, 128, 256 | L1 |

72 instantiated points per production entry, 12 per `xl1` entry. Per-point status (enabled / excluded for a spill) is
listed in sec. 3; an excluded or non-instantiated combination returns `cudaErrorInvalidValue` before any CUDA call.

## 3. `GemvParams`

- `block_threads` in {0, 64, 128, 256}; `rows_per_warp` in {0, 1, 2, 4, 8}; 0 = default (sec. 5), each field resolved
  independently. V0-V2 ignore `rows_per_warp`. Any other value, or a resolved (B, R, BD, XS) that is not enabled for the
  entry, returns `cudaErrorInvalidValue` with no launch (A1, `results/correctness/r4/final/a1_args.txt`).
- Grid = `ceil(N / (R * BD / 32))` blocks; N % 8 == 0 and R | 8 make the per-warp tail exact.
- SMEM points above 48 KiB call `cudaFuncSetAttribute(MaxDynamicSharedMemorySize, 101376)` once per instantiation (first
  launch); legal inside a Global-mode stream capture (G2-S, `results/correctness/r4/final/g2s_capture_smem.txt`).

## 4. XS rule

B <= 4: REG. B = 8: SMEM iff `16*K <= 101376` (team shapes with K = 4096: SMEM, 64 KiB per block; K = 8192: L1).
B >= 16: L1. Ablation entries `...xl1`: B = 8 with L1 at every K. (`xreg` entries of PLAN_4 P2 were not built.)

## 5. Defaults (DEV-chosen) and per-point status

Defaults are **DEV-chosen** on a shared GPU (both GPUs at 89-100 % foreign utilization during the sweep), no L2 flush,
no clock control: `results/dev/r4/v3_sweep.csv` (1803 rows, two passes). Rule (PLAN_4 T5): per (entry, team shape, B) the
minimum mean of the two pass medians; points within max(3 %, p90 noise) tie; tie-break smaller R, then BD 128, 256, 64.
Noise |p1-p2|/mean: p50 = 0.0058, p90 = 0.1112, so the tie threshold is 0.1112 (`results/dev/r4/defaults_dev.csv` header,
`results/dev/r4/make_v3_defaults_stdout.txt`). Fallback for other shapes: per (entry, B) the (R, BD) with the minimum
geometric mean of time/best over the three team shapes. `xl1` entries: the production B = 8 point. Generated header:
`src/gemv_v3_defaults.h` (label `DEV-R4`, written by `tests/tools/make_v3_defaults.py`, no hand edits).
**B's tool re-sweeps; do not quote dev numbers.**
R5 review (PLAN_5 sec. 1.6, from `results/dev/r4/v3_sweep.csv`): 125 of 144 timing-chosen defaults were decided within
the noise tie threshold (only 19 had a unique winner; 78 had >= 6 tied points), i.e. mostly by the tie-break rule, not by
measured speed. Treat the defaults as placeholders and pass explicit `GemvParams`. Output does not depend on the choice
(G1: y bit-identical across all enabled (R, BD, XS) points).

### Per-entry grid status (from `results/sass/r4/final/sass_check_r4.txt`)

| entry | instantiated points | enabled | excluded (spill) | excluded points (B,R,BD,XS: regs, spill st/ld bytes) | recorded B 16/32 spills |
|---|---|---|---|---|---|
| `gemv_mxfp4_v3_bitopx4acc32` | 72 | 72 | 0 | none | none |
| `gemv_mxfp4_v3_bitopx4acc32xl1` | 12 | 12 | 0 | none | none |
| `gemv_mxint4_v3_magicx4acc32` | 72 | 72 | 0 | none | none |
| `gemv_mxint4_v3_magicx4acc32xl1` | 12 | 12 | 0 | none | none |
| `gemv_int4g32_v3_magicx4acc32` | 72 | 72 | 0 | none | none |
| `gemv_int4g32_v3_magicx4acc32xl1` | 12 | 12 | 0 | none | none |
| `gemv_int4g128_v3_magicx4acc32` | 72 | 72 | 0 | none | none |
| `gemv_int4g128_v3_magicx4acc32xl1` | 12 | 12 | 0 | none | none |
| `gemv_mxfp4_v3_bitopx4` | 72 | 69 | 3 | 8,8,64,SMEM: 255, 76/88; 8,8,128,SMEM: 255, 76/88; 8,8,256,SMEM: 255, 76/88 | 32,2,64: 8/16; 32,2,128: 8/16; 32,2,256: 8/16 |
| `gemv_mxfp4_v3_bitopx4xl1` | 12 | 12 | 0 | none | none |
| `gemv_mxint4_v3_magicx4` | 72 | 72 | 0 | none | 32,2,64: 8/16; 32,2,128: 8/16; 32,2,256: 8/16 |
| `gemv_mxint4_v3_magicx4xl1` | 12 | 12 | 0 | none | none |
| `gemv_int4g32_v3_magicx4` | 72 | 69 | 3 | 8,4,64,L1: 255, 8/16; 8,4,128,L1: 255, 8/16; 8,4,256,L1: 255, 8/16 | none |
| `gemv_int4g32_v3_magicx4xl1` | 12 | 9 | 3 | 8,4,64,L1: 255, 8/16; 8,4,128,L1: 255, 8/16; 8,4,256,L1: 255, 8/16 | none |
| `gemv_int4g128_v3_magicx4` | 72 | 72 | 0 | none | none |
| `gemv_int4g128_v3_magicx4xl1` | 12 | 12 | 0 | none | none |

### DEV-chosen defaults (R, BD) per team shape and B (from `results/dev/r4/defaults_dev.csv`)

| entry | B | 4096x4096 | 14336x4096 | 28672x8192 | fallback (other shapes) |
|---|---|---|---|---|---|
| `gemv_mxfp4_v3_bitopx4acc32` | 1 | R=1, BD=128 (REG) | R=1, BD=128 (REG) | R=1, BD=128 (REG) | R=1, BD=256 |
| `gemv_mxfp4_v3_bitopx4acc32` | 2 | R=1, BD=128 (REG) | R=1, BD=128 (REG) | R=1, BD=128 (REG) | R=1, BD=64 |
| `gemv_mxfp4_v3_bitopx4acc32` | 4 | R=4, BD=256 (REG) | R=2, BD=128 (REG) | R=2, BD=64 (REG) | R=4, BD=64 |
| `gemv_mxfp4_v3_bitopx4acc32` | 8 | R=2, BD=256 (SMEM) | R=4, BD=256 (SMEM) | R=1, BD=128 (L1) | R=4, BD=256 |
| `gemv_mxfp4_v3_bitopx4acc32` | 16 | R=1, BD=128 (L1) | R=1, BD=128 (L1) | R=1, BD=128 (L1) | R=1, BD=64 |
| `gemv_mxfp4_v3_bitopx4acc32` | 32 | R=1, BD=128 (L1) | R=1, BD=128 (L1) | R=1, BD=128 (L1) | R=1, BD=64 |
| `gemv_mxfp4_v3_bitopx4acc32xl1` | 8 | R=2, BD=256 (L1) | R=4, BD=256 (L1) | R=1, BD=128 (L1) | R=4, BD=256 (L1) |
| `gemv_mxint4_v3_magicx4acc32` | 1 | R=1, BD=128 (REG) | R=2, BD=128 (REG) | R=1, BD=128 (REG) | R=2, BD=128 |
| `gemv_mxint4_v3_magicx4acc32` | 2 | R=1, BD=128 (REG) | R=1, BD=128 (REG) | R=1, BD=128 (REG) | R=2, BD=128 |
| `gemv_mxint4_v3_magicx4acc32` | 4 | R=4, BD=128 (REG) | R=2, BD=128 (REG) | R=4, BD=128 (REG) | R=4, BD=128 |
| `gemv_mxint4_v3_magicx4acc32` | 8 | R=2, BD=256 (SMEM) | R=4, BD=256 (SMEM) | R=1, BD=128 (L1) | R=4, BD=256 |
| `gemv_mxint4_v3_magicx4acc32` | 16 | R=1, BD=128 (L1) | R=1, BD=128 (L1) | R=1, BD=128 (L1) | R=1, BD=64 |
| `gemv_mxint4_v3_magicx4acc32` | 32 | R=1, BD=128 (L1) | R=1, BD=128 (L1) | R=1, BD=128 (L1) | R=1, BD=64 |
| `gemv_mxint4_v3_magicx4acc32xl1` | 8 | R=2, BD=256 (L1) | R=4, BD=256 (L1) | R=1, BD=128 (L1) | R=4, BD=256 (L1) |
| `gemv_int4g32_v3_magicx4acc32` | 1 | R=1, BD=128 (REG) | R=1, BD=128 (REG) | R=1, BD=128 (REG) | R=2, BD=64 |
| `gemv_int4g32_v3_magicx4acc32` | 2 | R=2, BD=256 (REG) | R=8, BD=64 (REG) | R=1, BD=128 (REG) | R=4, BD=256 |
| `gemv_int4g32_v3_magicx4acc32` | 4 | R=2, BD=64 (REG) | R=4, BD=128 (REG) | R=2, BD=128 (REG) | R=4, BD=128 |
| `gemv_int4g32_v3_magicx4acc32` | 8 | R=2, BD=256 (SMEM) | R=4, BD=256 (SMEM) | R=1, BD=128 (L1) | R=4, BD=256 |
| `gemv_int4g32_v3_magicx4acc32` | 16 | R=1, BD=128 (L1) | R=1, BD=128 (L1) | R=1, BD=128 (L1) | R=1, BD=128 |
| `gemv_int4g32_v3_magicx4acc32` | 32 | R=1, BD=128 (L1) | R=1, BD=128 (L1) | R=1, BD=128 (L1) | R=1, BD=64 |
| `gemv_int4g32_v3_magicx4acc32xl1` | 8 | R=2, BD=256 (L1) | R=4, BD=256 (L1) | R=1, BD=128 (L1) | R=4, BD=256 (L1) |
| `gemv_int4g128_v3_magicx4acc32` | 1 | R=1, BD=128 (REG) | R=8, BD=64 (REG) | R=1, BD=128 (REG) | R=1, BD=128 |
| `gemv_int4g128_v3_magicx4acc32` | 2 | R=1, BD=128 (REG) | R=2, BD=128 (REG) | R=1, BD=128 (REG) | R=4, BD=64 |
| `gemv_int4g128_v3_magicx4acc32` | 4 | R=4, BD=128 (REG) | R=8, BD=128 (REG) | R=2, BD=128 (REG) | R=8, BD=128 |
| `gemv_int4g128_v3_magicx4acc32` | 8 | R=4, BD=256 (SMEM) | R=2, BD=256 (SMEM) | R=1, BD=128 (L1) | R=4, BD=256 |
| `gemv_int4g128_v3_magicx4acc32` | 16 | R=1, BD=128 (L1) | R=1, BD=128 (L1) | R=1, BD=128 (L1) | R=1, BD=128 |
| `gemv_int4g128_v3_magicx4acc32` | 32 | R=1, BD=128 (L1) | R=1, BD=128 (L1) | R=1, BD=128 (L1) | R=1, BD=64 |
| `gemv_int4g128_v3_magicx4acc32xl1` | 8 | R=4, BD=256 (L1) | R=2, BD=256 (L1) | R=1, BD=128 (L1) | R=4, BD=256 (L1) |
| `gemv_mxfp4_v3_bitopx4` | 1 | R=1, BD=128 (REG) | R=2, BD=64 (REG) | R=1, BD=128 (REG) | R=2, BD=64 |
| `gemv_mxfp4_v3_bitopx4` | 2 | R=2, BD=128 (REG) | R=4, BD=128 (REG) | R=1, BD=128 (REG) | R=4, BD=128 |
| `gemv_mxfp4_v3_bitopx4` | 4 | R=4, BD=128 (REG) | R=2, BD=128 (REG) | R=2, BD=128 (REG) | R=4, BD=64 |
| `gemv_mxfp4_v3_bitopx4` | 8 | R=4, BD=256 (SMEM) | R=4, BD=256 (SMEM) | R=1, BD=128 (L1) | R=4, BD=256 |
| `gemv_mxfp4_v3_bitopx4` | 16 | R=1, BD=128 (L1) | R=1, BD=128 (L1) | R=1, BD=128 (L1) | R=1, BD=64 |
| `gemv_mxfp4_v3_bitopx4` | 32 | R=1, BD=128 (L1) | R=1, BD=128 (L1) | R=1, BD=128 (L1) | R=1, BD=128 |
| `gemv_mxfp4_v3_bitopx4xl1` | 8 | R=4, BD=256 (L1) | R=4, BD=256 (L1) | R=1, BD=128 (L1) | R=4, BD=256 (L1) |
| `gemv_mxint4_v3_magicx4` | 1 | R=1, BD=128 (REG) | R=2, BD=128 (REG) | R=1, BD=128 (REG) | R=2, BD=128 |
| `gemv_mxint4_v3_magicx4` | 2 | R=2, BD=128 (REG) | R=1, BD=128 (REG) | R=1, BD=128 (REG) | R=4, BD=128 |
| `gemv_mxint4_v3_magicx4` | 4 | R=2, BD=128 (REG) | R=2, BD=128 (REG) | R=2, BD=128 (REG) | R=4, BD=128 |
| `gemv_mxint4_v3_magicx4` | 8 | R=4, BD=256 (SMEM) | R=4, BD=256 (SMEM) | R=1, BD=128 (L1) | R=4, BD=256 |
| `gemv_mxint4_v3_magicx4` | 16 | R=1, BD=128 (L1) | R=1, BD=128 (L1) | R=1, BD=128 (L1) | R=1, BD=128 |
| `gemv_mxint4_v3_magicx4` | 32 | R=1, BD=128 (L1) | R=1, BD=128 (L1) | R=1, BD=128 (L1) | R=1, BD=128 |
| `gemv_mxint4_v3_magicx4xl1` | 8 | R=4, BD=256 (L1) | R=4, BD=256 (L1) | R=1, BD=128 (L1) | R=4, BD=256 (L1) |
| `gemv_int4g32_v3_magicx4` | 1 | R=2, BD=64 (REG) | R=2, BD=128 (REG) | R=1, BD=128 (REG) | R=2, BD=64 |
| `gemv_int4g32_v3_magicx4` | 2 | R=2, BD=64 (REG) | R=8, BD=128 (REG) | R=1, BD=128 (REG) | R=8, BD=128 |
| `gemv_int4g32_v3_magicx4` | 4 | R=4, BD=128 (REG) | R=4, BD=128 (REG) | R=2, BD=128 (REG) | R=4, BD=128 |
| `gemv_int4g32_v3_magicx4` | 8 | R=2, BD=256 (SMEM) | R=2, BD=256 (SMEM) | R=1, BD=128 (L1) | R=2, BD=256 |
| `gemv_int4g32_v3_magicx4` | 16 | R=1, BD=128 (L1) | R=1, BD=128 (L1) | R=1, BD=128 (L1) | R=1, BD=64 |
| `gemv_int4g32_v3_magicx4` | 32 | R=1, BD=128 (L1) | R=1, BD=128 (L1) | R=1, BD=128 (L1) | R=1, BD=64 |
| `gemv_int4g32_v3_magicx4xl1` | 8 | R=2, BD=256 (L1) | R=2, BD=256 (L1) | R=1, BD=128 (L1) | R=2, BD=256 (L1) |
| `gemv_int4g128_v3_magicx4` | 1 | R=1, BD=128 (REG) | R=1, BD=128 (REG) | R=1, BD=128 (REG) | R=4, BD=64 |
| `gemv_int4g128_v3_magicx4` | 2 | R=2, BD=128 (REG) | R=1, BD=128 (REG) | R=1, BD=128 (REG) | R=2, BD=256 |
| `gemv_int4g128_v3_magicx4` | 4 | R=2, BD=128 (REG) | R=2, BD=128 (REG) | R=2, BD=128 (REG) | R=4, BD=64 |
| `gemv_int4g128_v3_magicx4` | 8 | R=4, BD=256 (SMEM) | R=2, BD=256 (SMEM) | R=1, BD=128 (L1) | R=4, BD=256 |
| `gemv_int4g128_v3_magicx4` | 16 | R=1, BD=128 (L1) | R=1, BD=128 (L1) | R=1, BD=128 (L1) | R=1, BD=64 |
| `gemv_int4g128_v3_magicx4` | 32 | R=1, BD=128 (L1) | R=1, BD=128 (L1) | R=1, BD=128 (L1) | R=1, BD=64 |
| `gemv_int4g128_v3_magicx4xl1` | 8 | R=4, BD=256 (L1) | R=2, BD=256 (L1) | R=1, BD=128 (L1) | R=4, BD=256 (L1) |

## 6. Known invalid and known slow

Known invalid (return `cudaErrorInvalidValue`, no launch; tested in A1, `results/correctness/r4/final/a1_args.txt`):
`block_threads` not in {0,64,128,256}; `rows_per_warp` not in {0,1,2,4,8} (3, 16, -1 tested); B = 16/32 with R = 4 or 8;
`xl1` entries with B != 8; the spill-excluded points of sec. 5 (all 9 tested); plus the unchanged V0-V2 argument rules
(N % 8, K % 128, alignment, null/aliasing, wrong format, zeros pointer rules).

Known slow or constrained (dev-observed facts, no performance numbers):
- SMEM points (B = 8, K = 4096) stage 64 KiB per block: 1 block/SM (`results/occupancy/r4/final/occupancy.csv`, limiter
  `registers+shared_memory` at the defaults).
- Grids with fewer blocks than SMs x blocks/SM occur (waves < 1 in `occupancy.csv`, e.g. 4096 rows with large R*BD).
- B 16/32 points with spills (sec. 5, "recorded B 16/32 spills"); B 16/32 are compiled for B's crossover study only.
- V3 register counts are higher than with `__launch_bounds__(BD)` because V3 uses `__launch_bounds__(BD, 1)` (fix-loop,
  `docs/KNOWN_ISSUES.md` V3-LB); the occupancy limiter is `registers` at most points.
- Ablation note (R5, Q-R6-1): the V2b-acc32 -> V3 step changes the skeleton AND the launch bound: V3 uses
  `__launch_bounds__(BD, 1)`, V0-V2 use `(BD)`. Static diagnostic (compile only, `results/sass/r5/lb_diag/lb_diag.csv`,
  summary `lb_diag_summary.txt`): V3 rebuilt with `(BD)` changes registers in 555/576 instantiations (551 lower; alt/final
  median 0.723) and spills in 21 instantiations (frozen: 12; at R <= 2: 10 vs 6); V2 x4/x4acc32 rebuilt with `(BD, 1)`
  raises registers in 180/180 (median x1.830) and removes the 3 frozen V2 spills (K-3, `gemv_int4g32_v2_magicx4` B=8).
- V2/V1 known issues kept: K-1 (`gemv_mxint4_v1_shift` B=8 spill), K-3 (`gemv_int4g32_v2_magicx4` B=8 spill), K-4
  (`gemv_mxfp4_v1_lutlate`, `gemv_int4g128_v1_shiftlate` B=4 BD 64/128 spill). C-6 (FP16 vs FP32 V2 at B=8) is a dev-only
  observation; the same session re-timed V2 in `results/dev/r4/v3_sweep.csv` (no claim made here).

## 7. Correctness status per V3 entry (from `results/correctness/r4/final/summary.csv`)

| entry | fp32_accum | D1 | L1a/L1b/L1c | D2 | D3 (gating) | G1 | A1 | G2 | G2-S | R1 gating | R1 all draws | T4 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `gemv_mxfp4_v3_bitopx4acc32` | 1 | 1 | 1/1/1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| `gemv_mxint4_v3_magicx4acc32` | 1 | 1 | 1/1/1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| `gemv_int4g32_v3_magicx4acc32` | 1 | 1 | 1/1/1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| `gemv_int4g128_v3_magicx4acc32` | 1 | 1 | 1/1/1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| `gemv_mxfp4_v3_bitopx4` | 0 | 1 | 1/1/1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 0 | 1 |
| `gemv_mxint4_v3_magicx4` | 0 | 1 | 1/1/1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 0 | 1 |
| `gemv_int4g32_v3_magicx4` | 0 | 1 | 1/1/1 | 1 | 1(D-2:K-2) | 1 | 1 | 1 | 1 | 1 | 0 | 1 |
| `gemv_int4g128_v3_magicx4` | 0 | 1 | 1/1/1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 0 | 1 |
| `gemv_mxfp4_v3_bitopx4acc32xl1` | 1 | 1 | 1/1/1 | 1 | 1 | 1 | 1 | 1 | - | 1 | 1 | 1 |
| `gemv_mxint4_v3_magicx4acc32xl1` | 1 | 1 | 1/1/1 | 1 | 1 | 1 | 1 | 1 | - | 1 | 1 | 1 |
| `gemv_int4g32_v3_magicx4acc32xl1` | 1 | 1 | 1/1/1 | 1 | 1 | 1 | 1 | 1 | - | 1 | 1 | 1 |
| `gemv_int4g128_v3_magicx4acc32xl1` | 1 | 1 | 1/1/1 | 1 | 1 | 1 | 1 | 1 | - | 1 | 1 | 1 |
| `gemv_mxfp4_v3_bitopx4xl1` | 0 | 1 | 1/1/1 | 1 | 1 | 1 | 1 | 1 | - | 1 | 0 | 1 |
| `gemv_mxint4_v3_magicx4xl1` | 0 | 1 | 1/1/1 | 1 | 1 | 1 | 1 | 1 | - | 1 | 0 | 1 |
| `gemv_int4g32_v3_magicx4xl1` | 0 | 1 | 1/1/1 | 1 | 1(D-2:K-2) | 1 | 1 | 1 | - | 1 | 0 | 1 |
| `gemv_int4g128_v3_magicx4xl1` | 0 | 1 | 1/1/1 | 1 | 1 | 1 | 1 | 1 | - | 1 | 0 | 1 |

Tolerance: `tests/tolerance.json` (unchanged, git hash-object 26b6cdf9c108a303369749dce7eb60f3cad0c41d) with rule OVF-1
(`tests/TEST_PLAN.md`). FP16 entries: R1 "all draws" = 0 only through the non-gating classes `large_s1e3` / `adv_cancel`;
K-2 (FP16 INT4_G32, one output of golden `gemv_int4g32_b8`) is an FP16 range limitation (`docs/KNOWN_ISSUES.md`).

## 8. Occupancy at the DEV-chosen defaults (from `results/occupancy/r4/final/occupancy.csv`)

| entry | shape | B | R | BD | XS | regs | dyn smem | blocks/SM | occupancy % | limiter | grid | waves |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `gemv_mxfp4_v3_bitopx4acc32` | 4096x4096 | 1 | 1 | 128 | REG | 54 | 0 | 9 | 75.0 | registers | 1024 | 0.669 |
| `gemv_mxfp4_v3_bitopx4acc32` | 14336x4096 | 1 | 1 | 128 | REG | 54 | 0 | 9 | 75.0 | registers | 3584 | 2.342 |
| `gemv_mxfp4_v3_bitopx4acc32` | 28672x8192 | 1 | 1 | 128 | REG | 54 | 0 | 9 | 75.0 | registers | 7168 | 4.685 |
| `gemv_mxfp4_v3_bitopx4acc32` | 4096x4096 | 8 | 2 | 256 | SMEM | 147 | 65536 | 1 | 16.7 | registers+shared_memory | 256 | 1.506 |
| `gemv_mxfp4_v3_bitopx4acc32` | 14336x4096 | 8 | 4 | 256 | SMEM | 234 | 65536 | 1 | 16.7 | registers+shared_memory | 448 | 2.635 |
| `gemv_mxfp4_v3_bitopx4acc32` | 28672x8192 | 8 | 1 | 128 | L1 | 163 | 0 | 3 | 25.0 | registers | 7168 | 14.055 |
| `gemv_mxint4_v3_magicx4acc32` | 4096x4096 | 1 | 1 | 128 | REG | 56 | 0 | 9 | 75.0 | registers | 1024 | 0.669 |
| `gemv_mxint4_v3_magicx4acc32` | 14336x4096 | 1 | 2 | 128 | REG | 79 | 0 | 6 | 50.0 | registers | 1792 | 1.757 |
| `gemv_mxint4_v3_magicx4acc32` | 28672x8192 | 1 | 1 | 128 | REG | 56 | 0 | 9 | 75.0 | registers | 7168 | 4.685 |
| `gemv_mxint4_v3_magicx4acc32` | 4096x4096 | 8 | 2 | 256 | SMEM | 148 | 65536 | 1 | 16.7 | registers+shared_memory | 256 | 1.506 |
| `gemv_mxint4_v3_magicx4acc32` | 14336x4096 | 8 | 4 | 256 | SMEM | 234 | 65536 | 1 | 16.7 | registers+shared_memory | 448 | 2.635 |
| `gemv_mxint4_v3_magicx4acc32` | 28672x8192 | 8 | 1 | 128 | L1 | 163 | 0 | 3 | 25.0 | registers | 7168 | 14.055 |
| `gemv_int4g32_v3_magicx4acc32` | 4096x4096 | 1 | 1 | 128 | REG | 56 | 0 | 9 | 75.0 | registers | 1024 | 0.669 |
| `gemv_int4g32_v3_magicx4acc32` | 14336x4096 | 1 | 1 | 128 | REG | 56 | 0 | 9 | 75.0 | registers | 3584 | 2.342 |
| `gemv_int4g32_v3_magicx4acc32` | 28672x8192 | 1 | 1 | 128 | REG | 56 | 0 | 9 | 75.0 | registers | 7168 | 4.685 |
| `gemv_int4g32_v3_magicx4acc32` | 4096x4096 | 8 | 2 | 256 | SMEM | 146 | 65536 | 1 | 16.7 | registers+shared_memory | 256 | 1.506 |
| `gemv_int4g32_v3_magicx4acc32` | 14336x4096 | 8 | 4 | 256 | SMEM | 196 | 65536 | 1 | 16.7 | registers+shared_memory | 448 | 2.635 |
| `gemv_int4g32_v3_magicx4acc32` | 28672x8192 | 8 | 1 | 128 | L1 | 154 | 0 | 3 | 25.0 | registers | 7168 | 14.055 |
| `gemv_int4g128_v3_magicx4acc32` | 4096x4096 | 1 | 1 | 128 | REG | 56 | 0 | 9 | 75.0 | registers | 1024 | 0.669 |
| `gemv_int4g128_v3_magicx4acc32` | 14336x4096 | 1 | 8 | 64 | REG | 168 | 0 | 6 | 25.0 | registers | 896 | 0.878 |
| `gemv_int4g128_v3_magicx4acc32` | 28672x8192 | 1 | 1 | 128 | REG | 56 | 0 | 9 | 75.0 | registers | 7168 | 4.685 |
| `gemv_int4g128_v3_magicx4acc32` | 4096x4096 | 8 | 4 | 256 | SMEM | 252 | 65536 | 1 | 16.7 | registers+shared_memory | 128 | 0.753 |
| `gemv_int4g128_v3_magicx4acc32` | 14336x4096 | 8 | 2 | 256 | SMEM | 148 | 65536 | 1 | 16.7 | registers+shared_memory | 896 | 5.271 |
| `gemv_int4g128_v3_magicx4acc32` | 28672x8192 | 8 | 1 | 128 | L1 | 154 | 0 | 3 | 25.0 | registers | 7168 | 14.055 |
| `gemv_mxfp4_v3_bitopx4` | 4096x4096 | 1 | 1 | 128 | REG | 52 | 0 | 9 | 75.0 | registers | 1024 | 0.669 |
| `gemv_mxfp4_v3_bitopx4` | 14336x4096 | 1 | 2 | 64 | REG | 74 | 0 | 12 | 50.0 | registers | 3584 | 1.757 |
| `gemv_mxfp4_v3_bitopx4` | 28672x8192 | 1 | 1 | 128 | REG | 52 | 0 | 9 | 75.0 | registers | 7168 | 4.685 |
| `gemv_mxfp4_v3_bitopx4` | 4096x4096 | 8 | 4 | 256 | SMEM | 228 | 65536 | 1 | 16.7 | registers+shared_memory | 128 | 0.753 |
| `gemv_mxfp4_v3_bitopx4` | 14336x4096 | 8 | 4 | 256 | SMEM | 228 | 65536 | 1 | 16.7 | registers+shared_memory | 448 | 2.635 |
| `gemv_mxfp4_v3_bitopx4` | 28672x8192 | 8 | 1 | 128 | L1 | 174 | 0 | 2 | 16.7 | registers | 7168 | 21.082 |
| `gemv_mxint4_v3_magicx4` | 4096x4096 | 1 | 1 | 128 | REG | 56 | 0 | 9 | 75.0 | registers | 1024 | 0.669 |
| `gemv_mxint4_v3_magicx4` | 14336x4096 | 1 | 2 | 128 | REG | 76 | 0 | 6 | 50.0 | registers | 1792 | 1.757 |
| `gemv_mxint4_v3_magicx4` | 28672x8192 | 1 | 1 | 128 | REG | 56 | 0 | 9 | 75.0 | registers | 7168 | 4.685 |
| `gemv_mxint4_v3_magicx4` | 4096x4096 | 8 | 4 | 256 | SMEM | 228 | 65536 | 1 | 16.7 | registers+shared_memory | 128 | 0.753 |
| `gemv_mxint4_v3_magicx4` | 14336x4096 | 8 | 4 | 256 | SMEM | 228 | 65536 | 1 | 16.7 | registers+shared_memory | 448 | 2.635 |
| `gemv_mxint4_v3_magicx4` | 28672x8192 | 8 | 1 | 128 | L1 | 175 | 0 | 2 | 16.7 | registers | 7168 | 21.082 |
| `gemv_int4g32_v3_magicx4` | 4096x4096 | 1 | 2 | 64 | REG | 80 | 0 | 12 | 50.0 | registers | 1024 | 0.502 |
| `gemv_int4g32_v3_magicx4` | 14336x4096 | 1 | 2 | 128 | REG | 80 | 0 | 6 | 50.0 | registers | 1792 | 1.757 |
| `gemv_int4g32_v3_magicx4` | 28672x8192 | 1 | 1 | 128 | REG | 80 | 0 | 6 | 50.0 | registers | 7168 | 7.027 |
| `gemv_int4g32_v3_magicx4` | 4096x4096 | 8 | 2 | 256 | SMEM | 141 | 65536 | 1 | 16.7 | registers+shared_memory | 256 | 1.506 |
| `gemv_int4g32_v3_magicx4` | 14336x4096 | 8 | 2 | 256 | SMEM | 141 | 65536 | 1 | 16.7 | registers+shared_memory | 896 | 5.271 |
| `gemv_int4g32_v3_magicx4` | 28672x8192 | 8 | 1 | 128 | L1 | 191 | 0 | 2 | 16.7 | registers | 7168 | 21.082 |
| `gemv_int4g128_v3_magicx4` | 4096x4096 | 1 | 1 | 128 | REG | 80 | 0 | 6 | 50.0 | registers | 1024 | 1.004 |
| `gemv_int4g128_v3_magicx4` | 14336x4096 | 1 | 1 | 128 | REG | 80 | 0 | 6 | 50.0 | registers | 3584 | 3.514 |
| `gemv_int4g128_v3_magicx4` | 28672x8192 | 1 | 1 | 128 | REG | 80 | 0 | 6 | 50.0 | registers | 7168 | 7.027 |
| `gemv_int4g128_v3_magicx4` | 4096x4096 | 8 | 4 | 256 | SMEM | 252 | 65536 | 1 | 16.7 | registers+shared_memory | 128 | 0.753 |
| `gemv_int4g128_v3_magicx4` | 14336x4096 | 8 | 2 | 256 | SMEM | 143 | 65536 | 1 | 16.7 | registers+shared_memory | 896 | 5.271 |
| `gemv_int4g128_v3_magicx4` | 28672x8192 | 8 | 1 | 128 | L1 | 191 | 0 | 2 | 16.7 | registers | 7168 | 21.082 |
| `gemv_mxfp4_v3_bitopx4acc32xl1` | 4096x4096 | 8 | 2 | 256 | L1 | 175 | 0 | 1 | 16.7 | registers | 256 | 1.506 |
| `gemv_mxfp4_v3_bitopx4acc32xl1` | 14336x4096 | 8 | 4 | 256 | L1 | 245 | 0 | 1 | 16.7 | registers | 448 | 2.635 |
| `gemv_mxfp4_v3_bitopx4acc32xl1` | 28672x8192 | 8 | 1 | 128 | L1 | 163 | 0 | 3 | 25.0 | registers | 7168 | 14.055 |
| `gemv_mxint4_v3_magicx4acc32xl1` | 4096x4096 | 8 | 2 | 256 | L1 | 174 | 0 | 1 | 16.7 | registers | 256 | 1.506 |
| `gemv_mxint4_v3_magicx4acc32xl1` | 14336x4096 | 8 | 4 | 256 | L1 | 241 | 0 | 1 | 16.7 | registers | 448 | 2.635 |
| `gemv_mxint4_v3_magicx4acc32xl1` | 28672x8192 | 8 | 1 | 128 | L1 | 163 | 0 | 3 | 25.0 | registers | 7168 | 14.055 |
| `gemv_int4g32_v3_magicx4acc32xl1` | 4096x4096 | 8 | 2 | 256 | L1 | 172 | 0 | 1 | 16.7 | registers | 256 | 1.506 |
| `gemv_int4g32_v3_magicx4acc32xl1` | 14336x4096 | 8 | 4 | 256 | L1 | 216 | 0 | 1 | 16.7 | registers | 448 | 2.635 |
| `gemv_int4g32_v3_magicx4acc32xl1` | 28672x8192 | 8 | 1 | 128 | L1 | 154 | 0 | 3 | 25.0 | registers | 7168 | 14.055 |
| `gemv_int4g128_v3_magicx4acc32xl1` | 4096x4096 | 8 | 4 | 256 | L1 | 255 | 0 | 1 | 16.7 | registers | 128 | 0.753 |
| `gemv_int4g128_v3_magicx4acc32xl1` | 14336x4096 | 8 | 2 | 256 | L1 | 171 | 0 | 1 | 16.7 | registers | 896 | 5.271 |
| `gemv_int4g128_v3_magicx4acc32xl1` | 28672x8192 | 8 | 1 | 128 | L1 | 154 | 0 | 3 | 25.0 | registers | 7168 | 14.055 |
| `gemv_mxfp4_v3_bitopx4xl1` | 4096x4096 | 8 | 4 | 256 | L1 | 254 | 0 | 1 | 16.7 | registers | 128 | 0.753 |
| `gemv_mxfp4_v3_bitopx4xl1` | 14336x4096 | 8 | 4 | 256 | L1 | 254 | 0 | 1 | 16.7 | registers | 448 | 2.635 |
| `gemv_mxfp4_v3_bitopx4xl1` | 28672x8192 | 8 | 1 | 128 | L1 | 174 | 0 | 2 | 16.7 | registers | 7168 | 21.082 |
| `gemv_mxint4_v3_magicx4xl1` | 4096x4096 | 8 | 4 | 256 | L1 | 254 | 0 | 1 | 16.7 | registers | 128 | 0.753 |
| `gemv_mxint4_v3_magicx4xl1` | 14336x4096 | 8 | 4 | 256 | L1 | 254 | 0 | 1 | 16.7 | registers | 448 | 2.635 |
| `gemv_mxint4_v3_magicx4xl1` | 28672x8192 | 8 | 1 | 128 | L1 | 175 | 0 | 2 | 16.7 | registers | 7168 | 21.082 |
| `gemv_int4g32_v3_magicx4xl1` | 4096x4096 | 8 | 2 | 256 | L1 | 245 | 0 | 1 | 16.7 | registers | 256 | 1.506 |
| `gemv_int4g32_v3_magicx4xl1` | 14336x4096 | 8 | 2 | 256 | L1 | 245 | 0 | 1 | 16.7 | registers | 896 | 5.271 |
| `gemv_int4g32_v3_magicx4xl1` | 28672x8192 | 8 | 1 | 128 | L1 | 191 | 0 | 2 | 16.7 | registers | 7168 | 21.082 |
| `gemv_int4g128_v3_magicx4xl1` | 4096x4096 | 8 | 4 | 256 | L1 | 254 | 0 | 1 | 16.7 | registers | 128 | 0.753 |
| `gemv_int4g128_v3_magicx4xl1` | 14336x4096 | 8 | 2 | 256 | L1 | 243 | 0 | 1 | 16.7 | registers | 896 | 5.271 |
| `gemv_int4g128_v3_magicx4xl1` | 28672x8192 | 8 | 1 | 128 | L1 | 191 | 0 | 2 | 16.7 | registers | 7168 | 21.082 |

Limiter = argmin of per-resource block limits (registers with 256-register warp granularity, shared memory incl. 1024 B
reserved per block, 1536 threads/SM, 24 blocks/SM), cross-checked against `cudaOccupancyMaxActiveBlocksPerMultiprocessor`;
rows where they differ say `undetermined` (80 of 1233 rows). All enabled points: `results/occupancy/r4/final/occupancy.csv`.

## 9. Evidence

ptxas logs `results/sass/r4/final/ptxas_v3_*.txt`; SASS check `results/sass/r4/final/sass_check_r4.txt` and loop histogram
`results/sass/r4/final/loop_hist.csv`; occupancy `results/occupancy/r4/final/occupancy.csv`; correctness
`results/correctness/r4/final/summary.csv` (and the raw CSVs next to it); dev sweep `results/dev/r4/`.
R5 freeze check (PLAN_5, `orchestration_a/REPORT_5.md`): rebuilt ptxas logs identical to R4 final
(`results/sass/r5/ptxas_vs_r4final.diff` empty); compute-sanitizer 4 tools 0 errors (`results/correctness/r5/sanitizer/summary.csv`);
repeat determinism 0 events in 520 000 gating launches (`results/correctness/r5/repeat_*.csv`); O-1 = K-5 (`docs/KNOWN_ISSUES.md`).

## 10. V4 entries (tensor core, layout MMA16; V4 integration)

Source `src/gemv_v4.cu` / `src/gemv_v4_kernel.cuh`, notes `docs/V4_NOTES.md`. Not part of the `kernel-freeze` tag.

| entry | format | decode path | accumulation | layout | version | variant |
|---|---|---|---|---|---|---|
| `gemv_mxfp4_v4_mma` | MXFP4 | bit-op (`decode_repacked.cuh`) | FP32 (tensor core, see `docs/KNOWN_ISSUES.md` V4-TC) | MMA16 | 4 | `mma` |
| `gemv_mxint4_v4_mma` | MXINT4 | XOR + magic | FP32 (tensor core) | MMA16 | 4 | `mma` |
| `gemv_int4g32_v4_mma` | INT4_G32 | magic (1024 + zp) | FP32 (tensor core) | MMA16 | 4 | `mma` |
| `gemv_int4g128_v4_mma` | INT4_G128 | magic (1024 + zp) | FP32 (tensor core) | MMA16 | 4 | `mma` |

Weights must be in the MMA16 layout (`docs/PACKING.md` sec. 3.3); scales, zeros, x, y as for every other entry.
Per 32-element unit: two chained `mma.sync.m16n8k16` (FP16 A = dequantized weights of 16 rows, FP16 B = x, n = batch
padded to 8) on a zero accumulator give the in-unit FP32 partial, then `acc = fma(S, partial, acc)` in FP32 (late scale,
exact E8M0 incl. 0x00/0xFF). Cross-warp K sum in shared memory in fixed warp order (deterministic run to run).

### 10.1 `GemvParams` for V4 (meaning differs from V3)

| field | values | meaning for V4 | default (0) |
|---|---|---|---|
| `block_threads` | 128, 256, 512 | warps per block = `block_threads / 32` = KW, the warps that split K (warp `wk` takes the 128-k iterations `wk, wk+KW, ...`); all warps of a block share the same row tiles | 256 (KW = 8) |
| `rows_per_warp` | 16, 32, 64 | rows per warp = 16 * RT, RT = 16-row MMA tiles per warp (and per block, WM = 1); grid = `ceil(ceil(N/16) / RT)` blocks | 16 (RT = 1) |

- Instantiated grid: `block_threads` {128, 256, 512} x `rows_per_warp` {16, 32, 64} **except (512, 64)** (RT = 4 with
  16 warps: `__launch_bounds__(512, 1)` caps ptxas at 128 registers and it spills; not instantiated, returns
  `cudaErrorInvalidValue`), x B in {1, 2, 4, 8} x 4 formats = 128 instantiations, 0 spill (`results/sass/v4/ptxas_v4.txt`,
  summary `results/sass/v4/ptxas_v4_summary.txt`).
- Each field is resolved independently (0 -> default). Any other value (e.g. `block_threads` 64/96, `rows_per_warp`
  1/2/4/8/3/-1) returns `cudaErrorInvalidValue` with no launch (`tests/test_a/test_args.cu` V4 rows, `v4_test` entry rows).
- **B support: {1, 2, 4, 8}.** B = 16 and B = 32 are NOT covered (they would need n = 16/32 tiles; not built) and return
  `cudaErrorInvalidValue`; B < 8 runs the n = 8 tile with zero columns (lanes with g >= B load no x), so V4 time is nearly
  flat in B up to 8. B = 3 etc. are invalid as for every entry.
- N % 8 == 0 and K % 128 == 0 as for every entry; N % 16 == 8 uses the MMA16 half tile for the last 8 rows.
- Defaults RT = 1, KW = 8 (256 threads, 16 rows per warp) are **DEV-chosen** (shared RTX 5090, cold L2, one fixed config,
  `results/dev/v4/summary_v3_vs_v4.csv`); registers at the default: mxfp4 91, mxint4 93, int4g128 99, int4g32 106,
  4 KiB static smem, 2 blocks = 16 warps/SM (`results/dev/v4/v4_occupancy.txt`). No per-shape default table (unlike V3 sec. 5):
  the default does not depend on N, K or B. B's tool re-sweeps the 8 points; do not quote dev numbers.
- Output depends on the point: KW (and RT, via the grid) changes the summation order, so different points are not
  bit-identical (each is deterministic run to run); D2 (`dec_exh_*`, `exact_*`) is bit-exact at every point.

### 10.2 Dispatch between V3 and V4

**V3 and V4 are measured separately** (owner decision): every experiment records the V3 entries and the V4 entries as
their own rows; no measured row or table combines them into a "best of V3/V4" kernel. A dispatch rule (DEV observation,
`docs/V4_NOTES.md` sec. 5, `orchestration_b/ANALYSIS_V4.md`: V3 for B = 1, V4 for B = 2..8, V3 for B >= 16) is only an
**application recommendation**, to be re-checked on the measurement GPU; it is not implemented in any entry, and V4 does not
fall back to V3 (B = 16/32 return `cudaErrorInvalidValue`). The V4 B = 1 default policy is open (owner decision).

### 10.3 Correctness status (V4)

`v4_test` (8 template configs + the entry at 4 parameter sets, D2/D2s/D3/random/argument rows) 0 failing rows; registry runs:
`test_golden` (D2 at 8 points on `dec_exh_*`/`exact_*`, D3 on `gemv_*_b1/_b8`, `quant_*`), `test_grid` (8 points x 3 shapes x
B 1/2/4/8), `test_random` (B <= 8 draws), `test_layout` (L0m, L1b, L1c), `test_args` (A1 + G2): all V4 rows pass. Tolerance as
for every FP32 entry (u_acc = u32, OVF-1); the tensor-core accumulation is not IEEE RNE (`docs/KNOWN_ISSUES.md` V4-TC).
