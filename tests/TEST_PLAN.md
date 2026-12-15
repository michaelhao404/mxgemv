# TEST_PLAN.md (R0 skeleton; no kernel code yet)

Status: proposal from PLAN_0 (R0). Thresholds in `tests/tolerance.json` are a proposal to be agreed with B
(interface item "correctness tolerance"); once agreed they are fixed before any tuning (ground rule 6).
All device tests are compiled with the production flags recorded in `results/env/raw/compile_flags.txt`
(`-std=c++17 -O3 -lineinfo -gencode arch=compute_120,code=sm_120 -Xptxas -v -ftz=false -prec-div=true
-prec-sqrt=true -fmad=true`, no `--use_fast_math`). Development runs only, unless a formal slot is approved.
Host reference until B's FP32 reference lands: FP64 dequantize + `math.fsum`-equivalent exact sum (PACKING.md sec. 7).

| ID | Inputs | Expected result | Pass rule | Round |
|---|---|---|---|---|
| D1 Exhaustive device decode | Test kernel calls each device decode function (V0 LUT/shift, V2 bit-op, prmt LUT, smem LUT, INT4 magic, MXINT4 XOR path) on all 16x16 code pairs x 4 pair positions J x both lanes; the other 6 nibbles of the word randomized (seed logged). INT4: all 16 q x zp in {0,1,7,8,15,255}. MXINT4: via XOR 0x88888888 + zp 8. E8M0: all 256 bytes through `e8m0_to_f32`. Raw FP16 / FP32 bits written to a host buffer. | PACKING.md sec. 2 table, bit-exact, incl. -0 (code 0x8 keeps sign bit), +-0.5, +-6; E8M0 0x00 -> bits 0x00400000, 0xFF -> NaN, 1..254 -> 2^(s-127). | 0 mismatches (bitwise; NaN = any NaN) | R1 (LUT/shift paths), R3 (every V2 path) |
| D2 Golden decode on device | `tests/golden/dec_exh_*` (B=4) and `tests/golden/exact_*` (B=2), each kernel in its layout (`W_plain.u8` or `W_repacked.u8`). | `y` equals `y_ref.f16` (= fp16(y_ref)) bit for bit; rows with an 0xFF scale are NaN. | 0 mismatches. Open point for Planner: PACKING.md does not specify the sign of a zero output; `dec_exh` contains -0 references (rows with 0x00/0x01 scales underflow); proposal: compare +0 and -0 as equal for `y`, keep sign-exact for decoded weights (D1). | R1, every later round |
| D3 Golden random | `tests/golden/gemv_*_b1`, `gemv_*_b8`, `quant_*` | within tolerance of `y_ref.f64` (tolerance.json formula) | all elements pass; max abs / max rel / rel L2 logged | R1, every later round |
| R1 Random | >= 100 seeded draws per format (seeds logged). Shapes N in {8, 64, 4096}, K in {128, 1024, 4096}, B in {1,2,4,8}; B in {16,32}: compile + 5 draws. Weight dists: normal, heavy-tailed with outliers, uniform. Activation classes: normal (sigma 1), large (sigma 1e3, plus one case built to overflow FP16 block partials), tiny (sigma 1e-5, FP16 subnormal range). | within tolerance of FP64 reference | FP32-accum variants: all pass. FP16-accum variants on adversarial-large: outcome (pass / inf / fail) recorded and reported as a limitation, never hidden. CSV: kernel, format, N, K, B, draw, seed, max_abs, max_rel, rel_l2, pass. | R1 onward |
| A1 Alignment / argument | pointer offsets of 2/4/8 bytes on each of W_packed, scales, zeros, x, y; K=64, K=200, N=12, B=3; null `zeros` for INT4; non-null `zeros` for MX; wrong `fmt`. 16-byte offsets. | invalid cases: `cudaErrorInvalidValue` and no launch (check with a sentinel-filled `y` that stays untouched); 16-byte offsets: PASS | all as expected | R1 |
| L1 Plain vs repacked | host: `tests/golden/check_golden.py` (decode(plain) == decode(repacked), repack(plain) == file). Device: same version family with layout as template parameter. | host: bitwise identical; device: `exact_*` bit-identical; random cases both within tolerance | host check exits 0; device max abs |y_plain - y_repacked| reported | R0 (host, done), R3 (device) |
| D1-V2 Exhaustive REPACKED decode | Production `src/decode_repacked.cuh` symbols in a test kernel (`tests/test_a/test_decode.cu`): bit-op, prmt, smem LUT (table filled by `smem_lut_init` + barrier), INT4 magic (both INT4 formats, zp in {0,1,7,8,15,255}), MXINT4 XOR 0x88888888 + 1032; all 16x16 (even, odd) code pairs x J = 0..3 x 4 reps, other 6 nibbles random (seed 20261128300). | raw half2 bits = FP16 of PACKING sec. 2 (MXFP4 code 8 -> 0x8000; INT: fp16(q - zp)) | 0 mismatches per path | R3 |
| L0 Host repack | `tests/test_a/common/repack.h` `repack_plain()` (from PACKING sec. 3.2 only): worked example 0x76543210 -> 0x75316420 and `repack_plain(W_plain.u8) == W_repacked.u8` for the 20 golden cases (`tests/test_a/test_layout.cu`). | byte-identical | 21/21 PASS | R3 |
| L1a/L1b/L1c Layout equivalence (device) | (a) 4096 random words: every V2 path on repack(word) vs `DecodePlain::elem` (INT: elem - zp) on the plain word, all 8 elements, FP32 bits; (b) 12 R1-style problems per format (seeds 20261128400+i): L2 (PLAIN) vs every REPACKED kernel; (c) each REPACKED kernel fed PLAIN bytes of `dec_exh_<f>`. Replaces the "layout as template parameter" device test (PLAN_3 I-10). | (a) bit-identical; (b) both within tolerance, max abs diff reported; (c) >= 1 mismatch (sensitivity) | as stated | R3 |
| G1 Golden self-check | `tests/golden/gen_golden.py` twice | identical sha256 for every file; `check_golden.py` exits 0 | as stated | R0 (done), rerun if generator changes |
| L0m Host MMA16 repack (V4) | `tests/test_a/common/v4_repack.h` `repack_mma16()` (from V4_NOTES sec. 2 / PACKING.md sec. 3.3) on `W_plain.u8` vs golden `W_mma16.u8` (written by `gen_golden.py`), 20 golden cases; invalid packer input (N % 8 != 0, K % 64 != 0, wrong size) (`tests/test_a/test_layout.cu`). Host: `check_golden.py` decodes `W_mma16.u8` back to codes. | byte-identical; invalid input -> empty result; decode(mma16) == decode(plain) | 21/21 PASS (L0m); check_golden exit 0 | V4 integration |
| V4-D2/D3 Golden (registry) | `test_golden`: each V4 entry at its 8 GemvParams points (block_threads {128,256,512} x rows_per_warp {16,32,64} minus (512,64)) on the golden cases, W from `W_mma16.u8` | D2 bit-exact (no `d2_expect.json` override applies, version 4); D3 within tolerance (u_acc = u32, OVF-1) | 0 failing V4 rows | V4 integration |
| V4-G1/R1/L1/A1 (registry) | `test_grid` (8 points x 3 shapes x B 1/2/4/8), `test_random` (B <= 8 draws, point d % 8), `test_layout` L1b (V4 vs PLAIN L2 kernel) and L1c (V4 fed PLAIN and REPACKED bytes of `dec_exh_*`: >= 1 mismatch), `test_args` (A1 incl. V4 GemvParams rows, B=16/32 invalid; G2 graph capture) | as for FP32 entries; V4 output is not compared bitwise with V3 or across V4 points | all V4 rows pass | V4 integration |
| V4-T `v4_test` | template configs + entry points, D2/D2s (stacked N=40: full + half tile)/D3/random/argument rows, registry rows (48 entries, V4 rows version 4, MMA16, fp32_accum 1) | as in the file header | 0 failing rows | V4 integration |

Notes
- `dec_exh_*` bit-exactness premise (also in each manifest note): in-unit partial sums of <= 8 nonzero terms in FP16
  or FP32, scale applied once per unit (or per element) in FP32, cross-unit sum in FP32. A kernel that keeps an
  INT4-g128 group partial in FP16 across 4 units could break it for zp = 255 rows; then D2 on that case is reported,
  not silently relaxed.
- C-1 (R1, PLAN_1 sec. 1.3): the "(or per element)" part of the `dec_exh_*` premise is wrong for the MX cases. In
  `dec_exh_mxfp4` and `dec_exh_mxint4`, row 2 has scale 0xFE (2^127) in unit 0; with per-element FP32 scaling `2^127*e`
  overflows for |e| >= 2 with both signs, so the sum is NaN while `y_ref.f16` is +-inf (4 outputs per case, b = 0..3).
  The golden data are unchanged and correct; kernels with late (per-unit) scaling match `y_ref.f16` there.
- D2 expectation overrides: `tests/d2_expect.json` (only those 4 outputs per MX `dec_exh` case, only for per-element
  scaling kernels = V0/V1; expected NaN, a kernel giving +-inf there fails). Harness: `tests/test_a/test_golden.cu`.
- `exact_*` premise: every |w x| is a multiple of 2^-2 and sum_k |w x| <= 512 per output (checked by
  `check_golden.py`), so every partial sum in any order is exact in FP16; any correct kernel must be bit-exact.
- Tolerance (tolerance.json) is a worst-case bound; because a dropped 32-element unit could hide under it for
  K = 4096 with FP16 accumulation, D2 bit-exactness is an additional gate.

R3 rules (PLAN_3 sec. 1.4 and 4.4)
- **OVF-1 (FP16 overflow band)**, all kernels, decided before any V2 result: with `e_acc = abs_floor + (c_blk*u_acc +
  (K/32+16)*u32) * S` (the tolerance bound minus `rel_out*|ref|`, same `tests/tolerance.json` constants, file unchanged),
  (a) `fp16(ref)` finite, `y = sign(ref)*inf` and `|ref| + e_acc >= 65520` -> pass (counted `n_ovf_band`);
  (b) `fp16(ref) = +-inf`, `y = sign(ref)*65504` and `|ref| - e_acc < 65520` -> pass (counted `n_ovf_band`).
  Everything else unchanged: NaN ref needs NaN y; wrong-sign inf, NaN y with non-NaN ref, and finite y with
  `|y - ref| > bound` fail (`n_inf_unexp`, `n_nan_unexp`, `n_oob`). `u_acc` = u32 if `fp32_accum = 1`, else u16.
  `sign(ref)` is the sign bit of the FP64 reference (ref = +0.0 counts as positive). Implementation `tests/test_a/common/tol.h`;
  unit self-test (6 cases) in `tests/test_a/ref_selfcheck.cu`. OVF-1 was introduced after the R1 draw-5 observation.
- **FP16-accumulation gating classes (R1)**: FP32-accum kernels (V0, V1, V1late, V2b-acc32) must pass every R1 class
  (101 draws incl. draw 100 `adv_cancel`). FP16-accum kernels (V2, V2b) must pass `normal_s1`, `tiny_s1e-5`, D2 and D3;
  for `large_s1e3`, `adv_60000_samesign` and `adv_cancel` the outcome is recorded per kernel (pass / unexpected inf /
  unexpected NaN / finite out-of-bound), not gating. The bound does not model FP16 subnormal underflow; a `tiny_s1e-5`
  failure is reported, the bound is not changed.
- D2 overrides (`tests/d2_expect.json`) apply only to per-element-scaling kernels (`version <= 1`, variant not ending
  in `late`); V1late and V2 kernels have none. REPACKED kernels read the golden `W_repacked.u8`.

R4 rules and tests (PLAN_4 sec. 6 T2/T3; V3 entries)
- D2/D3 for V3: every enabled (R, BD) point at the golden case's B (XS from the entry policy); `xl1` entries only at B = 8.
  D3 for FP16 V3 entries (rule D-2): must pass except the output reproduced exactly by the host FP16 emulation (K-2:
  `gemv_int4g32_b8`, b=6, n=2); failing outputs are listed in `d3_failures.txt`.
- **G1 grid test** (`tests/test_a/test_grid.cu`): every enabled point of every V3 entry x (N, K) in {(8,128), (200,1152), (72,4096)}
  x B in {1,2,4,8,16,32}; normal x, y pre-filled with 0x7E00 (unwritten output fails), tolerance + OVF-1.
- **G2-S** (`tests/test_a/test_g2s.cu`, own process): first-ever call of each production entry at a 64 KiB SMEM point (N=64,
  K=4096, B=8) inside a Global-mode capture (one-time `cudaFuncSetAttribute` during capture); graph vs direct launch
  bit-identical.
- **A1 V3 rows**: rows_per_warp 3/16/-1 invalid; R 1/2/4/8 x BD valid iff enabled; B=16 with R=4 invalid; every
  spill-excluded point invalid; `xl1` with B != 8 invalid; V0-V2 with rows_per_warp = 3 still valid. `xl1` entries use golden
  `gemv_<fmt>_b8` and expect their production twin's output bit for bit (V3 output does not depend on R, BD, XS).
- **R1 V3**: draw d uses R = {1,2,4,8}[d % 4] (min(R, 2) for B >= 16) and the draw's BD; a non-enabled point falls back to the
  default (`r1_v3_points.txt`); `xl1` entries run only the 25 B = 8 draws. Gating as R3 (ACC32 all draws; FP16 normal/tiny).
- **L1b/L1c V3**: V3 entries enter L1b/L1c as REPACKED kernels; `xl1` L1c compares PLAIN vs REPACKED bytes of
  `gemv_<f>_b8` through the same kernel (>= 1 mismatch required).
- **T4 V3** (`tests/tools/sass_check_r4.py`): per enabled point 0 spill/LDL/STL (B <= 8), 0 indexed LDC, 0 BAR/STS in the unit
  loop and after it, BAR total 0 (REG/L1) or 1 (SMEM), SHFL.BFLY = 5RB, unit-loop LDG.128 = upi*(R + 4B) (REG),
  upi*(R + 4RB) (L1), or LDG.128 = upi*R and LDS.128 = upi*4RB (SMEM).
- **S1 sanitizer** (R5, `results/correctness/r5/sanitizer/run_sanitizer.sh`): compute-sanitizer memcheck (`--leak-check full`)
  on G1, A1+G2, G2-S, `test_repeat M3 3 @spec_sanitize.txt`; racecheck (`--racecheck-report all`) on G1, G2-S; synccheck on G1,
  test_repeat; initcheck on G1. Pass = every log 0 errors (racecheck 0 errors and 0 warnings) and every test exit 0.
- **RD repeat determinism** (R5, `tests/test_a/test_repeat.cu`): per config y0 (in-stream launch) within tolerance, then >= 5000
  launches (>= 20000 for the R4 O-1 configs) compared bitwise (+0 == -0) with y0 in modes M1 (run_kernel), M2 (fully
  in-stream), M3 (CUDA graph), each optionally +S (own spin kernel on a second stream). Pass = 0 events and 0 errors in
  M1/M2/M3/+S; M0 (pre-fix fill without sync) is a diagnostic control and never gates.
