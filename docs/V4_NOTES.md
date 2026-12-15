# V4 working notes (Member A; no paper text)

Status (V4 integration, owner-approved): V4 is now REGISTERED (`gemv_<fmt>_v4_mma`, version 4, `Layout::MMA16`,
`GEMV_API_VERSION 2`); sec. 2 is normative as `docs/PACKING.md` sec. 3.3; parameters in `TUNABLES.md` sec. 10; tensor-core
rounding in `docs/KNOWN_ISSUES.md` V4-TC. Sec. 9 items 1-3 are done on A's side (B's part: `docs/V4_INTEGRATION_FOR_B.md`);
items 4-5 (tolerance wording, B = 1 policy) and a freeze tag covering V4 are open owner decisions. NOT frozen. The sections
below are the prototype record and are unchanged (where they say "not registered" or "PACKING.md stays untouched", that was
the state before the integration).

All timings below are DEV numbers from a shared RTX 5090 (GPU 0, 12-19 % foreign load during the runs), 2026-11-28,
CUDA 13.2, production flags (`results/env/raw/compile_flags.txt`). They are not paper data. Method for every number:
cold L2 (cudaMemsetAsync of 2*l2CacheSize + 16 MiB queued before the start event, not timed, as B's `time_events`),
CUDA events, median of 50 launches after 5 warm-ups (`tests/test_a/common/v4_time.h`). Event resolution on this machine
is ~2.05 us and events add ~2.3 us of fixed overhead (orchestration_b/ANALYSIS_V3_VS_FLUTE.md (a)), so 4096x4096 numbers
are quantized (10.24 / 12.29 / 14.3 ...). Shapes are N x K: 4096x4096, 4096x14336, 8192x28672.

## 1. Phase 1 probes (`tests/test_a/v4_probe.cu`, raw `results/dev/v4/phase1_probe.csv`)
Probe kernel = copy of the V3 unit loop (MXFP4 bit-op, FP32 accumulation); its REG/L1 variants are bit-identical to the
registered `gemv_mxfp4_v3_bitopx4acc32{,xl1}` at the same (R, BD) and time the same.
- (a) x path cost. B=8, R=1, BD=128 (L1 x path): 8192x28672 288.6 us -> 90.1 us with x replaced by register constants
  (= the B=1 time, 87.6); 4096x14336 79.9 -> 26.6; 4096x4096 26.6 -> 10.2. B=4 (REG x path, R=4): 147.5 -> 114.8,
  44.96 -> 34.8, 16.4 -> 14.1. So at B=8 about 2/3 of V3's time is the x operand, at B=4 about 1/4.
- Lane-stride hypothesis (L1 path, 64 B lane stride = 16 lines per ld.v4) CONFIRMED in part: same bytes, coalesced
  lane->address map (wrong y, timing only): 288.6 -> 184.6 us (8192x28672), 79.9 -> 55.3, 26.6 -> 20.2 (R=1, BD=128).
- (b) fewer registers / more warps (minBlocksPerSM 4 or 8 in `__launch_bounds__`): never faster, often much slower
  (e.g. B=4 R=4 BD=64 minB=8: 147.5 -> 475 us, spills). Direction (C) dropped.
- (c) the tensor-core microbenchmark is MODE 1/2 of the V4 kernel (sec. 3, 5): MODE 2 (no x load) is 0-8 % faster than
  full V4 on the two large shapes, MODE 1 (no decode) equal to full V4 -> V4 is close to the memory limit there.

## 2. MMA16 weight layout (normative for a future packer; PACKING.md stays untouched)
Codes `c(n,k)` and nibble encodings exactly as PACKING.md sec. 2; scales and zeros arrays unchanged (PACKING.md sec. 4).
Only `W_packed` changes. Size N*K/2 bytes, no padding. Row tile `T` = rows 16T..16T+15, tile base byte offset `T*8*K`.
Chunk `c` = k in [64c, 64c+64) (two 32-element units u = 2c, 2c+1). Lane `l` (g = l/4, t = l%4).
- Full tile (16T+16 <= N): 16 bytes per (c, l) at `T*8K + (32c + l)*16`, words j = 0..3 (unit u = 2c + j/2, s = j%2,
  k = 32u + 8t + 4s), word = `pack_word(e)` (PACKING.md sec. 3.2) with
  `e = {c(r0,k), c(r0,k+1), c(r1,k), c(r1,k+1), c(r0,k+2), c(r0,k+3), c(r1,k+2), c(r1,k+3)}`, r0 = 16T+g, r1 = r0+8.
  Pair J of the word is mma A-fragment register J; the in-unit k permutation (mma k 2t+i -> 8t+4s+i, 2t+8+i ->
  8t+4s+2+i) is the same for A and B, so each lane's x fragment for a whole unit is one 16-byte load x[b][32u+8t..+7].
- Half tile (N % 16 == 8, last tile): 8 bytes per (c, l) at `T*8K + (32c + l)*8`, word h = 0..1 is the REPACKED word of
  row 16T+g, elements k = 32(2c+h) + 8t .. +7 (pack_word of 8 consecutive codes).
- Host reference packer: `tests/test_a/common/v4_repack.h` (`repack_mma16`, from PLAIN), written from this section only.

## 3. Kernel (`src/gemv_v4_kernel.cuh`, entries `src/gemv_v4.{h,cu}`)
- `mma.sync.m16n8k16.row.col.f32.f16.f16.f32`: A = 16 rows x 16 k of dequantized FP16 weights (decoders unchanged from
  decode_repacked.cuh: MXFP4 bit-op, MXINT4/INT4 magic), B = x (n = batch; B < 8 -> zero columns, lanes g >= B load
  nothing). Per unit: two chained mma on a zero accumulator = in-unit FP32 partial, then `acc = fma(S, partial, acc)`
  (late FP32 scale, exact E8M0 incl. 0x00/0xFF; INT4 FP16 scale, zero-point via magic number per row).
- Block = WM x KW warps; warp owns RT 16-row tiles and K iterations it = wk, wk+KW, ... (128 k each); register double
  buffer (next iteration's W/scale/x loads issued before the current mma); cross-warp K sum in shared memory in fixed
  warp order (deterministic; one barrier after the loop). Entry default RT=1, WM=1, KW=8 (256 threads).
- Covers B in {1, 2, 4, 8}. B=16/32 not covered (would need n=16/32 tiles; not tried).

## 4. Correctness (`build/v4_test results/dev/v4`, csv `results/dev/v4/v4_test.csv`, failures file empty)
8 kernel configs (RT,WM,KW) in {(1,1,4),(1,1,8),(2,1,4),(2,2,4),(4,1,4),(1,4,2),(1,1,1),(2,1,8)} x 4 formats, plus the
entry points at 4 parameter sets: D2 `dec_exh_*` (B=4) and `exact_*` (B=2) bit-exact; D2s = same golden rows stacked
to N=40 (full + full + half tile) bit-exact; D3 `gemv_*_b1/_b8`, `quant_*` within tolerance (u_acc = u32, OVF-1);
106 random draws per format (N in {8, 24, 64, 4096}, K in {128, 1024, 4096, 8192}, B in {1, 2, 4, 8}, uniform/peaked/
outlier codes, normal/large/tiny x, 22 adversarial draws incl. adv_60000_samesign and adv_cancel at B=8); entry-point
argument contract (B=16, B=3, N=12, K=64, K=200, x+2 B, wrong fmt, zeros mismatch, bt=64, rpw=8, bt=512+rpw=64:
cudaErrorInvalidValue, y untouched). Result: 0 failing rows of 3796 (incl. 180 entry-point rows). Max bound ratio 0.498 (FP16 output
rounding). compute-sanitizer memcheck on the whole v4_test: 0 errors. D2 was never broken by tensor-core accumulation.
- Tensor-core rounding (`tests/test_a/v4_mma_semantics.cu`, `results/dev/v4/mma_semantics.txt`): the SM120 f32
  accumulation is NOT IEEE RNE. Ties and 0.75-ulp cases round toward zero (1024 - 2^-15 -> 0x447fffff, RNE gives 1024;
  1024 + 3*2^-15 -> 1024, RNE gives 1024 + 2^-13), and with mixed magnitudes the small terms are aligned/truncated to the
  largest product (16-term example: 995.62988 vs fp32(exact) 995.63031, ~7 ulp). The tolerance term c_blk*u32*S covers
  this (S >= max |product|), but the argument rests on undocumented alignment width -> risk R1 below.

## 5. Timing (cold L2, DEV; raw `results/dev/v4/v4_bench_*_r2.csv`, table `results/dev/v4/summary_v3_vs_v4.csv`)
V4 = entry default (RT=1, WM=1, KW=8), one fixed config. V3 best = best of the 12 enabled (R, BD) points at the same
B, measured the same way (optimistic for V3). us; ratio = V3 best / V4.
| fmt | NxK | B=4 V3 best | B=4 V4 | ratio | B=8 V3 best | B=8 V4 | ratio |
|---|---|---|---|---|---|---|---|
| mxfp4 | 4096x4096 | 16.4 | 12.3 | 1.33 | 22.0 | 12.3 | 1.79 |
| mxfp4 | 4096x14336 | 43.0 | 26.6 | 1.62 | 79.9 | 26.6 | 3.00 |
| mxfp4 | 8192x28672 | 103.9 | 88.1 | 1.18 | 286.7 | 90.5 | 3.17 |
| mxint4 | 8192x28672 | 100.8 | 88.1 | 1.14 | 286.7 | 90.6 | 3.17 |
| int4g32 | 8192x28672 | 116.7 | 96.7 | 1.21 | 282.1 | 98.4 | 2.87 |
| int4g128 | 8192x28672 | 112.6 | 86.5 | 1.30 | 280.6 | 90.1 | 3.11 |
FLUTE FP4 g128 for reference only (B's ANALYSIS (b), events / CUPTI): B=4 12.3/10.0, 30.2/27.1, 100.0/95.5; B=8
12.3/10.3, 30.7/27.1, 98.3/95.6. V4 at B=8 8192x28672 = 90.5 us = 1.38 TB/s on W+scales (~93 % of B's measured 1477 GB/s).
B=1: V4 is slower than V3 on 4096x4096 (11.8 vs 10.2) and 4096x14336 (26.4 vs 24.6; 24.6 with KW=16), equal on
8192x28672 (86.5 vs 87.6). B=2: V4 >= V3 everywhere (1.00-1.18). -> V4 is meant for B in {2, 4, 8}; keep V3 for B=1.

## 6. What did not work / not done
- Register capping of V3 (more warps/SM): slower (sec. 1). RT=4 with 512 threads: ptxas cap 128 regs -> spills, not
  instantiated. WM > 1 (M-split warps sharing x via L1): no gain over WM=1. KW=4 at B=8 on mid shapes: 1.5x slower than KW=8.
- (B) cp.async/TMA K-tile pipeline: not built; V4 is already within ~6 % of the copy peak on 8192x28672 and the x
  path costs <= 8 % there (MODE 2), so the remaining headroom is small; 4096x4096 is launch/event-overhead bound.

## 7. Registers / occupancy (ptxas -v `results/sass/v4/ptxas_v4.txt`, summary `ptxas_v4_summary.txt`, `results/dev/v4/v4_occupancy.txt`)
Default RT=1 KW=8: mxfp4 91, mxint4 93, int4g128 99, int4g32 106 registers, 0 spill in all 128 entry instantiations,
4 KiB static smem, 2 blocks = 16 warps/SM (register-limited), independent of B. RT=4 KW=8: 200-255 regs, 8 warps/SM.

## 8. Open risks
- R1 tensor-core accumulation is truncating and its alignment width is undocumented: tolerance holds in every test, but
  the error model differs from the FP32-FMA argument behind c_blk; outputs differ from V3 in the last bits (not bitwise).
- R2 summation order depends on KW (and RT, which changes the grid): bitwise results differ between configs (each
  deterministic run-to-run; RD repeat test not run for V4).
- R3 DEV-only defaults on a shared GPU; no racecheck/synccheck/initcheck run yet; no graph-capture test (no allocation or
  sync in the entry, same as V3); not checked on the 5070 Ti.
- R4 MMA16 layout is incompatible with REPACKED: V4 needs its own packed weights (memory or repack cost in an inference stack).

## 9. To agree with Member B / the owner before V4 can enter the registry
1. New `Layout` value (e.g. `MMA16 = 2`) in gemv_api.h and a PACKING.md section (copy of sec. 2 above) = API version bump.
2. B's packer emits MMA16 (or repacks from PLAIN) and is checked byte for byte; golden files gain `W_mma16.u8`
   (gen_golden.py + check_golden.py) - today the repack exists only in A's test code.
3. Registry: 4 new entries (`gemv_<fmt>_v4_mma`, version 4, fp32_accum 1) -> B's tests that hard-code 44 A kernels,
   the D2 override criterion (version <= 1) and B's layout switch must be updated; GemvParams meaning for V4
   (block_threads = K-split warps, rows_per_warp = 16*RT) must be documented in TUNABLES.md.
4. Tolerance wording: accept that the in-unit FP32 partial comes from tensor cores (round-toward-zero), or add a gate.
5. B in {16, 32} stays on V3 (V4 returns cudaErrorInvalidValue); B=1 policy (V3) is a benchmark-tool decision.

## 10. Tensor-core accumulation error, measured (non-gating)
Owner decision C: the rule and constants stay unchanged (`tests/tolerance.json`, OVF-1, TEST_PLAN wording; V4 stays in
the FP32-accumulation class, u_acc = u32). This section only measures. Program `tests/test_a/v4_acc_error.cu` (`make v4`,
`build/v4_acc_error results/dev/v4/acc_error`, always exits 0, read by no gate); raw data and tables in
`results/dev/v4/acc_error/` (`summary.txt`, `groups.csv`, `rows.csv`, `constructed.csv`, `worst_inputs.txt`).
Method: (a) a device routine issues the V4 in-unit sequence (two chained m16n8k16 on a zero C, same element -> k-slot
mapping as `gemv_v4_kernel.cuh`) on 2^20 random 32-element groups per class and format (in-unit value sets: E2M1, signed
INT4, q - zp), error vs FP64 in units of u32*S_unit; baseline = host emulation of the V3 acc32 dot (4 fmaf chains + pair
sum) on the same inputs. (b) Full rows: the same partials + the late-scale fmaf chain in unit order = V4 at KW = 1, FP32
before the FP16 store; validated bit for bit against the real V4 kernel <B=8, RT=1, WM=1, KW=1> (0 mismatches of
1,507,328 outputs). Fixed seeds in the program header.
Measured mma model (dev probes with 1..31 small terms next to P = 2^10 and 2^14, reproduced by the constructed
cases in the program): products are aligned to the largest magnitude (incl. C) on a grid of ulp32(max)/4 (two bits
below ulp32) and truncated toward zero, the sum is truncated to ulp32.
Loss per small term < ulp/4 = 0.5 u32*|max|, so the rough "32 terms x 1 ulp" worst case cannot occur; the model sup per
unit is 31 x 0.5 + 2 x 1.5 = 18.5 u32*S.
Results (max over formats; r = err/(u32*S_unit); budget term c_blk = 20):
| class (groups) | V4 max r | V4 p99.9 | V4 mean | V4 max / c_blk | V3-FMA max r |
|---|---|---|---|---|---|
| normal | 1.44 | 0.62 | 0.007 | 0.07 | 1.25 |
| heavy tail | 5.08 | 3.00 | 0.45 | 0.25 | 6.17 |
| one big product 2^k (k=0..24) | 8.00 | 4.44 | 0.65 | 0.40 | 6.80 |
| sub-ulp adversary (random) | 15.90 | 13.35 | 3.92 | 0.80 | 7.97 |
| quarter-ulp adversary (model-informed) | 18.10 | 17.02 | 6.09 | 0.91 | 8.06 |
| cancellation pairs | 0.98 | 0.51 | 0.011 | 0.05 | 1.57 |
| big +P/-P cancel + small | 3.34 | 1.77 | 0.20 | 0.17 | 3.77 |
| ties / 0.75-ulp | 3.00 | 3.00 | 0.59 | 0.15 | 3.00 |
| constructed worst unit | 18.44 | - | - | 0.92 | 6.44 |
Rows (N=2048 K=4096 B=8, plus K=128 N=32768 for the cross-unit-cancel adversary): FP32 row error max 16.3 u32*S_row
(one big product per unit) and 15.6 (adversary, K=128) = 0.39 of e_acc; real V4 FP16 output max 0.48 of the full tol.h
bound (V3: 0.48, same rows, dominated by FP16 output rounding); adversarial K=128 rows: V4 0.33 vs V3 0.09; 0 failures.
Conclusion: the tolerance holds with margin on the whole bound (<= 0.48 used), but the margin of the in-unit tensor-core
error to its own budget term c_blk*u32*S is SMALL: 0.91 (random) / 0.92 (constructed) / 0.925 (model sup), vs <= 0.41 for
the V3 FP32 FMA chain. Max ratio > 0.5: the owner should consider a separate, documented tensor-core constant c_tc
(the model needs 18.5, i.e. c_blk = 20 is only just enough; a safety factor, e.g. c_tc = 40, if the undocumented ulp/4
grid is not trusted on other GPUs / drivers), or keep c_blk = 20 with this measurement as its stated justification. Not
isolated: the grid width was probed on SM120 / RTX 5090 only; KW > 1 cross-warp sums (ordinary FP32 adds) not emulated.
