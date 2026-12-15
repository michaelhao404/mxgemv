# V4 tensor-core numerics: spec vs. measurement (working notes, NON-GATING)

Question: the V4 in-unit error budget (c_blk = 20 u32*S per 32-element unit = 2 chained `mma.sync.m16n8k16.f32.f16.f16.f32`
on a zero C) rests on the model inferred in V4_NOTES sec. 10 / `tests/test_a/v4_mma_semantics.cu` ("products aligned to
the largest magnitude on a grid ulp32(max)/4, truncated toward zero, sum truncated to ulp32", sup 18.5). Is it specified,
is it right, is it portable? Labels: [doc] = NVIDIA documentation, [paper] = published reverse engineering,
[ours] = measured here (RTX 5090, sm_120, driver API 13030, CUDA 13.2 runtime 13020, 2026-11-30).

## 1. What is documented [doc]
PTX ISA 9.5, sec. 9.7.16.5.14 (`mma`), "Precision and rounding", .f16 operations
(https://docs.nvidia.com/cuda/parallel-thread-execution/index.html):
"Element-wise multiplication of matrix A and B is performed with at least single precision. When .ctype or .dtype is
.f32, accumulation of the intermediate values is performed with at least single precision. [...] The accumulation order,
rounding and handling of subnormal inputs are unspecified." (Same wording for wmma.mma 9.7.16.4.5 and wgmma 9.7.17.5.2.)
Nothing else: no guard-bit count, no block size, no rounding mode. Note "at least single precision" is not an error
bound: truncating the aligned terms is already looser than an FP32 RN sum. => NO part of our model can be cited as spec.
The only quantitative accumulation statement in the PTX doc is for wgmma e4m3/e5m2 -> f32 ("higher than half precision
but lower than single precision").

## 2. What is published [paper]
- Khattak & Mikaitis, "Accurate Models of NVIDIA Tensor Cores", arXiv 2512.07004 (v4), https://arxiv.org/abs/2512.07004 .
  Tested V100, A2, A30, A40, A100, H100, H200, L40S, RTX 1000 Ada, RTX PRO 6000 Blackwell (cc 12.0, GB202, the 5090 die),
  B200 (cc 10.0). Table 3, fp16/bf16 in, fp32 out: H100/H200/B200/RTX PRO: product alignment (2,25) [2 integer bits,
  25 fractional = n_eab = 2 extra alignment bits], N_FMA = 16, final "Trunc"; L40S / RTX 1000 Ada / A100 / A2 / A30:
  (2,24), N_FMA = 8; V100: (2,23), N_FMA = 4. "the products are added in denormalised form" (significand of a*b in [1,4)
  with exponent e_a + e_b), out-of-range aligned bits truncated; c is one of the addends (p_1+...+p_N + c, one
  normalisation). Sec. 4.1.8: RTX PRO 6000 "tensor core numerical features are identical to those of the B200"
  (fp16 path via HMMA.16816, Table 4). Subnormal-range detail: alignment exponent floor -133 when c = 0.
- Xie et al., "MMA-Sim: Bit-Accurate Reference Model of Tensor Cores and Matrix Cores", arXiv 2511.10909,
  https://arxiv.org/abs/2511.10909 . Bit-accurate (verified) models of 8 NVIDIA archs incl. "RTX Blackwell" (tested on
  RTX PRO 6000 Blackwell, not on a 5090). HMMA.16816.F32: Hopper / Blackwell / RTX Blackwell = one FDA over K = 16 with
  F = 25 fractional bits; Ampere / Ada = CoFDA (two chained FDA of 8, F = 24). FDA: e_max = max(e_c, e_k), e_k = e_a + e_b
  (product not normalised), shift, "shifted-out bits are truncated (effectively rounded to zero)", exact sum, normalise,
  RZ at the 23rd fractional bit for f32 output.
- Valpey, Li, Pai, Gopalakrishnan, "An SMT Formalization of Mixed-Precision Matrix Multiplication", arXiv 2502.15999,
  https://arxiv.org/abs/2502.15999 : Volta/Turing (4+1 terms, 0 extra bits, 3 carry bits), Ampere (8+1 terms, 1 kept
  shifted bit); "truncation" = shifted-out bits dropped in sign-magnitude, which differs from RZ of the exact sum only in
  effective subtraction (example 2 - 2^-40 -> 2).
- Fasi, Higham, Mikaitis, Pranesh, "Numerical behavior of NVIDIA tensor cores", PeerJ CS 7:e330 (2021),
  https://peerj.com/articles/cs-330 (V100/T4/A100: products exact, alignment to the largest exponent, truncation, A100
  block of 8 with extra bits; site returns 403 to the fetcher, content via the two papers above).
- Li et al., "FTTN: Feature-Targeted Testing for Numerical Properties of NVIDIA & AMD Matrix Accelerators", CCGrid 2024,
  arXiv 2403.00232, https://arxiv.org/abs/2403.00232 (H100: >= 2 extra alignment bits; superseded by Khattak-Mikaitis
  "exactly n_eab = 2").
No paper measured a GeForce RTX 5090 or a 5070 Ti; the RTX PRO 6000 Blackwell is the same GB202 die as the 5090.

## 3. Our measurement [ours]: `tests/test_a/v4_tc_spec.cu`, output `results/dev/v4/spec/`
Build: `nvcc $(cat results/env/raw/compile_flags.txt) -Isrc tests/test_a/v4_tc_spec.cu -o build/v4_tc_spec -lpthread`;
run: `CUDA_VISIBLE_DEVICES=0 build/v4_tc_spec results/dev/v4/spec 262144 4194304 512 40000` (64 s). SASS: HMMA.16816.F32. Files: tc_spec.txt (report), model_sweep.csv (mismatches per
model x set), mismatch_examples.txt (examples for the best model; empty = none), run_log.txt.
Same `v4::mma16816` wrapper as the kernel (included from src/gemv_v4_kernel.cuh, nothing in src/ changed).
- Sweep of 288 bit-exact software models (F = 22..27 fractional bits; product exponent label denorm (e_a+e_b) vs norm;
  aligned-term truncation rz (sign-magnitude) vs floor (two's complement); 16 / 8 / 4 products per fused step; C in the
  same alignment vs added afterwards; final RZ vs RNE) against single-mma GPU results, 7 test sets (random, wide exponent,
  near-grid adversary, C-dominant, carry, cancellation, mixed-sign grid) x 262,144: exactly ONE model has 0 mismatches:
  **F = 25, ref = denorm (e_a+e_b), trunc = rz, blk = 16, C aligned with the products, final RZ** (= MMA-Sim FDA(F=25)
  = Khattak-Mikaitis (2,25), N_FMA = 16). Every one-feature neighbour fails on 10-50 % of tests (`tc_spec.txt` sec. 1,
  `model_sweep.csv`). Confirmation on 7 x 4,194,304 fresh tests: 0 mismatches.
- Directed probes (sec. "Directed probes" in `tc_spec.txt`), all matched by the model:
  (a) grouping: 8 x 0.75*2^-15 in k = 0..7 then 1024 at k = 8 -> 1024 (one fused K = 16 step; a 2 x 8 split would
      give 1024 + 2^-13); a 4-split discriminator also -> 1024. => k = 16 in ONE fused sum.
  (b) C = 1024 with 8 products of 0.75*2^-15 -> 1024: C sets e_max and the products are truncated against it (a separate
      C add would give 1024 + 2^-13). => C is in the same alignment.
  (c) 1024 + 4 x 2^-15 -> 1024 + 2^-13 (2^-15 kept), 1024 + 8 x 2^-16 -> 1024 (2^-16 dropped) => exactly 2 bits below
      ulp32(2^e_max), i.e. 25 fractional bits relative to the e_a + e_b label. 48*48 (= 2.25*2^10, label 10) + 4 x 2^-15
      -> 2304 + 2^-13: the grid follows the unnormalised label, so for a max product with significand >= 2 the grid is
      ulp32(max)/8, not /4.
  sign: 1024 - 1.5*2^-15 + 5*2^-15 -> 1024 + 2^-13: negative terms truncate toward zero (sign-magnitude), not floor.
  final: 1024 + 3*2^-15 -> 1024, 1024 - 2^-15 -> 0x447fffff: final normalisation is RZ.
  (d) V4 unit sequence (k_unit = kernel mapping, GPU values after mma 0 and after mma 1), 4 classes x 4,194,304 groups
      (E2M1 / int4 / q-zp weights x FP16 x): 0 mismatches for both mma separately (mma 1 with C = D of mma 0). The two
      chained mma are the same instruction; the only difference (C = 0 vs C != 0) is covered by the C-in-alignment rule.

## 4. Comparison with our earlier model (v4_mma_semantics.cu / V4_NOTES sec. 10)
Agrees: 2 extra bits, truncation toward zero of aligned terms, C aligned with the products, final truncation to FP32,
one fused step per mma. Differs: the alignment reference is the max of the unnormalised labels e_a + e_b (and e_c), not the
largest normalised magnitude. Since label(p) <= floor(log2|p|) for normal inputs, e_max(true) <= e_max(earlier), so the
true grid is never coarser than the earlier one (finer by 2x when the dominant product has significand in [2,4)).
Consequence: the earlier model is not bit-exact (3.0M of 29.4M single-mma tests and up to ~7 % of adversarial V4 units
differ) but it is CONSERVATIVE: every truncation loss it assumes is >= the true one. Its sup is still the right sup.

## 5. Sup per unit under the confirmed model (V4: FDA0 = 16 products, C = 0; FDA1 = C = D0 plus 16 products)
Per FDA with e_max = E, M = 2^E, q = 2^(E-25) = 0.5 u32 M: the term carrying the label E has |term| >= M (normal inputs)
and loses nothing (fp16 x fp16 has 20 fraction bits, C has 23, both <= 25); each other term loses < q; the kept sum r' is on
the q grid. Final RZ: |r'| in [M, 2M): loss <= ulp - q = 3q; |r'| >= 2^j M (j >= 1): loss < 2^(j+2) q with S >= 2^j M,
which is never worse; |r'| < M: loss <= q. Hence err(FDA) <= (n + 3) q = (n + 3)/2 u32 M with n truncated terms.
FDA0: n <= 15 -> < 9 u32 M0; FDA1: n <= 16 (C or one product holds E) -> < 9.5 u32 M1. M0 <= max|p| <= S, M1 <= max(|C|,
max|p|) <= S (|C| <= S since all truncations are toward zero). **sup = 9 + 9.5 = 18.5 u32*S_unit (strict) = 0.925 c_blk.**
Attained in the limit by: one product P = 2^14 (significand exactly 1) in mma 0, 15 small terms each just under a
multiple of q in mma 0 (each loses ~q, kept sum = 3q mod 4q), C = D0 dominating mma 1, 16 small terms likewise. Measured: local search on the
confirmed model (512 restarts x 40k steps) reaches **18.494**, re-run on the GPU: 18.494 (bit-identical to the model);
the earlier constructed case gave 18.44. Subnormal x: in V4 value sets a block whose e_max comes from a subnormal-x product
has e_max <= -12, q <= 2^-37, while every product is a multiple of 2^-25 -> no alignment loss; bound unaffected.
Scale is applied after the partial (late scale), so S_unit excludes it. => c_blk = 20 covers the true sup with ratio
0.925; no correction of the number is needed. The margin is what the measurements already said: small (7.5 %), and
it rests on [paper]+[ours], not on [doc].

Hypothetical (host model only, `tc_spec.txt` sec. 4): under the published Ampere / Ada model (F = 24, two chained 8-term
steps per m16n8k16) the same V4 unit has sup (7+1) + 3*(8+1) = 35 u32*S (search: 34.99) = 1.75 c_blk; c_blk = 20 would
NOT cover a port of V4 to sm_80 / sm_86 / sm_89. V4 is built for sm_120 only, so this is a portability warning only.

## 6. Claims, by strength
- Spec [doc]: only "multiplication and f32 accumulation with at least single precision; accumulation order, rounding,
  subnormal handling unspecified". Our budget cannot be derived from the spec; NVIDIA may change it in any architecture.
- Paper-measured [paper]: FDA, F = 25 (2 extra alignment bits), N_FMA = 16, truncation, C in the fused sum, final RZ for
  fp16 -> fp32 HMMA.16816 on H100/H200/B200/RTX PRO 6000 Blackwell (GB202, cc 12.0); two independent groups agree.
- Our measurement [ours]: the same model bit-exactly on RTX 5090 (GB202, sm_120): 29.4M + 1.8M single-mma tests and
  16.8M V4 units, 0 mismatches; sup 18.5 u32*S per V4 unit proven under the model, 18.494 reached on the GPU.
- RTX 5070 Ti (GB203, cc 12.0) [reasoning, not measured]: same architecture / compute capability, same sm_120 SASS
  (HMMA.16816.F32) runs unchanged, and both papers found the fp16 tensor-core numerics identical across all tested
  dies of an architecture generation and even across Hopper, B200 (cc 10.0) and GB202 (cc 12.0). GB203 is expected to
  behave identically, but no published test covers it and NVIDIA does not guarantee it. Cheap check when the 5070 Ti is
  available: run `build/v4_tc_spec` there (0 mismatches for the best model in sec. 1/2 = confirmed).
- Unknown / not covered: driver or microcode changes (the result is a property of the SASS instruction, not of the
  driver, but nothing documents that); subnormal-range alignment floor (-133) not tested (irrelevant for V4 value
  ranges); FP16-output mma (not used); KW > 1 cross-warp sums (ordinary FP32 adds, outside this question).

## 7. Suggested wording for the tolerance justification (owner decides; tests/tolerance.json untouched)
"c_blk = 20 covers the in-unit tensor-core error of V4: on sm_120 the m16n8k16 f16->f32 mma is a single fused 16-term
dot-add with 2 extra alignment bits, truncation, C in the alignment and RZ normalisation (Khattak-Mikaitis 2025, MMA-Sim
2025, confirmed bit-exactly on RTX 5090 by tests/test_a/v4_tc_spec.cu); the sup for two chained mma is 18.5 u32*S. Not
guaranteed by the PTX ISA; re-validate on any other GPU (run v4_tc_spec)."
