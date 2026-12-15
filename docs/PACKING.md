# PACKING.md -- packed-weight format spec (DRAFT R0, GEMV_API_VERSION 2)

Normative for: B's CPU packer, B's FP32 reference, A's kernels, the golden vectors.
Everything here is decided by A (Planner R0) and must be confirmed with B via the owner (QUESTIONS.md Q3).
Host emulation of the bit math in sec. 3 and 6: `orchestration_a/planner_R0_bitcheck.py` (pure Python, 0 mismatches,
output in `orchestration_a/planner_R0_bitcheck.out`). Device behaviour is NOT yet verified.
Version 2 (V4 integration) only ADDS sec. 3.3 (layout MMA16) and the `W_mma16.u8` golden file (sec. 9); every rule of
version 1 keeps its meaning, and the PLAIN/REPACKED bytes are unchanged.

## 0. Conventions
- All multi-byte values are little-endian. "Word" = uint32 read little-endian from 4 consecutive bytes.
- Nibble 0 of a byte = bits 3:0 (low), nibble 1 = bits 7:4 (high).
- `RNE(t)` = round to nearest, ties to even (Python `round()` on floats; C `nearbyint` in default rounding mode).
- `fp16(t)` = IEEE binary16 with RNE, subnormals kept (Python `struct.pack('<e', t)`).
- Packer inputs are finite float32 weights `Wf[N][K]`, row-major. All packer arithmetic is IEEE
  binary64 (C `double`; never `float` or `long double`), evaluated in exactly the order written; the golden vectors follow
  this literal procedure and are normative. Exact in binary64: `frexp`, `v / X` (power of two, MX), negation. Rounded
  (one binary64 RNE operation each, then any rounding stated in the formula): `hi - lo` (exact only when the binary
  exponents of `hi` and `|lo|` differ by at most 29), `(hi - lo) / 15` (binary64 quotient, then `fp16()`: this double
  rounding is part of the spec), `-lo / sh` and `v / sh` (binary64 quotient, then `RNE`).
- Index names: `n` row (0..N-1), `k` column (0..K-1), `u` unit, `b = k/32` block in row, `g = k/G` group.

## 1. Shape rules
- `K % 128 == 0` and `K >= 128`; `N % 8 == 0`; `B` in {1, 2, 4, 8, 16, 32}.
- No padding anywhere: every array below is dense with exactly the stated row stride.

## 2. Element encodings (normative decode)
| Format | nibble `c` (0..15) decodes to `e(c)` |
|---|---|
| MXFP4 (E2M1) | magnitude table `M = {0, 0.5, 1, 1.5, 2, 3, 4, 6}` for `c & 7`; bit 3 is sign: `e = (c & 8) ? -M[c&7] : M[c&7]`. Code 0x8 is -0.0 (decoder must keep the sign bit; packer never emits it). |
| MXINT4 | two's complement: `e = c < 8 ? c : c - 16`, range [-8, 7] |
| INT4_G32 / INT4_G128 | unsigned: `q = c`, range [0, 15] |

Dequantized weight:
- MXFP4 / MXINT4: `w = S(s) * e(c)`, `S` = E8M0 decode (sec. 5), `s` = the unit's scale byte.
- INT4_*: `w = scale * (q - zp)`, `scale` = FP16 value (converted exactly to float), `zp` = uint8 zero-point.
  The zero-point is an integer in the same units as `q`. Kernels must be correct for any uint8 `zp` (0..255) and any
  finite FP16 `scale`, even though the packer only emits `zp` in [0,15] and `scale > 0`.

## 3. Weight array `W_packed`
`N * (K/32)` units, 16 bytes each, total `N*K/2` bytes. Unit `u = n*(K/32) + b` holds elements
`k = 32*b + i`, `i = 0..31`, of row `n`, at byte offset `16*u`. A unit is 4 words; word `t = i/8` (bytes `16u+4t .. 16u+4t+3`)
holds elements `i = 8t .. 8t+7`. Write `m = i % 8` for the element's position inside its word. The two layouts differ
only in where element `m` sits inside the word. (This unit structure is that of PLAIN and REPACKED; MMA16, sec. 3.3, uses
the same `N*K/2` bytes in a different order.)

### 3.1 PLAIN (V0/V1)
Element `i` = nibble `i%2` of byte `i/2` of the unit. Equivalently element `m` of word `t` is at word bits `4m+3 .. 4m`:
`word = sum_m c[8t+m] << (4m)`.

### 3.2 REPACKED (V2/V3)
Each word is the `pack_word` of its 8 nibbles (PROMPT_A sec. 4, checked correct):
```c
uint32_t pack_word(const uint8_t e[8]) {      // e[m] = nibble code of element 8t+m
    uint32_t w = 0;
    for (int j = 0; j < 4; ++j) {
        w |= (uint32_t)e[2*j]     << (4*j);         // pair j, low 16-bit lane  = even element
        w |= (uint32_t)e[2*j + 1] << (16 + 4*j);    // pair j, high 16-bit lane = odd element
    }
    return w;
}
```
Element `m` (pair `j = m/2`, lane `l = m%2`) is at word bits `16l+4j+3 .. 16l+4j`, i.e. byte `2l + j/2`, nibble `j%2`:

| byte of word | nibble 0 (low) | nibble 1 (high) |
|---|---|---|
| 0 | m=0 | m=2 |
| 1 | m=4 | m=6 |
| 2 | m=1 | m=3 |
| 3 | m=5 | m=7 |

Pair `j` of word `t` multiplies the activation pair `x[32b+8t+2j]`, `x[32b+8t+2j+1]` (adjacent halves = one `half2`).
Repacking is a fixed nibble permutation inside each word; it is identical for all four formats and does not touch
scales or zeros. **Worked example**: codes `m=0..7` = 0,1,...,7 -> PLAIN word `0x76543210` (bytes `10 32 54 76`),
REPACKED word `0x75316420` (bytes `20 64 31 75`).

### 3.3 MMA16 (V4, `Layout::MMA16 = 2`; added in GEMV_API_VERSION 2)
Weight layout of the V4 tensor-core entries (`gemv_<fmt>_v4_mma`): the A-operand fragment order of
`mma.sync.m16n8k16.row.col` for 16-row tiles. Normative source: `docs/V4_NOTES.md` sec. 2 (copied here).
- Codes `c(n,k)` and their decoding are exactly sec. 2; `scales` and `zeros` are unchanged (sec. 4). Only `W_packed` changes.
- Shape requirement: `N % 8 == 0` and `K % 64 == 0` (the API's `K % 128 == 0` implies the latter). Size `N*K/2` bytes, no padding.
- Row tile `T` = rows `16T .. 16T+15`, tile base byte offset `T*8*K` (`8*K` = 16 rows x `K/2` bytes). Chunk `c` = columns
  `k` in `[64c, 64c+64)` (two 32-element units `u = 2c, 2c+1`). Lane `l` in 0..31, `g = l/4`, `t = l%4`.
- **Full tile** (`16T+16 <= N`): 16 bytes per (c, l) at byte offset `T*8*K + (32c + l)*16`, holding 4 words `j = 0..3`
  (word `j` at `+4j`). For word `j`: unit `u = 2c + j/2`, `s = j%2`, `k = 32u + 8t + 4s`, `r0 = 16T + g`, `r1 = r0 + 8`,
  and `word = pack_word(e)` (sec. 3.2) with
  `e = {c(r0,k), c(r0,k+1), c(r1,k), c(r1,k+1), c(r0,k+2), c(r0,k+3), c(r1,k+2), c(r1,k+3)}`.
  Pair `J` of the word (`e[2J], e[2J+1]`) is mma A-fragment register `J`. The in-unit k permutation (mma k `2t+i` ->
  `8t+4s+i`, `2t+8+i` -> `8t+4s+2+i`) is the same for A and B, so each lane's x fragment for a whole unit is one
  16-byte load `x[b][32u+8t .. 32u+8t+7]`.
- **Half tile** (only when `N % 16 == 8`; it is then the last tile, rows `16T .. 16T+7`): 8 bytes per (c, l) at byte offset
  `T*8*K + (32c + l)*8`; word `h = 0..1` (at `+4h`) is the REPACKED word (sec. 3.2) of row `16T + g`, elements
  `k = 32(2c+h) + 8t .. 32(2c+h) + 8t + 7` (`pack_word` of these 8 consecutive codes).
- Every `(n, k)` appears in exactly one nibble (MMA16 is a permutation of the PLAIN nibbles); MMA16 is NOT byte-compatible
  with REPACKED (a V4 entry fed REPACKED or PLAIN bytes gives wrong `y`, `tests/test_a/test_layout.cu` L1c).
- **Packer contract (PLAIN -> MMA16):** input `N*K/2` PLAIN bytes. Invalid input (`N % 8 != 0`, `K % 64 != 0`, or input
  size `!= N*K/2`) returns an EMPTY result; the packer writes nothing (no partial output, no out-of-bounds access).
  Implementations: A's reference `tests/test_a/common/v4_repack.h` (`repack_mma16`), B's `mxb::repack_mma16`
  (`src/pack/pack.{h,cpp}`), the golden generator `tests/golden/gen_golden.py` (`pack_mma16`); all three are checked byte
  for byte (`test_layout` L0m, B's `run_tests`), and `check_golden.py` decodes `W_mma16.u8` back to codes independently.

## 4. Scales and zeros
| Format | `scales` dtype, shape | index for element (n,k) | `zeros` |
|---|---|---|---|
| MXFP4 | uint8 E8M0, `[N][K/32]` | `n*(K/32) + k/32` | must be `nullptr` |
| MXINT4 | uint8 E8M0, `[N][K/32]` | `n*(K/32) + k/32` | must be `nullptr` |
| INT4_G32 | FP16, `[N][K/32]` | `n*(K/32) + k/32` | uint8 `[N][K/32]`, same index |
| INT4_G128 | FP16, `[N][K/128]` | `n*(K/128) + k/128` | uint8 `[N][K/128]`, same index |

For INT4_G128 one group spans 4 consecutive units of a row (`b = 4g .. 4g+3`); every unit still carries its own
32 elements, and the kernel finds the group as `g = b/4`. Groups never cross rows (K % 128 == 0).
Sizes (bytes): W `N*K/2`; E8M0 scales `N*K/32`; FP16 g32 scales `N*K/16`, zeros `N*K/32`; FP16 g128 scales `N*K/64`,
zeros `N*K/128`. Example 4096x4096: W 8,388,608; E8M0 524,288; g128 scales 262,144 + zeros 131,072.

## 5. E8M0 policy (decided)
Decode (OCP MX v1.0 semantics): `s` in 1..254 -> `2^(s-127)`; `s = 0x00` -> `2^-127` (FP32 subnormal, bits `0x00400000`);
`s = 0xFF` -> NaN.
- **Packer** emits only 1..254 (sec. 6.1 clamps). 0x00 and 0xFF appear only in decoder test vectors.
- **Kernels** must implement the exact decode above, including both edge values: the scale is applied in FP32 (V0/V1: per element; V2 and later: once per 32-element unit after the in-unit dot product),
  where every E8M0 value (2^-127 .. 2^127) is representable, so exactness costs one or two selects. Consequences: a row containing a 0xFF scale outputs NaN (tested); a 0x00 scale needs FP32
  denormals preserved, so kernels are compiled without `--use_fast_math` / `-ftz=true` (record flags).
  `__uint_as_float(s << 23)` alone is wrong for both edges (gives 0 and +inf).
- Why not leave 0x00/0xFF undefined: +inf from the naive shift gives inf or NaN depending on the block dot's sign and
  zero-ness, i.e. non-deterministic-looking output; a fixed NaN is testable and costs almost nothing after late scaling.
  The FP16 path can never apply E8M0 in FP16 (FP16 range is 2^-24..65504), which is a second reason scale is late and FP32.
- **Overflow** (informative): when `S*e` or a scaled partial exceeds the FP32 range (e.g. `s = 0xFE` with `|e| >= 2`), `y` is
  +-inf or NaN depending on where the kernel scales (per element: mixed signs give inf - inf = NaN). Both conform; the
  expected value per kernel class is pinned in `tests/d2_expect.json` (TEST_PLAN D2).

## 6. Quantization (normative for the packer; byte-exact against the golden vectors)
Kernels depend only on sec. 2-5. Sec. 6 fixes what B's packer must produce so it can be checked byte for byte.

### 6.1 MX shared scale (MXFP4 and MXINT4 use the same rule)
For each unit (32 consecutive `Wf` of a row): `amax = max |v|`.
- If `amax == 0`: `s = 127`, all codes 0.
- Else `E = floor(log2(amax))` computed exactly (`frexp(amax) = (f, ex)`, `0.5 <= f < 1`, `E = ex - 1`),
  `se = E - 2` (2 = emax of E2M1; for MXINT4 see 6.3), `se = clamp(se, -126, 127)`, `s = se + 127`, `X = 2^se`.
- `amax / X` lies in [4, 8) unless the low clamp fired (then elements may underflow to 0; this only happens for
  `amax < 2^-124` and is accepted).

### 6.2 MXFP4 elements (OCP rule)
`t = v / X` (exact). `a = |t|`; if `a >= 6`: magnitude code 7 (saturate). Else pick the magnitude in `M` nearest to `a`;
on an exact tie choose the code with even LSB (ties: 0.25->0, 0.75->1.0, 1.25->1.0, 1.75->2, 2.5->2, 3.5->4, 5->4).
Code = magnitude code `| 8` if `t < 0` and the magnitude code is nonzero; a value that rounds to zero is always code 0
(no -0 emitted).

### 6.3 MXINT4 elements (research variant, defined here)
Definition: OCP MXINT8's rule transposed to 4 bits. MXINT8 uses `w = 2^E * q/64` with `E = floor(log2 amax)`;
MXINT4 uses `w = 2^E * q/4 = 2^(E-2) * q`, i.e. the same `X` as MXFP4 (6.1). Using one scale rule for both MX formats
isolates the element grid (uniform int vs E2M1) as the only difference.
- `q = RNE(v / X)`, then clip to [-8, 7]. Since `|v/X| < 8`: values in [7.5, 8) clip to 7 (positive clipping error
  up to 1 X); values in (-8, -7.5] round to -8, which is a legal, used code (asymmetric range, no special case).
- Stored nibble = `q & 0xF` (two's complement). The packer does NOT pre-apply any XOR.
- Offset-binary equivalence (kernel side, informative): `c ^ 8 == q + 8` for every q in [-8,7], so XOR of the packed
  word with `0x88888888` turns every nibble into unsigned `q+8`, and MXINT4 decodes exactly like INT4 with `zp = 8`.
  This holds in both layouts because it acts on every nibble independently.
- Alternative considered and rejected: symmetric [-7,7] with `X = 2^ceil(log2(amax/7))` (no clipping, never uses -8,
  coarser grid, and a different scale rule from MXFP4).

### 6.4 INT4 group-wise (asymmetric min/max, G = 32 or 128)
For each group (G consecutive `Wf` of a row): `lo = min(0, min v)`, `hi = max(0, max v)` (zero is always representable).
- If `hi == lo` (all-zero group): `scale = fp16(1.0)`, `zp = 0`, all `q = 0`.
- Else `sh = fp16((hi - lo) / 15)` (binary64 subtraction and division, then `fp16()`;
  sec. 0); if `sh == 0` use the smallest FP16 subnormal `2^-24`; if `sh` is inf the packer
  fails (out of contract). `zp = clamp(RNE(-lo / sh), 0, 15)`; `q = clamp(RNE(v / sh) + zp, 0, 15)`.
  The divisions use the FP16-rounded `sh` (as a float64), not the unrounded value.
- `scales[...] = sh` (FP16 bits), `zeros[...] = zp` (uint8).

### 6.5 Worked example (one unit, values chosen to hit ties)
`v[0..3] = 5.0, -1.25, 0.3, -7.6`, rest 0. `amax = 7.6`, `E = 2`, `se = 0`, `s = 0x7F`, `X = 1`.
MXFP4 codes: 5.0 -> tie 4|6 -> 4 = `0x6`; -1.25 -> tie 1|1.5 -> 1.0 = `0xA`; 0.3 -> 0.5 = `0x1`; -7.6 -> sat 6 = `0xF`.
MXINT4 codes: 5 -> `0x5`; -1.25 -> -1 = `0xF`; 0.3 -> 0 = `0x0`; -7.6 -> -8 = `0x8`.

## 7. Activations and output
- `x`: FP16 `[B][K]`, element `(b,k)` at `x[b*K + k]`. `y`: FP16 `[B][N]`, `(b,n)` at `y[b*N + n]`; fully overwritten.
- Math: `y[b][n] = sum_k w(n,k) * x[b][k]`, output rounded to FP16 (RNE). Reference `y_ref` (golden files and A's
  host reference) = the exactly rounded FP64 value of that sum (each product is exact in FP64; sum with `math.fsum`).
- The sign of a zero output and the NaN payload are unspecified: `y` comparisons treat +0
  and -0 as equal and any NaN as equal (owner default Q8). Decoder tests (D1) keep the sign of -0 exact.

## 8. Alignment and argument checks
- `W_packed`, `scales`, `zeros`, `x`, `y`: base address 16-byte aligned (cudaMalloc gives 256). Units are then 16-byte
  aligned because the unit size is 16 bytes. Row strides of scale/zero arrays (`K/32` or `K/128` elements) are NOT
  promised to be 16-byte multiples; kernels must not assume vector-loadable scale rows.
- Violations (alignment, K/N/B rules, `zeros` null/non-null mismatch, `fmt` not matching the kernel) return
  `cudaErrorInvalidValue` from the host wrapper without launching.

## 9. Golden vectors (shipped in `tests/golden/`)
Generator `tests/golden/gen_golden.py` (Python 3 stdlib only; numpy is not installed on the host), fixed seeds,
own PRNG (splitmix64, documented in the file) so it does not depend on Python's `random` internals.
Per case `<case>/manifest.json` + raw little-endian binaries:
`Wf.f32 [N][K]` (packer input), `W_plain.u8`, `W_repacked.u8`, `W_mma16.u8` (version 2; every case with `N % 8 == 0` and
`K % 64 == 0`, i.e. all 20 cases), `scales.u8|scales.f16`, `zeros.u8` (INT4 only),
`Wdec.f64 [N][K]` (decoded weights), `x.f16 [B][K]`, `y_ref.f64 [B][N]`; manifest lists format, N, K, B, seed,
sha256 of every file, and `packer_contract: true|false` (false = decoder-only case, e.g. E8M0 0x00/0xFF, zp > 15).
Checks: B's packer on `Wf.f32` must reproduce `W_plain`, `scales`, `zeros` byte for byte (cases with
`packer_contract: true`); `tests/golden/check_golden.py` re-decodes from bytes using only this document's tables and
must match `Wdec` and `y_ref` bit for bit, and `repack(W_plain) == W_repacked`; version 2: decode(`W_mma16`) == decode(`W_plain`)
(every (n, k) exactly once), and `repack_mma16(W_plain) == W_mma16` for A's and B's packers.

R1 clarifications (no semantic change): sec. 0, 5, 6.4, 7.
R3: V2 kernels read `W_repacked` (sec. 3.2); scale late per 32-element unit for all V2 formats incl. INT4_G128 (sec. 5 already allows it).
R4: V3 reads `W_repacked`; no semantic change.
GEMV_API_VERSION 2 (V4 integration): sec. 3.3 MMA16 added; V4 reads `W_mma16` (golden file); no change to sec. 0-9 for
PLAIN/REPACKED.
