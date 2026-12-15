#!/usr/bin/env python3
"""Golden test-vector generator (R0). Python 3 stdlib only (numpy is not installed on the host).

Implements docs/PACKING.md sec. 2-7 (decode, layouts, scales/zeros, quantizers) and writes the sec. 9 file set:
    tests/golden/<case>/manifest.json + raw little-endian binaries.

Usage:  python3 -I tests/golden/gen_golden.py [OUT_DIR]      (default OUT_DIR = directory of this file)

PRNG: splitmix64 (Steele, Lea, Flood 2014), 64-bit state, constants
    state += 0x9E3779B97F4A7C15
    z = state; z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9; z = (z ^ (z >> 27)) * 0x94D049BB133111EB; z ^= z >> 31
all mod 2^64. uniform() = (z >> 11) * 2^-53. normal() = Box-Muller (uses math.log/cos/sqrt; results are rounded to
float32/FP16 before use, and the rounded values are what is shipped, so consumers read the files, not the PRNG).
Base seed 20261127; case i uses seed 20261127 * 1000 + i (recorded in each manifest).

Cases (for fmt in mxfp4, mxint4, int4g32, int4g128):
  dec_exh_<fmt>   N=8,  K=128, B=4  decoder-only (packer_contract false); every code at every (word t, position m)
  quant_<fmt>     N=8,  K=256, B=1  packer contract: ties, saturation, zero unit, tiny amax, all-positive, constant
  gemv_<fmt>_b1   N=16, K=512, B=1  random weights through the packer, random FP16 x
  gemv_<fmt>_b8   N=16, K=512, B=8  same, x rows 6 = large (sigma 1e3), 7 = tiny (sigma 1e-6, FP16 subnormal range)
  exact_<fmt>     N=8,  K=256, B=2  small-integer x in [-2,2]; every partial sum (any order) exact in FP16
Extra file beyond PACKING.md sec. 9 (informative): y_ref.f16 = fp16(y_ref) bits, uint16 [B][N].
GEMV_API_VERSION 2 (V4 integration): W_mma16.u8 = the same codes in the MMA16 layout (PACKING.md sec. 3.3), written for every
case with N % 8 == 0 and K % 64 == 0 (all 20 cases); all other files and their bytes are unchanged from version 1.
"""
import hashlib, json, math, os, struct, sys

BASE_SEED = 20261127
MASK64 = (1 << 64) - 1
E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
FMTS = ["mxfp4", "mxint4", "int4g32", "int4g128"]


class SplitMix64:
    def __init__(self, seed):
        self.s = seed & MASK64

    def next(self):
        self.s = (self.s + 0x9E3779B97F4A7C15) & MASK64
        z = self.s
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
        return z ^ (z >> 31)

    def uniform(self):
        return (self.next() >> 11) * (2.0 ** -53)

    def randint(self, n):  # 0..n-1 (n small; modulo bias irrelevant for test data)
        return self.next() % n

    def normal(self):
        u1 = ((self.next() >> 11) + 1) * (2.0 ** -53)
        u2 = self.uniform()
        return math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)


# ---------- number formats ----------
def f32(v):
    return struct.unpack('<f', struct.pack('<f', v))[0]


def fp16_bits(v):
    """IEEE binary16 RNE with subnormals; overflow -> inf (struct raises OverflowError past 65520)."""
    try:
        return struct.unpack('<H', struct.pack('<e', v))[0]
    except OverflowError:
        return 0xFC00 if v < 0 else 0x7C00


def h2f(bits):
    return struct.unpack('<e', struct.pack('<H', bits))[0]


def fp16(v):
    return h2f(fp16_bits(v))


def e8m0(s):
    if s == 0xFF:
        return float('nan')
    if s == 0x00:
        return 2.0 ** -127
    return 2.0 ** (s - 127)


def elem(fmt, c):
    if fmt == "mxfp4":
        m = E2M1[c & 7]
        return -m if c & 8 else m
    if fmt == "mxint4":
        return float(c if c < 8 else c - 16)
    return float(c)


def group_size(fmt):
    return {"mxfp4": 32, "mxint4": 32, "int4g32": 32, "int4g128": 128}[fmt]


# ---------- layouts ----------
def pack_word(e):
    w = 0
    for j in range(4):
        w |= e[2 * j] << (4 * j)
        w |= e[2 * j + 1] << (16 + 4 * j)
    return w


def pack_units(codes, N, K, repacked):
    out = bytearray()
    for n in range(N):
        for b in range(K // 32):
            for t in range(4):
                e = codes[n][32 * b + 8 * t: 32 * b + 8 * t + 8]
                w = pack_word(e) if repacked else sum(e[m] << (4 * m) for m in range(8))
                out += struct.pack('<I', w)
    return bytes(out)


def pack_mma16(codes, N, K):
    """PACKING.md sec. 3.3 (MMA16). Returns None outside the contract (N % 8 != 0 or K % 64 != 0)."""
    if N % 8 != 0 or K % 64 != 0:
        return None
    out = bytearray(N * K // 2)
    for T in range((N + 15) // 16):
        tb = T * 8 * K
        full = 16 * T + 16 <= N
        for c in range(K // 64):
            for l in range(32):
                g, t = l // 4, l % 4
                if full:
                    r0, r1 = 16 * T + g, 16 * T + g + 8
                    for j in range(4):
                        u, sj = 2 * c + j // 2, j % 2
                        k = 32 * u + 8 * t + 4 * sj
                        e = [codes[r0][k], codes[r0][k + 1], codes[r1][k], codes[r1][k + 1],
                             codes[r0][k + 2], codes[r0][k + 3], codes[r1][k + 2], codes[r1][k + 3]]
                        struct.pack_into('<I', out, tb + (32 * c + l) * 16 + 4 * j, pack_word(e))
                else:
                    n = 16 * T + g
                    for h in range(2):
                        k0 = 32 * (2 * c + h) + 8 * t
                        struct.pack_into('<I', out, tb + (32 * c + l) * 8 + 4 * h, pack_word(codes[n][k0:k0 + 8]))
    return bytes(out)


# ---------- quantizers (PACKING.md sec. 6) ----------
def mx_scale(vals):
    amax = max(abs(v) for v in vals)
    if amax == 0.0:
        return 127
    f, ex = math.frexp(amax)
    se = max(-126, min(127, (ex - 1) - 2))
    return se + 127


def q_mxfp4(t):
    a = abs(t)
    if a >= 6.0:
        mc = 7
    else:
        best = None
        for c, m in enumerate(E2M1):
            d = abs(a - m)
            if best is None or d < best[0] or (d == best[0] and c % 2 == 0):
                best = (d, c)
        mc = best[1]
    return (mc | 8) if (t < 0 and mc != 0) else mc


def q_mxint4(t):
    q = max(-8, min(7, int(round(t))))
    return q & 0xF


def quant_mx(fmt, Wf, N, K):
    codes = [[0] * K for _ in range(N)]
    scales = []
    for n in range(N):
        for b in range(K // 32):
            vals = Wf[n][32 * b: 32 * b + 32]
            s = mx_scale(vals)
            X = 2.0 ** (s - 127)
            scales.append(s)
            for i, v in enumerate(vals):
                t = v / X
                codes[n][32 * b + i] = q_mxfp4(t) if fmt == "mxfp4" else q_mxint4(t)
    return codes, scales, None


def quant_int4(G, Wf, N, K):
    codes = [[0] * K for _ in range(N)]
    scales, zeros = [], []
    for n in range(N):
        for g in range(K // G):
            vals = Wf[n][G * g: G * g + G]
            lo, hi = min(0.0, min(vals)), max(0.0, max(vals))
            if hi == lo:
                sbits, zp = fp16_bits(1.0), 0
                qs = [0] * G
            else:
                sbits = fp16_bits((hi - lo) / 15.0)
                sh = h2f(sbits)
                if sh == 0.0:
                    sbits = 0x0001
                    sh = 2.0 ** -24
                if math.isinf(sh):
                    raise ValueError("scale overflow: out of packer contract")
                zp = max(0, min(15, int(round(-lo / sh))))
                qs = [max(0, min(15, int(round(v / sh)) + zp)) for v in vals]
            scales.append(sbits)
            zeros.append(zp)
            codes[n][G * g: G * g + G] = qs
    return codes, scales, zeros


def quantize(fmt, Wf, N, K):
    if fmt in ("mxfp4", "mxint4"):
        return quant_mx(fmt, Wf, N, K)
    return quant_int4(group_size(fmt), Wf, N, K)


# ---------- decode + reference ----------
def decode(fmt, codes, scales, zeros, N, K):
    G = group_size(fmt)
    W = [[0.0] * K for _ in range(N)]
    for n in range(N):
        for k in range(K):
            gi = n * (K // G) + k // G
            c = codes[n][k]
            if fmt in ("mxfp4", "mxint4"):
                W[n][k] = e8m0(scales[gi]) * elem(fmt, c)
            else:
                W[n][k] = h2f(scales[gi]) * float(c - zeros[gi])
    return W


def yref(W, xh, N, K, B):
    return [[math.fsum(W[n][k] * h2f(xh[b][k]) for k in range(K)) for n in range(N)] for b in range(B)]


# ---------- case builders ----------
def x_random(rng, B, K, sigmas):
    return [[fp16_bits(sigmas[b] * rng.normal()) for _ in range(K)] for b in range(B)]


def case_dec_exh(fmt, rng):
    N, K, B = 8, 128, 4
    codes = [[(i % 32 + 3 * n + 5 * (i // 32)) % 16 for i in range(K)] for n in range(N)]
    # coverage proof: every code at every (t, m) position of a unit, over all rows/units
    for t in range(4):
        for m in range(8):
            seen = {codes[n][32 * u + 8 * t + m] for n in range(N) for u in range(K // 32)}
            assert seen == set(range(16)), (fmt, t, m, seen)
    if fmt in ("mxfp4", "mxint4"):
        rows = [[0x7F] * 4, [0x01, 0x7F, 0x80, 0x7E], [0xFE, 0x7F, 0x7F, 0x7F], [0x7E, 0x80, 0x81, 0x7D],
                [0x86, 0x79, 0x7F, 0x7F], [0x01] * 4, [0x00] * 4, [0xFF, 0x7F, 0x7F, 0x7F]]
        scales = [s for r in rows for s in r]
        zeros = None
    else:
        G = group_size(fmt)
        ng = K // G
        Z = [0, 1, 7, 8, 15, 255, 3, 12]
        S = [1.0, -0.5, 2.0 ** -24, 0.125, -3.0, 5 * 2.0 ** -24, 1.5, 2048.0]
        scales = [fp16_bits(S[n]) for n in range(N) for g in range(ng)]
        zeros = [Z[(n + g) % 8] if ng > 1 else Z[n] for n in range(N) for g in range(ng)]
    # sparse +-1 activations: x_b[k] != 0 only for k % 4 == b, so each weight feeds exactly one output and every
    # in-unit partial sum has <= 8 terms (keeps FP16 partials exact even for zp = 255). Signs come from the PRNG
    # (a regular sign pattern made every MX dot product cancel to 0 because codes c and c+8 are negatives).
    xh = [[fp16_bits((1.0 if rng.randint(2) else -1.0) if k % 4 == b else 0.0) for k in range(K)] for b in range(B)]
    note = ("decoder-only; MX rows: scales incl. 0x01,0x7E..0x81,0x86,0x79,0xFE (one unit only, so FP32 overflow "
            "gives +-inf, never inf-inf), row 6 all 0x00, row 7 has 0xFF (NaN row). INT4 rows: one FP16 scale per row "
            "(incl. negative and subnormal), zp from {0,1,7,8,15,255,3,12}. Bit-exact y assumes: in-unit partial sums "
            "in FP16 or FP32, scale applied once per unit (or per element) in FP32, cross-unit sum in FP32.")
    return dict(N=N, K=K, B=B, codes=codes, scales=scales, zeros=zeros, xh=xh, Wf=None, packer_contract=False,
                note=note)


def case_quant(fmt, rng):
    N, K, B = 8, 256, 1
    W = [[0.0] * K for _ in range(N)]
    for k in range(K):
        W[0][k] = rng.normal()                                      # r0 normal
        W[7][k] = rng.normal() * (20.0 if rng.randint(16) == 0 else 1.0)  # r7 heavy-tailed
    if fmt in ("mxfp4", "mxint4"):
        ties = ([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0] if fmt == "mxfp4"
                else [0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5])
        ses = [0, -3, 5, -10, 2, 0, -1, 7]
        for u in range(K // 32):
            X = 2.0 ** ses[u]
            vals = [5.0 if fmt == "mxfp4" else 6.5] + [t for t in ties] + [-t for t in ties]
            vals += [0.0] * (32 - len(vals))
            for i in range(32):
                W[1][32 * u + i] = vals[i] * X                       # r1 exact ties scaled by 2^se
        sat = [7.0, 7.9, -6.5, 7.5, -7.6, -7.99, 7.75, 6.01, -6.0, 6.0]
        for u in range(K // 32):
            for i in range(32):
                W[2][32 * u + i] = (sat[i] if i < len(sat) else rng.normal()) * 2.0 ** (u - 4)  # r2 saturation
        for k in range(K):
            W[3][k] = 0.0 if k < 32 else rng.normal()               # r3 all-zero first unit
            W[4][k] = (2.0 ** -130) * (1 + rng.randint(7)) * (-1 if rng.randint(2) else 1)  # r4 tiny amax
            W[5][k] = abs(rng.normal()) + 0.01                      # r5 all-positive
            W[6][k] = 0.3 if k < 128 else -0.3                      # r6 constant
        W[4][5] = 2.0 ** -125                                       # amax < 2^-124, se clamps to -126
    else:
        G = group_size(fmt)
        for k in range(K):
            m = k % 15 - 4                                          # r1 ties: lo=-0.5, hi=1.375, sh = 0.125 exactly
            W[1][k] = (m + 0.5) * 0.125 if (k % G) not in (0, 1) else (-0.5 if k % G == 0 else 1.375)
            W[2][k] = rng.normal() * 3.0 + (rng.uniform() - 0.5)    # r2 wide random (clamp of q possible)
            W[3][k] = 0.0 if k < G else rng.normal()                # r3 all-zero first group
            W[4][k] = 1e-9 * rng.normal()                           # r4 tiny: fp16(range/15) == 0 -> 2^-24
            W[5][k] = abs(rng.normal()) + 0.01                      # r5 all-positive group (lo = 0)
            W[6][k] = 0.3 if k < 128 else -0.3                      # r6 constant group
    Wf = [[f32(v) for v in row] for row in W]
    codes, scales, zeros = quantize(fmt, Wf, N, K)
    xh = x_random(rng, B, K, [1.0])
    note = ("packer contract. rows: 0 normal, 1 exact ties, 2 saturation/clamp, 3 all-zero unit/group, 4 tiny amax "
            "(MX: < 2^-124, se clamp; INT4: scale underflow -> 2^-24), 5 all-positive, 6 constant (+0.3 / -0.3 halves), "
            "7 heavy-tailed")
    return dict(N=N, K=K, B=B, codes=codes, scales=scales, zeros=zeros, xh=xh, Wf=Wf, packer_contract=True, note=note)


def case_gemv(fmt, rng, B):
    N, K = 16, 512
    Wf = [[f32(rng.normal()) for _ in range(K)] for _ in range(N)]
    codes, scales, zeros = quantize(fmt, Wf, N, K)
    sig = [1.0] * B
    if B == 8:
        sig[6], sig[7] = 1e3, 1e-6
    xh = x_random(rng, B, K, sig)
    note = "random normal weights via packer; x sigma per row: %s" % sig
    return dict(N=N, K=K, B=B, codes=codes, scales=scales, zeros=zeros, xh=xh, Wf=Wf, packer_contract=True, note=note)


def case_exact(fmt, rng):
    N, K, B = 8, 256, 2

    def xv():
        r = rng.randint(20)
        return 0.0 if r < 10 else (1.0 if r < 14 else -1.0 if r < 17 else 2.0 if r < 19 else -2.0)

    G = group_size(fmt)
    for _attempt in range(10000):
        xs = [[xv() for _ in range(K)] for _ in range(B)]
        codes = [[0] * K for _ in range(N)]
        scales, zeros = [], []
        for n in range(N):
            if fmt in ("mxfp4", "mxint4"):
                for b in range(K // 32):
                    X = rng.randint(2) - 1 if fmt == "mxfp4" else rng.randint(2) - 2   # se in {-1,0} / {-2,-1}
                    scales.append(X + 127)
                    for i in range(32):
                        # never code 8: MXFP4 -0 (packer never emits it); MXINT4 -8 (amax 8X would change X)
                        c = rng.randint(15); c = c + 1 if c >= 8 else c
                        codes[n][32 * b + i] = c
                    big = 6 + rng.randint(2) if fmt == "mxfp4" else 4 + rng.randint(4)   # |e| >= 4 -> same X
                    codes[n][32 * b + rng.randint(32)] = big | (8 * rng.randint(2)) if fmt == "mxfp4" else (
                        big if rng.randint(2) else (16 - big))
            else:
                for g in range(K // G):
                    zp = 5 + rng.randint(6)
                    scales.append(fp16_bits(0.25))
                    zeros.append(zp)
                    qs = [rng.randint(16) for _ in range(G)]
                    p0 = rng.randint(G); p1 = (p0 + 1 + rng.randint(G - 1)) % G
                    qs[p0], qs[p1] = 0, 15                                 # lo/hi present -> packer reproduces
                    codes[n][G * g: G * g + G] = qs
        Wd = decode(fmt, codes, scales, zeros if zeros else None, N, K)
        ok = all(math.fsum(abs(Wd[n][k] * xs[b][k]) for k in range(K)) <= 512.0 for n in range(N) for b in range(B))
        if ok:
            break
    else:
        raise RuntimeError("exact case: rejection sampling failed")
    Wf = [[f32(v) for v in row] for row in Wd]
    assert all(f32(v) == v for row in Wd for v in row)
    # packer must reproduce the chosen codes (contract case)
    c2, s2, z2 = quantize(fmt, Wf, N, K)
    assert c2 == codes and s2 == scales and (z2 or []) == zeros, fmt
    xh = [[fp16_bits(v) for v in row] for row in xs]
    note = ("every |w*x| multiple of 2^-2 and sum_k |w x| <= 512 per output, so every partial sum in any order is "
            "exact in FP16 (and FP32); y is bit-exact for any correct kernel")
    return dict(N=N, K=K, B=B, codes=codes, scales=scales, zeros=zeros or None, xh=xh, Wf=Wf,
                packer_contract=True, note=note)


# ---------- writer ----------
def write_case(outdir, name, fmt, seed, c):
    N, K, B = c["N"], c["K"], c["B"]
    d = os.path.join(outdir, name)
    os.makedirs(d, exist_ok=True)
    files = {}
    W = decode(fmt, c["codes"], c["scales"], c["zeros"], N, K)
    y = yref(W, c["xh"], N, K, B)
    blobs = {
        "W_plain.u8": pack_units(c["codes"], N, K, False),
        "W_repacked.u8": pack_units(c["codes"], N, K, True),
        "Wdec.f64": struct.pack('<%dd' % (N * K), *[v for r in W for v in r]),
        "x.f16": struct.pack('<%dH' % (B * K), *[v for r in c["xh"] for v in r]),
        "y_ref.f64": struct.pack('<%dd' % (B * N), *[v for r in y for v in r]),
        "y_ref.f16": struct.pack('<%dH' % (B * N), *[fp16_bits(v) if not math.isnan(v) else 0x7E00
                                                     for r in y for v in r]),
    }
    if fmt in ("mxfp4", "mxint4"):
        blobs["scales.u8"] = bytes(c["scales"])
    else:
        blobs["scales.f16"] = struct.pack('<%dH' % len(c["scales"]), *c["scales"])
        blobs["zeros.u8"] = bytes(c["zeros"])
    w16 = pack_mma16(c["codes"], N, K)
    if w16 is not None:
        blobs["W_mma16.u8"] = w16
    if c["Wf"] is not None:
        blobs["Wf.f32"] = struct.pack('<%df' % (N * K), *[v for r in c["Wf"] for v in r])
    for fn, data in sorted(blobs.items()):
        with open(os.path.join(d, fn), "wb") as f:
            f.write(data)
        files[fn] = hashlib.sha256(data).hexdigest()
    man = dict(case=name, format=fmt, N=N, K=K, B=B, group=group_size(fmt), seed=seed,
               packer_contract=c["packer_contract"], note=c["note"], files=files,
               gemv_api_version=2, generator="tests/golden/gen_golden.py")
    with open(os.path.join(d, "manifest.json"), "w") as f:
        json.dump(man, f, indent=1, sort_keys=True)
        f.write("\n")
    return man


def main():
    outdir = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
    top = []
    idx = 0
    for fmt in FMTS:
        builders = [("dec_exh_" + fmt, lambda r, f=fmt: case_dec_exh(f, r)),
                    ("quant_" + fmt, lambda r, f=fmt: case_quant(f, r)),
                    ("gemv_%s_b1" % fmt, lambda r, f=fmt: case_gemv(f, r, 1)),
                    ("gemv_%s_b8" % fmt, lambda r, f=fmt: case_gemv(f, r, 8)),
                    ("exact_" + fmt, lambda r, f=fmt: case_exact(f, r))]
        for name, fn in builders:
            seed = BASE_SEED * 1000 + idx
            idx += 1
            man = write_case(outdir, name, fmt, seed, fn(SplitMix64(seed)))
            top.append({"case": name, "seed": seed, "packer_contract": man["packer_contract"],
                        "files": man["files"]})
            print("wrote", name)
    with open(os.path.join(outdir, "MANIFEST.json"), "w") as f:
        json.dump({"base_seed": BASE_SEED, "cases": top}, f, indent=1, sort_keys=True)
        f.write("\n")


if __name__ == "__main__":
    main()
