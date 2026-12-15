#!/usr/bin/env python3
"""Independent checker for tests/golden (R0). Written from docs/PACKING.md tables only; does NOT import the
generator. Python 3 stdlib only.  Usage: python3 -I tests/golden/check_golden.py [GOLDEN_DIR]
Exit 0 iff every check passes. Prints one PASS/FAIL line per check per case.
GEMV_API_VERSION 2: W_mma16.u8 (PACKING.md sec. 3.3) is decoded byte by byte back to element codes (inverse direction of the
generator's packer) and must equal the PLAIN codes, every (n, k) exactly once; required iff N % 8 == 0 and K % 64 == 0.
"""
import hashlib, json, math, os, struct, sys

# PACKING.md sec. 2 table
E2M1_MAG = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
# PACKING.md sec. 3.2 table: (byte of word, nibble) -> element position m
REPACK_TABLE = {(0, 0): 0, (0, 1): 2, (1, 0): 4, (1, 1): 6, (2, 0): 1, (2, 1): 3, (3, 0): 5, (3, 1): 7}
GROUP = {"mxfp4": 32, "mxint4": 32, "int4g32": 32, "int4g128": 128}

failures = 0


def report(case, check, ok, detail=""):
    global failures
    if not ok:
        failures += 1
    print("%-4s %-18s %-26s %s" % ("PASS" if ok else "FAIL", case, check, detail))


def half(bits):
    return struct.unpack('<e', struct.pack('<H', bits))[0]


def to_half_bits(v):
    if math.isnan(v):
        return 0x7E00
    try:
        return struct.unpack('<H', struct.pack('<e', v))[0]
    except OverflowError:
        return 0xFC00 if v < 0 else 0x7C00


def e8m0_value(s):                    # PACKING.md sec. 5
    if s == 255:
        return float('nan')
    if s == 0:
        return math.ldexp(1.0, -127)
    return math.ldexp(1.0, s - 127)


def element_value(fmt, c):            # PACKING.md sec. 2
    if fmt == "mxfp4":
        return (-1.0 if c >= 8 else 1.0) * E2M1_MAG[c % 8]
    if fmt == "mxint4":
        return float(c - 16 if c >= 8 else c)
    return float(c)


def codes_from_plain(buf, N, K):      # sec. 3.1: element i = nibble i%2 of byte i/2 of the unit
    out = []
    for n in range(N):
        row = []
        for b in range(K // 32):
            unit = buf[(n * (K // 32) + b) * 16:(n * (K // 32) + b) * 16 + 16]
            for i in range(32):
                byte = unit[i // 2]
                row.append(byte & 15 if i % 2 == 0 else byte >> 4)
        out.append(row)
    return out


def codes_from_repacked(buf, N, K):   # sec. 3.2 byte/nibble table
    out = []
    for n in range(N):
        row = [None] * K
        for b in range(K // 32):
            base = (n * (K // 32) + b) * 16
            for t in range(4):
                for by in range(4):
                    byte = buf[base + 4 * t + by]
                    for nib in range(2):
                        m = REPACK_TABLE[(by, nib)]
                        row[32 * b + 8 * t + m] = (byte >> (4 * nib)) & 15
        out.append(row)
    return out


def repack_from_codes(codes, N, K):   # writes bytes using the sec. 3.2 table (inverse direction)
    inv = {m: bn for bn, m in REPACK_TABLE.items()}
    out = bytearray(N * K // 2)
    for n in range(N):
        for k in range(K):
            b, i = k // 32, k % 32
            t, m = i // 8, i % 8
            by, nib = inv[m]
            out[(n * (K // 32) + b) * 16 + 4 * t + by] |= codes[n][k] << (4 * nib)
    return bytes(out)


def codes_from_mma16(buf, N, K):     # sec. 3.3, read direction: byte -> (n, k) of each nibble
    out = [[None] * K for _ in range(N)]
    dup = 0
    def put(n, k, v):
        nonlocal dup
        if out[n][k] is not None:
            dup += 1
        out[n][k] = v
    for T in range((N + 15) // 16):
        full = 16 * T + 16 <= N
        for c in range(K // 64):
            for l in range(32):
                g, t = l // 4, l % 4
                nwords = 4 if full else 2
                for j in range(nwords):
                    off = T * 8 * K + (32 * c + l) * (16 if full else 8) + 4 * j
                    for by in range(4):
                        byte = buf[off + by]
                        for nib in range(2):
                            m = REPACK_TABLE[(by, nib)]          # element m of the word's pack_word() input e[]
                            v = (byte >> (4 * nib)) & 15
                            if full:
                                r0 = 16 * T + g
                                k = 32 * (2 * c + j // 2) + 8 * t + 4 * (j % 2)
                                # e = {(r0,k), (r0,k+1), (r1,k), (r1,k+1), (r0,k+2), (r0,k+3), (r1,k+2), (r1,k+3)}
                                n = r0 + 8 * ((m // 2) % 2)
                                kk = k + (m % 2) + 2 * (m // 4)
                            else:
                                n = 16 * T + g
                                kk = 32 * (2 * c + j) + 8 * t + m
                            put(n, kk, v)
    return out, dup


def plain_from_codes(codes, N, K):
    out = bytearray(N * K // 2)
    for n in range(N):
        for k in range(K):
            out[n * K // 2 + k // 2] |= codes[n][k] << (4 * (k % 2))
    return bytes(out)


def dequant(fmt, codes, scales, zeros, N, K):   # sec. 2 + 4
    G = GROUP[fmt]
    W = []
    for n in range(N):
        row = []
        for k in range(K):
            idx = n * (K // G) + k // G
            if fmt.startswith("mx"):
                row.append(e8m0_value(scales[idx]) * element_value(fmt, codes[n][k]))
            else:
                row.append(half(scales[idx]) * (codes[n][k] - zeros[idx]))
        W.append(row)
    return W


# ---- independent quantizer (sec. 6) ----
def rne(t):
    f = math.floor(t)
    d = t - f
    if d > 0.5 or (d == 0.5 and f % 2 == 1):
        return int(f) + 1
    return int(f)


def quantize(fmt, Wf, N, K):
    G = GROUP[fmt]
    codes = [[0] * K for _ in range(N)]
    scales, zeros = [], []
    for n in range(N):
        for g in range(K // G):
            v = Wf[n][g * G:(g + 1) * G]
            if fmt.startswith("mx"):
                amax = max(abs(a) for a in v)
                if amax == 0:
                    s = 127
                else:
                    E = math.frexp(amax)[1] - 1
                    s = min(127, max(-126, E - 2)) + 127
                X = math.ldexp(1.0, s - 127)
                scales.append(s)
                for i, a in enumerate(v):
                    t = a / X
                    if fmt == "mxfp4":
                        mag = abs(t)
                        if mag >= 6:
                            mc = 7
                        else:
                            # nearest; exact tie -> even code (sec. 6.2)
                            cands = sorted(range(8), key=lambda c: (abs(mag - E2M1_MAG[c]), c % 2))
                            mc = cands[0]
                        codes[n][g * G + i] = mc + 8 if (t < 0 and mc != 0) else mc
                    else:
                        q = min(7, max(-8, rne(t)))
                        codes[n][g * G + i] = q % 16
            else:
                lo, hi = min(0.0, min(v)), max(0.0, max(v))
                if lo == hi:
                    sb, zp, qs = to_half_bits(1.0), 0, [0] * G
                else:
                    sb = to_half_bits((hi - lo) / 15)
                    if half(sb) == 0:
                        sb = 1
                    sh = half(sb)
                    assert not math.isinf(sh)
                    zp = min(15, max(0, rne(-lo / sh)))
                    qs = [min(15, max(0, rne(a / sh) + zp)) for a in v]
                scales.append(sb)
                zeros.append(zp)
                codes[n][g * G:(g + 1) * G] = qs
    return codes, scales, zeros


def same_f64(a, b):
    return (math.isnan(a) and math.isnan(b)) or struct.pack('<d', a) == struct.pack('<d', b)


def check_case(d):
    man = json.load(open(os.path.join(d, "manifest.json")))
    name, fmt, N, K, B = man["case"], man["format"], man["N"], man["K"], man["B"]
    raw = {}
    ok = True
    for fn, h in man["files"].items():
        raw[fn] = open(os.path.join(d, fn), "rb").read()
        ok &= hashlib.sha256(raw[fn]).hexdigest() == h
    report(name, "sha256", ok)
    G = GROUP[fmt]
    if fmt.startswith("mx"):
        scales = list(raw["scales.u8"])
        zeros = None
        report(name, "sizes", len(scales) == N * K // 32 and "zeros.u8" not in raw)
    else:
        scales = list(struct.unpack('<%dH' % (len(raw["scales.f16"]) // 2), raw["scales.f16"]))
        zeros = list(raw["zeros.u8"])
        report(name, "sizes", len(scales) == N * K // G and len(zeros) == N * K // G)
    report(name, "W size", len(raw["W_plain.u8"]) == N * K // 2 == len(raw["W_repacked.u8"]))
    cp = codes_from_plain(raw["W_plain.u8"], N, K)
    cr = codes_from_repacked(raw["W_repacked.u8"], N, K)
    report(name, "decode plain==repack", cp == cr)
    report(name, "repack(plain)==file", repack_from_codes(cp, N, K) == raw["W_repacked.u8"])
    report(name, "plain roundtrip", plain_from_codes(cp, N, K) == raw["W_plain.u8"])
    if N % 8 == 0 and K % 64 == 0:
        ok16 = "W_mma16.u8" in raw and len(raw["W_mma16.u8"]) == N * K // 2
        report(name, "W_mma16 present+size", ok16)
        if ok16:
            cm, dup = codes_from_mma16(raw["W_mma16.u8"], N, K)
            report(name, "decode mma16==plain", dup == 0 and cm == cp, "duplicates=%d" % dup)
    else:
        report(name, "no W_mma16 (shape)", "W_mma16.u8" not in raw)
    W = dequant(fmt, cp, scales, zeros, N, K)
    Wfile = struct.unpack('<%dd' % (N * K), raw["Wdec.f64"])
    report(name, "Wdec bit-exact", all(same_f64(W[n][k], Wfile[n * K + k]) for n in range(N) for k in range(K)))
    xb = struct.unpack('<%dH' % (B * K), raw["x.f16"])
    x = [[half(xb[b * K + k]) for k in range(K)] for b in range(B)]
    y = [[math.fsum(W[n][k] * x[b][k] for k in range(K)) for n in range(N)] for b in range(B)]
    yf = struct.unpack('<%dd' % (B * N), raw["y_ref.f64"])
    report(name, "y_ref bit-exact", all(same_f64(y[b][n], yf[b * N + n]) for b in range(B) for n in range(N)))
    yh = struct.unpack('<%dH' % (B * N), raw["y_ref.f16"])
    report(name, "y_ref.f16", all(to_half_bits(y[b][n]) == yh[b * N + n] for b in range(B) for n in range(N)))
    if man["packer_contract"]:
        Wf = struct.unpack('<%df' % (N * K), raw["Wf.f32"])
        Wf = [list(Wf[n * K:(n + 1) * K]) for n in range(N)]
        qc, qs, qz = quantize(fmt, Wf, N, K)
        okq = plain_from_codes(qc, N, K) == raw["W_plain.u8"] and qs == scales and (zeros is None or qz == zeros)
        report(name, "packer reproduces", okq)
        if fmt.startswith("mx"):
            report(name, "scales in 1..254", all(1 <= s <= 254 for s in scales))
            if fmt == "mxfp4":
                report(name, "no -0 code", all(c != 8 for r in cp for c in r))
        else:
            report(name, "zp in 0..15, s>0", all(0 <= z <= 15 for z in zeros) and all(half(s) > 0 for s in scales))
    if name.startswith("dec_exh"):
        cov = all({cp[n][32 * u + 8 * t + m] for n in range(N) for u in range(K // 32)} == set(range(16))
                  for t in range(4) for m in range(8))
        report(name, "coverage 16x(t,m)", cov)
    if name.startswith("exact"):
        okx = True
        for b in range(B):
            for n in range(N):
                prods = [W[n][k] * x[b][k] for k in range(K)]
                okx &= all((p * 4).is_integer() for p in prods) and math.fsum(abs(p) for p in prods) <= 512
                okx &= half(to_half_bits(y[b][n])) == y[b][n]
        report(name, "exactness premise", okx)


def worked_examples():
    # sec. 6.5
    v = [5.0, -1.25, 0.3, -7.6] + [0.0] * 28
    c, s, _ = quantize("mxfp4", [v], 1, 32)
    report("sec6.5", "mxfp4 example", s == [0x7F] and c[0][:4] == [0x6, 0xA, 0x1, 0xF], "%s %s" % (s, c[0][:4]))
    c, s, _ = quantize("mxint4", [v], 1, 32)
    report("sec6.5", "mxint4 example", s == [0x7F] and c[0][:4] == [0x5, 0xF, 0x0, 0x8], "%s %s" % (s, c[0][:4]))
    # sec. 3.2: codes m = 0..7 in word 0
    codes = [list(range(8)) + [0] * 24]
    pl = plain_from_codes(codes, 1, 32)[:4]
    rp = repack_from_codes(codes, 1, 32)[:4]
    report("sec3.2", "plain word", pl == bytes([0x10, 0x32, 0x54, 0x76]) and struct.unpack('<I', pl)[0] == 0x76543210,
           pl.hex())
    report("sec3.2", "repacked word", rp == bytes([0x20, 0x64, 0x31, 0x75]) and struct.unpack('<I', rp)[0] == 0x75316420,
           rp.hex())


def sizes():
    # sec. 4 example 4096x4096; plus team shapes (informative)
    N = K = 4096
    got = (N * K // 2, N * K // 32, N * K // 128 * 2, N * K // 128)
    report("sec4", "4096x4096 sizes", got == (8388608, 524288, 262144, 131072), "%s" % (got,))
    for N, K in ((4096, 4096), (14336, 4096), (28672, 8192)):
        w = N * K // 2
        print("INFO sizes N=%d K=%d: W=%d B; +E8M0=%d B (total %.3f MiB); +g32 s/z=%d B (total %.3f MiB); "
              "+g128 s/z=%d B (total %.3f MiB)" % (N, K, w, N * K // 32, (w + N * K // 32) / 2**20,
                                                   N * K // 16 + N * K // 32, (w + N * K // 16 + N * K // 32) / 2**20,
                                                   N * K // 64 + N * K // 128, (w + N * K // 64 + N * K // 128) / 2**20))


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
    worked_examples()
    sizes()
    cases = sorted(e for e in os.listdir(root) if os.path.isfile(os.path.join(root, e, "manifest.json")))
    for c in cases:
        check_case(os.path.join(root, c))
    print("cases=%d failures=%d" % (len(cases), failures))
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
