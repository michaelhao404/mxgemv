#!/usr/bin/env python3
"""R3 diagnostic (host only, stdlib): max |unscaled in-unit partial| sum_{k in unit} (q-zp)*x per (b,n) of an INT4
golden case, and the same with E2M1/MXINT4 elements for MX cases. Shows whether an FP16 in-unit accumulator of the
UNSCALED dot (late scale, PLAN_3 sec. 4.3) can exceed 65504. Usage: fp16_unit_partials.py <golden_case_dir>"""
import json, struct, sys
d = sys.argv[1].rstrip("/") + "/"
m = json.load(open(d + "manifest.json"))
N, K, B, f = m["N"], m["K"], m["B"], m["format"]
G = 128 if f == "int4g128" else 32
W = open(d + "W_plain.u8", "rb").read()
x = struct.unpack("<%de" % (B * K), open(d + "x.f16", "rb").read())
if f.startswith("int4"):
    zp = open(d + "zeros.u8", "rb").read()
M = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
def elem(n, k):
    u = n * (K // 32) + k // 32; i = k % 32
    byte = W[u * 16 + i // 2]; c = (byte >> 4) if i % 2 else (byte & 15)
    if f == "mxfp4": return -M[c & 7] if c & 8 else M[c & 7]
    if f == "mxint4": return c if c < 8 else c - 16
    return c - zp[n * (K // G) + k // G]
worst = (0, None)
for b in range(B):
    for n in range(N):
        for u in range(K // 32):
            # exact partials in element order (running sum magnitude and per-lane sums)
            run = 0.0; lane = [0.0, 0.0]; mx = 0.0
            for i in range(32):
                k = 32 * u + i; p = elem(n, k) * x[b * K + k]
                run += p; lane[i % 2] += p
                mx = max(mx, abs(run), abs(lane[0]), abs(lane[1]))
            if mx > worst[0]: worst = (mx, (b, n, u))
print("case=%s format=%s N=%d K=%d B=%d max |exact unscaled in-unit partial (running sum or half2 lane sum)| = %.6g at (b,n,u)=%s; FP16 max finite 65504"
      % (m["case"], f, N, K, B, worst[0], worst[1]))
