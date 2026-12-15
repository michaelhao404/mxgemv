#!/usr/bin/env python3
"""Step 2: our MXFP4 definition (docs/PACKING.md: PLAIN bytes, nibble i%2 of byte i/2, E2M1 table, E8M0 scale [N][K/32]) fed to vLLM's Marlin MXFP4 path
(prepare_fp4_layer_for_marlin + apply_fp4_marlin_linear, BF16 activations) and compared with a float64 reference computed from OUR definition.
Cases: (a) random PLAIN bytes + E8M0 scales on the benchmark shapes, (b) the golden cases of tests/golden (small N, padded by vLLM)."""
import sys, glob, json, os, numpy as np, torch
from vllm.model_executor.layers.quantization.utils.marlin_utils_fp4 import apply_fp4_marlin_linear, prepare_fp4_layer_for_marlin
from vllm.model_executor.layers.quantization.utils.marlin_utils import marlin_make_workspace_new, MARLIN_MAX_BLOCKS_PER_SM
WS = marlin_make_workspace_new(torch.device('cuda'), MARLIN_MAX_BLOCKS_PER_SM)   # persistent lock workspace = the benchmark path (vLLM's own serving path)
M_TAB = np.array([0, .5, 1, 1.5, 2, 3, 4, 6])
def decode_plain(wp, sc, N, K):          # wp uint8 [N, K/2], sc uint8 [N, K/32] -> float64 [N, K]
    lo = wp & 15; hi = wp >> 4; c = np.stack([lo, hi], 2).reshape(N, K)
    e = np.where(c & 8, -M_TAB[c & 7], M_TAB[c & 7]); s = np.exp2(sc.astype(np.float64) - 127)
    return e * np.repeat(s, 32, axis=1)
def max_rel_err(y, r): return np.abs(y - r).max() / (np.abs(r).max() + 1e-6)
def max_rel_a(y, r):
    m = (np.isfinite(y) & np.isfinite(r) & (np.abs(r) < 65520)); return (np.abs(y - r)[m] / np.maximum(np.abs(r)[m], 2.0 ** -24)).max()
class L(torch.nn.Module): pass
def vllm_layer(wp, sc, N, K, dt):
    l = L(); l.output_size_per_partition = N; l.input_size_per_partition = K; l.params_dtype = dt
    l.weight = torch.nn.Parameter(torch.from_numpy(wp).cuda(), requires_grad=False); l.weight_scale = torch.nn.Parameter(torch.from_numpy(sc).cuda(), requires_grad=False)
    prepare_fp4_layer_for_marlin(l); return l
def run(wp, sc, N, K, xs, label, dt=torch.bfloat16):
    W = decode_plain(wp, sc, N, K); l = vllm_layer(wp, sc, N, K, dt); worst = [0, 0, 0]
    for x in xs:
        xb = torch.from_numpy(x.astype(np.float32)).cuda().to(dt); y = apply_fp4_marlin_linear(xb, l.weight, l.weight_scale, None, WS, N, K).float().cpu().numpy().astype(np.float64)
        r = xb.float().cpu().numpy().astype(np.float64) @ W.T              # reference from OUR definition, x as seen by the kernel (bf16-rounded)
        a, b = max_rel_err(y, r), max_rel_a(y, r); worst = [max(worst[0], a), max(worst[1], b), worst[2] + 1]
    print(f"{label:34s} dtype={str(dt)[6:]} cases(M)={worst[2]} max_rel_err {worst[0]:.2e}  max_rel(A) {worst[1]:.2e}"); return worst
rng = np.random.default_rng(7); ok = True
for N, K in ((4096, 4096), (14336, 4096), (4096, 14336)):
    wp = rng.integers(0, 256, (N, K // 2), dtype=np.uint8); sc = rng.integers(118, 128, (N, K // 32), dtype=np.uint8)
    xs = [rng.standard_normal((M, K)) for M in (1, 2, 4, 8)]
    w = run(wp, sc, N, K, xs, f"random bytes {N}x{K}"); ok &= w[0] < 1e-2
# golden cases
for d in sorted(glob.glob("tests/golden/*mxfp4*")):
    mf = json.load(open(d + "/manifest.json"))
    if mf.get("format") != "mxfp4" or not mf.get("packer_contract"): continue
    N, K, B = mf["N"], mf["K"], mf["B"]
    wp = np.fromfile(d + "/W_plain.u8", dtype=np.uint8).reshape(N, K // 2); sc = np.fromfile(d + "/scales.u8", dtype=np.uint8).reshape(N, K // 32)
    x = np.fromfile(d + "/x.f16", dtype=np.float16).astype(np.float64).reshape(B, K); yref = np.fromfile(d + "/y_ref.f64", dtype=np.float64).reshape(B, N)
    try:
        run(wp, sc, N, K, [x], f"golden {os.path.basename(d)} {N}x{K}B{B}")
        l = vllm_layer(wp, sc, N, K, torch.bfloat16); xb = torch.from_numpy(x.astype(np.float32)).cuda().bfloat16()
        y = apply_fp4_marlin_linear(xb, l.weight, l.weight_scale, None, WS, N, K).float().cpu().numpy().astype(np.float64)
        print(f"{'':34s} vs golden y_ref.f64 (x in FP16): max_rel_err {max_rel_err(y, yref):.2e}")
    except Exception as e: print(f"golden {os.path.basename(d)} {N}x{K}: FAILED {repr(e)[:160]}")
print("ALL RANDOM CASES max_rel_err < 1e-2:", ok)
# negative control: swapped nibbles must NOT match (shows the check is sensitive to the nibble order)
N, K = 1024, 1024; wp = rng.integers(0, 256, (N, K // 2), dtype=np.uint8); sc = rng.integers(118, 128, (N, K // 32), dtype=np.uint8)
x = rng.standard_normal((2, K)); l = vllm_layer(((wp << 4) | (wp >> 4)).astype(np.uint8), sc, N, K, torch.bfloat16); xb = torch.from_numpy(x.astype(np.float32)).cuda().bfloat16()
y = apply_fp4_marlin_linear(xb, l.weight, l.weight_scale, None, WS, N, K).float().cpu().numpy().astype(np.float64); r = xb.float().cpu().numpy().astype(np.float64) @ decode_plain(wp, sc, N, K).T
print("negative control (nibbles swapped before vLLM): max_rel_err %.2e (must be >> 1e-2)" % max_rel_err(y, r))
