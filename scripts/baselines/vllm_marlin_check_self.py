#!/usr/bin/env python3
"""Step 1 of the vLLM Marlin MXFP4 baseline: vLLM's own weight generator + apply_fp4_marlin_linear against its weight_ref (FP16 and BF16)."""
import sys, torch
from vllm.model_executor.layers.quantization.utils.marlin_utils_fp4 import rand_marlin_weight_mxfp4_like, apply_fp4_marlin_linear
print("torch", torch.__version__, "cuda", torch.version.cuda, "cap", torch.cuda.get_device_capability())
import vllm; print("vllm", vllm.__version__)
torch.manual_seed(0)
for dt in (torch.float16, torch.bfloat16):
    for N, K in ((256, 256), (1024, 1024), (4096, 4096)):
        w = torch.empty(N, K, dtype=dt, device="cuda")
        try:
            ref, qw, sc, = rand_marlin_weight_mxfp4_like(w, 32)
        except Exception as e:
            print(dt, N, K, "gen FAILED", repr(e)[:200]); continue
        for M in (1, 2, 4, 8):
            x = torch.randn(M, K, dtype=dt, device="cuda")
            try:
                y = apply_fp4_marlin_linear(x, qw, sc, None, None, N, K)
                torch.cuda.synchronize()
            except Exception as e:
                print(dt, N, K, M, "apply FAILED", repr(e)[:300]); break
            r = x.float() @ ref.float()
            err = ((y.float() - r).abs().mean() / r.abs().mean()).item(); mx = ((y.float() - r).abs().max() / r.abs().max()).item()
            print(f"{str(dt):15s} N={N} K={K} M={M} mean-rel {err:.2e} max/maxabs {mx:.2e}")
