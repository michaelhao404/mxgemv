"""Shared helpers for the Python baseline benchmarks (FLUTE, Marlin): commit id, kernel-only timing, CSV rows.
Timing never includes Python call time: warm = CUDA graph of back-to-back calls; cold = L2 flush + sleep kernel + CUDA
events around one call (the sleep keeps the GPU busy while the CPU enqueues, so start/kernel/end run back to back)."""
import csv, os, subprocess, time
import torch

COLUMNS = ("timestamp,commit,gpu_name,sm_count,kernel,fmt,decode_path,N,K,B,splitk,active_sms,block_size,rows_per_warp,"
           "l2_state,timing_mode,latency_us_median,latency_us_p10,latency_us_p90,gbps,pct_peak_theory,pct_peak_measured,"
           "max_rel_err,max_rel,gpu_idle_check").split(",")   # max_rel (A's metric) is not computed for external baselines: left empty

def now_tw():
    return time.strftime("%Y-%m-%dT%H:%M:%S+08:00", time.gmtime(time.time() + 8 * 3600))

def make_flush(props):
    l2 = getattr(props, "L2_cache_size", 96 << 20)
    return torch.empty(2 * l2 + (16 << 20), dtype=torch.uint8, device="cuda")

def append_rows(path, rows):
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.writer(f)
        if new: w.writerow(COLUMNS)
        w.writerows([r[:23] + [""] + r[23:] for r in rows])   # 24-column rows -> insert empty max_rel

def commit():
    if os.environ.get("MXB_COMMIT"): return os.environ["MXB_COMMIT"]
    try:
        h = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
        d = subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], text=True).strip()
        return h + ("-dirty" if d else "")
    except Exception:
        return "nogit"

WARMUP_MS = float(os.environ.get("MXB_WARMUP_MS", "1000"))   # same time-based warm-up as the C++ bench (--warmup-ms), see STATE.md

def warm_up(fn, flush=None, ms=None):
    """Run fn (after an L2 flush if given) for >= ms of wall time so the GPU leaves its idle power state before timing."""
    ms = WARMUP_MS if ms is None else ms
    if ms <= 0: return
    t0 = time.time()
    while (time.time() - t0) * 1000 < ms:
        for _ in range(20):
            if flush is not None: flush.zero_()
            fn()
        torch.cuda.synchronize()

def _summ(ts):
    ts = sorted(ts); return ts[len(ts) // 2], ts[int(.1 * (len(ts) - 1))], ts[int(.9 * (len(ts) - 1) + .5)]

def graph_time_us(fn, reps=100, iters=20):
    """Warm-L2 per-call latency: CUDA graph of `reps` back-to-back calls (no Python in the timed region)."""
    s = torch.cuda.Stream(); g = torch.cuda.CUDAGraph()
    with torch.cuda.stream(s):
        fn()                                         # lazy init outside capture
    torch.cuda.synchronize()
    with torch.cuda.graph(g, stream=s):
        for _ in range(reps): fn()
    for _ in range(3): g.replay()
    t0 = time.time()
    while (time.time() - t0) * 1000 < WARMUP_MS: g.replay(); torch.cuda.synchronize()
    torch.cuda.synchronize(); ts = []
    for _ in range(iters):
        a = torch.cuda.Event(enable_timing=True); b = torch.cuda.Event(enable_timing=True)
        a.record(); g.replay(); b.record(); b.synchronize(); ts.append(a.elapsed_time(b) * 1000 / reps)
    return _summ(ts)

def event_time_cold_us(fn, flush, iters=50, warmup=10):
    """Cold-L2 latency of one call. Per iteration: flush the L2, then a sleep kernel keeps the GPU busy while the CPU
    enqueues [start event, fn, end event]; those three then run back to back on the GPU, so Python/launch time is not
    inside the interval (same method as the C++ bench). Event resolution on this machine is ~2 us."""
    warm_up(fn, flush)
    for _ in range(warmup): flush.zero_(); fn()
    torch.cuda.synchronize(); ev = []
    for _ in range(iters):
        flush.zero_(); torch.cuda._sleep(2_000_000)
        a = torch.cuda.Event(enable_timing=True); b = torch.cuda.Event(enable_timing=True)
        a.record(); fn(); b.record(); ev.append((a, b))
    torch.cuda.synchronize()
    return _summ([a.elapsed_time(b) * 1000 for a, b in ev])
