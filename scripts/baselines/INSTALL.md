# External baselines (not included in this repository)

Third-party sources are NOT redistributed here. Put them under `third_party/` (ignored by git) and use a separate Python venv.
Versions are the ones used for the reported measurements; licenses are those of the upstream projects.

| baseline | version | license | how |
|---|---|---|---|
| FLUTE | `https://github.com/HanGuo97/flute` commit `9eb83a12d56949bbe7fe9c836ba97a67bd1e3761` (`flute-kernel 0.4.2`) | Apache-2.0 | build from source (the prebuilt wheel did not load against torch 2.9.1) |
| CUTLASS (FLUTE dependency) | `https://github.com/NVIDIA/cutlass`, tag `v3.4.1` | BSD-3-Clause | clone into `third_party/cutlass`; `results/baseline_patches/flute_cutlass_path.patch` sets FLUTE's `CUTLASS_PATH` to `/work/third_party/cutlass/` (the repository mount point in the container: adjust if you build elsewhere) |
| Marlin (INT4) | `https://github.com/IST-DASLab/marlin` commit `1f25790bdd49fba53106164a24666dade68d7c90` | Apache-2.0 | build from source; apply `results/baseline_patches/marlin_sm120_no_cache_hint.patch` (replaces an L2 cache-hint `cp.async` by a plain `cp.async.cg`, needed on SM120) |
| vLLM (Marlin MXFP4 backend) | `vllm==0.34.0` (torch 2.14.0+cu130) | Apache-2.0 | `pip install vllm==0.34.0` in its own venv `third_party/vllm-venv` (used by `scripts/run_vllm_marlin.sh`) |

## FLUTE and Marlin (venv `.venv-baselines`)
```bash
python3 -m venv .venv-baselines && source .venv-baselines/bin/activate
pip install -r requirements-baselines.txt --extra-index-url https://download.pytorch.org/whl/cu130   # torch 2.9.1+cu130
mkdir -p third_party && cd third_party
git clone https://github.com/HanGuo97/flute && git -C flute checkout 9eb83a12d56949bbe7fe9c836ba97a67bd1e3761
git clone --branch v3.4.1 https://github.com/NVIDIA/cutlass cutlass
git -C flute apply ../../results/baseline_patches/flute_cutlass_path.patch      # CUTLASS_PATH = /work/third_party/cutlass/ (edit the patch if the repo is not mounted at /work)
git clone https://github.com/IST-DASLab/marlin && git -C marlin checkout 1f25790bdd49fba53106164a24666dade68d7c90
git -C marlin apply ../../results/baseline_patches/marlin_sm120_no_cache_hint.patch
export CUDA_HOME=/usr/local/cuda TORCH_CUDA_ARCH_LIST=12.0 MAX_JOBS=8      # Python headers (python3-dev) must be available
pip install --no-build-isolation --no-deps ./flute ./marlin
python -c "import torch; print(torch.cuda.get_device_capability())"       # must print (12, 0)
```
Check scripts: `scripts/baselines/flute_kernel_check.py`, Marlin's own `test.py`. Benchmarks: `scripts/baselines/bench_flute.py`, `bench_marlin.py`, `bench_vllm_marlin_mxfp4.py`; the formal runs are driven by `scripts/run_E1.sh` and `scripts/run_vllm_marlin.sh`.
The patch commands above were written down from the original notes and have not been re-run for this repository snapshot.
