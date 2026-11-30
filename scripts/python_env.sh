#!/usr/bin/env bash
set -euo pipefail
REGDP_ENV="${REGDP_ENV:-../../miniconda3/envs/ReGDP}"
case "$REGDP_ENV" in
    /*) echo "REGDP_ENV must be a relative path from the project root" >&2; exit 2 ;;
esac
REGDP_NVIDIA="$REGDP_ENV/lib/python3.9/site-packages/nvidia"
export LD_LIBRARY_PATH="$REGDP_NVIDIA/cuda_nvrtc/lib:$REGDP_NVIDIA/cusparse/lib:$REGDP_NVIDIA/cublas/lib:$REGDP_NVIDIA/cuda_runtime/lib:$REGDP_NVIDIA/cusolver/lib:$REGDP_NVIDIA/cufft/lib:$REGDP_NVIDIA/curand/lib:$REGDP_NVIDIA/nvjitlink/lib:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONUNBUFFERED=1
exec "$REGDP_ENV/bin/python" "$@"
