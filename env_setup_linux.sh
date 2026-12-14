#!/usr/bin/env bash
# Source this file so exports remain active in your training shell.
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True,garbage_collection_threshold:0.85"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$HOME/.cache/phonon_inductor}"
export TORCHINDUCTOR_FX_GRAPH_CACHE=1
export CUDA_DEVICE_MAX_CONNECTIONS="${CUDA_DEVICE_MAX_CONNECTIONS:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
export TORCHINDUCTOR_COMPILE_THREADS="${TORCHINDUCTOR_COMPILE_THREADS:-2}"
mkdir -p "$TORCHINDUCTOR_CACHE_DIR"
if command -v nvidia-smi >/dev/null; then
    nvidia-smi --query-gpu=name,memory.used,memory.total,temperature.gpu,power.limit,display_active --format=csv
else
    echo "nvidia-smi unavailable. GPU checks skipped." >&2
fi
