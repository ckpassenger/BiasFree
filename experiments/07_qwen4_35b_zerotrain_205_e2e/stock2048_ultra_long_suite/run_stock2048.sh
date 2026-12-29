#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SHARD_ID="${1:-0}"
NUM_SHARDS="${2:-4}"
CAP_TOKENS="${3:-8000}"
EFFORT="${4:-high}"
VARIANT="${5:-${ZT_VARIANT:-factory_qsa_2048}}"
TARGET_IDS_FILE="${6:-}"

export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
export TOKENIZERS_PARALLELISM=false
export TRANSFORMERS_NO_TF=1
export USE_TF=0
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

SCRATCH_ROOT="${RTP_SCRATCH_DIR:-/tmp/qwen4_stock2048_scratch}"
mkdir -p "$SCRATCH_ROOT/tmp" "$SCRATCH_ROOT/triton" "$SCRATCH_ROOT/inductor"
export TMPDIR="$SCRATCH_ROOT/tmp"
export TRITON_CACHE_DIR="$SCRATCH_ROOT/triton"
export TORCHINDUCTOR_CACHE_DIR="$SCRATCH_ROOT/inductor"

if [[ "$(uname -s)" == "Linux" ]]; then
  CLEAN_LD=""
  IFS=':' read -ra _ld_parts <<< "${LD_LIBRARY_PATH:-}"
  for _p in "${_ld_parts[@]}"; do
    if [[ -n "${_p}" && "${_p}" != *"/cuda"*"/compat"* ]]; then
      CLEAN_LD="${CLEAN_LD:+${CLEAN_LD}:}${_p}"
    fi
  done
  HOST_CUDA_DIRS=""
  for _d in /lib64 /usr/lib/x86_64-linux-gnu /usr/lib64; do
    if [[ -f "${_d}/libcuda.so.1" ]]; then
      HOST_CUDA_DIRS="${HOST_CUDA_DIRS:+${HOST_CUDA_DIRS}:}${_d}"
    fi
  done
  export LD_LIBRARY_PATH="${HOST_CUDA_DIRS}${CLEAN_LD:+:${CLEAN_LD}}"
fi

OUT_TARGET="${RTP_OUTPUT_DIR:-./outputs}"
mkdir -p "$OUT_TARGET"

echo "=== Qwen4-35B-A3B (40L Native QSA) Single-GPU H20 Official Stock BF16+2048 Ultra-Long (36K-76K) Runner: shard=${SHARD_ID}/${NUM_SHARDS} cap=${CAP_TOKENS} effort=${EFFORT} ==="
nvidia-smi --query-gpu=index,name,memory.total,memory.free --format=csv,noheader || true
python3 - <<'PY'
import torch
print(f"PyTorch {torch.__version__} | CUDA={torch.cuda.is_available()} | GPUs={torch.cuda.device_count()}")
assert torch.cuda.is_available() and torch.cuda.device_count() >= 1, f">=1 GPU required, got {torch.cuda.device_count()}"
PY

EXTRA_ARGS=()
if [[ -n "$TARGET_IDS_FILE" ]]; then
  EXTRA_ARGS+=(--target-ids-file "$TARGET_IDS_FILE")
fi

python3 -u "${SCRIPT_DIR}/run_qwen4_stock2048_worker.py" \
  --model-dir "${QWEN4_MODEL_DIR:-/apdcephfs_qy3/share_305164797/passencheng/hf_models/Qwen4-35B-A3B}" \
  --shard-id "$SHARD_ID" \
  --num-shards "$NUM_SHARDS" \
  --cap "$CAP_TOKENS" \
  --effort "$EFFORT" \
  --variant "$VARIANT" \
  --out-dir "$OUT_TARGET" \
  "${EXTRA_ARGS[@]}"
