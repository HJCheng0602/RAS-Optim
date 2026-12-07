#!/usr/bin/env bash
set -uo pipefail

export CUDA_VISIBLE_DEVICES=GPU-df53ff36-5e66-564c-3890-e61cb50c1c51
export HF_HOME=/tmp/hf-cross-cache
export HF_HUB_ENABLE_HF_TRANSFER=0

PY=/tmp/turboras-cross-env/bin/python
SCRIPT=/workspace/turboras-exp/scripts/run_cross_model.py
OUT=/workspace/turboras-exp/results/cross_model
mkdir -p "$OUT" /workspace/turboras-exp/logs

echo "=== MASTER 2026 SUITE STARTED AT $(date -u) ==="
nvidia-smi --query-compute-apps=pid,used_memory --format=csv

run_model() {
    local model=$1
    local count=$2
    echo ""
    echo "================================================================"
    echo ">>> [$(date -u)] STARTING $model (count=$count)"
    echo "================================================================"
    $PY -u "$SCRIPT" --model "$model" --count "$count" --out "$OUT"
    local rc=$?
    echo "<<< [$(date -u)] FINISHED $model (rc=$rc)"
}

run_model ernie_image 12
run_model qwen_image_21 8
run_model kandinsky6_lite 4

echo ""
echo ">>> [$(date -u)] Ensuring MiniMax-H3-Image download is 100% complete..."
while pgrep -f "MiniMaxAI/MiniMax-H3-Image" >/dev/null 2>&1; do
    echo "  waiting for active minimax_dl process..."
    sleep 15
done
$PY - << "PY"
from huggingface_hub import snapshot_download
snapshot_download(
    "MiniMaxAI/MiniMax-H3-Image",
    cache_dir="/tmp/hf-cross-cache",
    ignore_patterns=["transformer/*", "vae/*", "assets/*", "examples/*"],
    max_workers=4,
)
print("MiniMax-H3-Image verified 100% present!", flush=True)
PY

run_model minimax_h3_image 12

echo "=== MASTER 2026 SUITE FINISHED AT $(date -u) ==="

