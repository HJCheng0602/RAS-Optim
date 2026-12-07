#!/usr/bin/env bash
set -euo pipefail

# Reproducible GPU environment setup reusing existing EFS caches when mounted.
# Supports both /workspace (H200/vllm-openai pods) and /efs (B300/vforge pods).
if [[ -d /workspace/vsa-sparse-test ]]; then
  EFS_ROOT=/workspace/vsa-sparse-test
elif [[ -d /efs/vsa-sparse-test ]]; then
  EFS_ROOT=/efs/vsa-sparse-test
else
  EFS_ROOT="${EFS_ROOT:-/tmp/turboras-efs}"
  mkdir -p "$EFS_ROOT"
fi

export HF_HOME="${HF_HOME:-$EFS_ROOT/cache/huggingface}"
export TORCH_HOME="${TORCH_HOME:-$EFS_ROOT/cache/torch}"
export HF_HUB_DISABLE_TELEMETRY=1
export PYTHONUNBUFFERED=1

VENV_DIR="${VENV_DIR:-/tmp/turboras-env}"
RAS_DIR="${RAS_DIR:-/tmp/microsoft-ras}"
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

echo "[setup_env] EFS_ROOT=$EFS_ROOT"
echo "[setup_env] VENV_DIR=$VENV_DIR"
echo "[setup_env] REPO_DIR=$REPO_DIR"

if [[ ! -x "$VENV_DIR/bin/python" ]]; then
  if command -v uv >/dev/null 2>&1; then
    uv venv --seed --system-site-packages "$VENV_DIR"
    uv pip install --python "$VENV_DIR/bin/python" \
      'diffusers==0.31.0' 'transformers==4.46.3' 'accelerate==1.1.1' \
      'huggingface-hub==0.36.0' 'peft==0.13.2' \
      protobuf sentencepiece safetensors scipy lpips pytorch-fid \
      beautifulsoup4 ftfy matplotlib
  else
    python3 -m venv --system-site-packages "$VENV_DIR"
    "$VENV_DIR/bin/pip" install \
      'diffusers==0.31.0' 'transformers==4.46.3' 'accelerate==1.1.1' \
      'huggingface-hub==0.36.0' 'peft==0.13.2' \
      protobuf sentencepiece safetensors scipy lpips pytorch-fid \
      beautifulsoup4 ftfy matplotlib
  fi
fi

if [[ ! -d "$RAS_DIR/.git" ]]; then
  git clone https://github.com/microsoft/RAS.git "$RAS_DIR"
  git -C "$RAS_DIR" checkout f35782feefa6f4d84da397f8f1d73d1eb2f84d69
fi

"$VENV_DIR/bin/pip" install --no-deps -e "$REPO_DIR"
echo "[setup_env] Done. Activate with: export PYTHONPATH=$RAS_DIR/src:\$PYTHONPATH"
