#!/usr/bin/env bash
# Interactive container with this repository at /workspace/pod and a persistent Hugging Face cache.
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
IMAGE="${POD_IMAGE:-pod:latest}"
mkdir -p "$HOME/.cache/huggingface"
exec docker run --gpus all -it --rm \
  --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 \
  -v "$REPO":/workspace/pod \
  -v "$HOME/.cache/huggingface":/root/.cache/huggingface \
  -e HF_HOME=/root/.cache/huggingface -e HF_TOKEN="${HF_TOKEN:-}" \
  -w /workspace/pod \
  "$IMAGE" bash -c "pip install --quiet --root-user-action=ignore --no-deps -e . && exec bash"
