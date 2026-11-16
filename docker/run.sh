#!/usr/bin/env bash
# Interactive container with this repository at /workspace/pod and a persistent Hugging Face cache.
# Uses pod:latest when it was built (docker/build.sh), else the NVIDIA vLLM image with the dependencies
# installed on entry (about two minutes, repeated on every start since the container is removed on exit).
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
if [[ -n "${POD_IMAGE:-}" ]]; then IMAGE="$POD_IMAGE"
elif docker image inspect pod:latest >/dev/null 2>&1; then IMAGE=pod:latest
else IMAGE=nvcr.io/nvidia/vllm:26.01-py3; fi
echo "image: $IMAGE"
mkdir -p "$HOME/.cache/huggingface"
exec docker run --gpus all -it --rm \
  --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 \
  -v "$REPO":/workspace/pod \
  -v "$HOME/.cache/huggingface":/root/.cache/huggingface \
  -e HF_HOME=/root/.cache/huggingface -e HF_TOKEN="${HF_TOKEN:-}" \
  -w /workspace/pod \
  "$IMAGE" bash -c 'if python -c "import sklearn, scipy, yaml, pyarrow, bm25s" 2>/dev/null; then pip install --quiet --root-user-action=ignore --no-deps -e /workspace/pod; else bash docker/install.sh /workspace/pod; fi; exec bash'
