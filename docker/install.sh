#!/usr/bin/env bash
# Install PoD and its RAG extras on top of the NVIDIA vLLM image without replacing the image's
# torch, transformers, vllm or numpy builds.
set -euo pipefail
SRC="${1:-$(cd "$(dirname "$0")/.." && pwd)}"
CON=$(mktemp)
python - > "$CON" <<'PY'
import importlib.metadata as md
for pkg in ["torch", "transformers", "vllm", "numpy", "tokenizers", "triton", "huggingface_hub", "safetensors", "accelerate"]:
    try:
        print(f"{pkg}=={md.version(pkg)}")
    except md.PackageNotFoundError:
        pass
PY
python -m pip install --quiet --root-user-action=ignore -c "$CON" -e "$SRC[rag,dev]"
rm -f "$CON"
python -c "import pod, transformers, sentence_transformers, datasets, bm25s; print('pod', pod.__version__)"
