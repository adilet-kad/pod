#!/usr/bin/env bash
# Build the pod:latest image (NVIDIA vLLM image + PoD dependencies).
set -euo pipefail
cd "$(dirname "$0")/.."
docker build -f docker/Dockerfile -t pod:latest .
