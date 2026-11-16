#!/usr/bin/env bash
# Post-hoc check with another generator on the wiki-18 datasets: signals (GPU), certification (CPU) and a
# comparison against the main runs. Results go to results/<ds>__<tag>_{self,large} and results/posthoc/.
#   bash experiments/run_generator.sh [--tag d] [--model HF_NAME] [--datasets "nq_w18 popqa_w18"] [--seeds 100] [--jobs 4]
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export HF_HUB_DISABLE_XET=1 HF_HUB_ENABLE_HF_TRANSFER=0
TAG=d; MODEL=""; DS="nq_w18 popqa_w18"; SEEDS=100; JOBS=4
while [[ $# -gt 0 ]]; do case "$1" in
  --tag) TAG="$2"; shift;; --model) MODEL="$2"; shift;; --datasets) DS="$2"; shift;;
  --seeds) SEEDS="$2"; shift;; --jobs) JOBS="$2"; shift;; esac; shift; done
mkdir -p logs
P=experiments/pipeline; A=experiments/analysis
V=$(for d in $DS; do echo -n "${d}__${TAG} "; done)
step () { echo; echo "=== $(date '+%F %T')  $1"; }
have () { [[ -f "work/$1/$2" ]]; }
missing () { local f="$1"; shift; for d in "$@"; do have "$d" "$f" || echo -n "$d "; done; }
run () {  # up to three attempts per step: finished sub-steps are kept, so a retry resumes where it stopped
  local log="$1"; shift
  for attempt in 1 2 3; do
    echo "+ $* (attempt $attempt)"
    if "$@" 2>&1 | tee "logs/$log.log"; then return 0; fi
    echo "step failed, retrying in 60 s"; sleep 60
  done
  echo "step failed three times, see logs/$log.log"; exit 1
}
fetch () {  # download a model into the HF cache with retries, before any GPU work starts
  python - "$1" <<'PY'
import sys, time
from huggingface_hub import snapshot_download
name = sys.argv[1]
for attempt in range(1, 21):
    try:
        p = snapshot_download(name, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja", "*.py", "*.model"])
        print(f"model {name} in cache: {p}")
        break
    except Exception as e:  # noqa: BLE001
        print(f"download attempt {attempt} failed: {type(e).__name__}: {str(e)[:200]}")
        time.sleep(min(60 * attempt, 600))
else:
    sys.exit(f"could not download {name}")
PY
}

step "generator view ${TAG}"
run view_$TAG python $P/generator_view.py --tag "$TAG" --datasets $DS ${MODEL:+--model "$MODEL"}

step "model weights"
GEN_MODEL=$(python -c "import json; print(json.load(open('work/${DS%% *}__${TAG}/gen.json'))['model'])")
LARGE_MODEL=$(python -c "import yaml; print(yaml.safe_load(open('configs/default.yaml'))['judges']['large']['model'])")
fetch "$GEN_MODEL"
fetch "$LARGE_MODEL"

step "generation (greedy + 5 samples)"
need=$(missing generation.parquet $V)
[[ -n "$need" ]] && run gen_$TAG python $P/generate.py --datasets $need --gpu-mem 0.80

step "NLI and semantic entropy"
need=$(missing verify.parquet $V)
[[ -n "$need" ]] && run verify_$TAG python $P/verify.py --datasets $need

step "judges: the generator itself, then Qwen2.5-32B"
need=$(missing judge_self.parquet $V)
[[ -n "$need" ]] && run judge_self_$TAG python $P/judge.py --judge self --gpu-mem 0.80 --datasets $need
need=$(missing judge_large.parquet $V)
[[ -n "$need" ]] && run judge_large_$TAG python $P/judge.py --judge large --datasets $need

step "signal tables"
run signals_$TAG python $P/build_signals.py --datasets $V

step "certification, $SEEDS seeds, $JOBS jobs"
f=$(mktemp)
for d in $V; do for j in self large; do
  echo "python $A/certify.py --datasets $d --judge $j --seeds $SEEDS > logs/certify_${d}_${j}.log 2>&1"
done; done > "$f"
xargs -P "$JOBS" -I{} sh -c '{}' < "$f"; rm -f "$f"

step "comparison with the main runs"
python $A/summarize.py --out results/posthoc > /dev/null
python $A/perseed.py --out results/posthoc > /dev/null
python $A/compare_generators.py --tag "$TAG" --datasets $DS | tee logs/compare_$TAG.log
echo "done: results/posthoc/compare_${TAG}.csv"
