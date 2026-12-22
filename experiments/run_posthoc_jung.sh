#!/usr/bin/env bash
# Post-hoc comparison with the judge cascade of Jung et al. (2025). Scripts are in experiments/posthoc/ and
# outputs in results/posthoc/jung_cascade/. Run inside the container (bash docker/run.sh) from the repository root:
#
#   bash experiments/run_posthoc_jung.sh
#
# One model is loaded at a time, and the whole run stays below about 85% of the 128 GB.
#   1. CPU, in the background, about 20 min: 100 random splits of the cascade replay on the ten settings.
#   2. GPU, 7B judge (0.30 of memory), about 45 min: Simulated Annotators confidence on SA_DATASETS.
#   3. GPU, 32B judge (0.65 of memory), LARGE_MIN minutes: the same for the 32B judge. It starts only after
#      step 1 has finished. With the default budget it completes one annotator per dataset.
#   4. CPU, about 10 min: the replay again with those confidences, then a summary.
# A rerun resumes: finished replays and finished annotator passes are skipped.
#
# Knobs: SA_DATASETS, ANNOTATORS, SHOTS, SELF_MIN (default 45), LARGE_MIN (default 115), JOBS, SKIP_GPU=1.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1 PYTHONPATH=. PYTHONWARNINGS=ignore OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
OUT=results/posthoc/jung_cascade
mkdir -p "$OUT/logs"
SA_DATASETS=${SA_DATASETS:-"hotpotqa squad2"}
ANNOTATORS=${ANNOTATORS:-2}
SHOTS=${SHOTS:-3}
SELF_MIN=${SELF_MIN:-45}
LARGE_MIN=${LARGE_MIN:-115}
JOBS=${JOBS:-10}
ALL="hotpotqa hotpotqa__b nq_w18 nq_w18__b popqa popqa__b popqa_w18 popqa_w18__b squad2 squad2__b"
step () { echo; echo "=== $(date '+%F %T')  $1"; }

step "1. cascade replay, 100 splits, $JOBS settings in parallel (background, logs in $OUT/logs)"
TODO=""
for d in $ALL; do [[ -f "$OUT/cascade_$d.csv" ]] || TODO="$TODO $d"; done
echo "to run:${TODO:- nothing, all ten are done}"
( [[ -z "$TODO" ]] || printf '%s\n' $TODO | xargs -P "$JOBS" -I{} sh -c \
    "python experiments/posthoc/jung_cascade.py --seeds 100 --datasets {} --out-suffix _{} > $OUT/logs/replay_{}.log 2>&1" ) &
CPU_PID=$!

if [[ -z "${SKIP_GPU:-}" ]]; then
  SA="python experiments/posthoc/simulated_annotators.py --datasets $SA_DATASETS --annotators $ANNOTATORS --shots $SHOTS"
  step "2. simulated annotators, 7B judge: $SA_DATASETS (log: $OUT/logs/sa_self.log)"
  $SA --judge self --gpu-mem 0.30 --time-budget-min "$SELF_MIN" > "$OUT/logs/sa_self.log" 2>&1 \
    || echo "the 7B pass failed, see $OUT/logs/sa_self.log"
  grep -E "^\[|skipped" "$OUT/logs/sa_self.log" || true
fi

wait "$CPU_PID" || echo "a replay job failed, see $OUT/logs/replay_*.log"
python experiments/posthoc/summarize_jung.py > "$OUT/summary.txt" 2>&1 || true
echo "replay done: $OUT/jung_cascade.csv is ready (first table in $OUT/summary.txt)"

if [[ -z "${SKIP_GPU:-}" ]]; then
  step "3. simulated annotators, 32B judge, budget $LARGE_MIN min (log: $OUT/logs/sa_large.log)"
  $SA --judge large --gpu-mem 0.65 --time-budget-min "$LARGE_MIN" > "$OUT/logs/sa_large.log" 2>&1 \
    || echo "the 32B pass failed, see $OUT/logs/sa_large.log"
  grep -E "^\[|skipped" "$OUT/logs/sa_large.log" || true

  step "4. replay with the simulated-annotator confidences"
  printf '%s\n' $SA_DATASETS | xargs -P "$JOBS" -I{} sh -c \
    "python experiments/posthoc/jung_cascade.py --seeds 100 --sa --datasets {} --out-suffix _{} > $OUT/logs/replay_sa_{}.log 2>&1" || true
fi

step "summary"
python experiments/posthoc/summarize_jung.py | tee "$OUT/summary.txt"
