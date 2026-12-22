#!/usr/bin/env bash
# Post-hoc checks requested in review. Scripts are in experiments/posthoc/ and outputs in
# results/posthoc/camera_ready/. Run inside the container (bash docker/run.sh) from the repository root:
#
#   bash experiments/run_posthoc_camera.sh
#
# One model is loaded at a time.
#   1. CPU, in the background, about 1 h: Table 1 with the label-free tune stage, 22 settings, 100 splits.
#   2. GPU, generator (0.30 of memory), about 15 min: generation stage of the end-to-end latency run.
#   3. GPU, NLI model, about 10 min: NLI stage.
#   4. GPU, 32B judge (0.65 of memory), about 1 h: judge stage. It starts only after step 1 has finished.
#   5. Report and summary.
# A rerun resumes: finished settings and finished stages are skipped.
#
# Knobs: E2E_DATASETS, E2E_N (512), E2E_REPEATS (2), JUDGE_MIN (120), JOBS (8), SEEDS (100), SKIP_GPU=1, SKIP_CPU=1.
set -euo pipefail
cd "$(dirname "$0")/.."
command -v python >/dev/null || { echo "python not found: start the container first (bash docker/run.sh), then run this script inside it"; exit 1; }
export PYTHONUNBUFFERED=1 PYTHONPATH=. PYTHONWARNINGS=ignore OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
OUT=results/posthoc/camera_ready
mkdir -p "$OUT/logs"
E2E_DATASETS=${E2E_DATASETS:-"hotpotqa squad2"}
E2E_N=${E2E_N:-512}
E2E_REPEATS=${E2E_REPEATS:-2}
JUDGE_MIN=${JUDGE_MIN:-120}
JOBS=${JOBS:-8}
SEEDS=${SEEDS:-100}
LARGE="hotpotqa hotpotqa__b nq_w18 nq_w18__b popqa popqa__b popqa_w18 popqa_w18__b squad2 squad2__b"
SELF="$LARGE nq_w18__c popqa_w18__c"
step () { echo; echo "=== $(date '+%F %T')  $1"; }

CPU_PID=""
if [[ -z "${SKIP_CPU:-}" ]]; then
  step "1. label-free Table 1, $SEEDS splits, $JOBS settings in parallel (background, logs in $OUT/logs)"
  TODO=""
  for d in $LARGE; do [[ -f "$OUT/labelfree_${d}_large.csv" ]] || TODO="$TODO $d:large"; done
  for d in $SELF;  do [[ -f "$OUT/labelfree_${d}_self.csv"  ]] || TODO="$TODO $d:self";  done
  echo "to run:${TODO:- nothing, all 22 are done}"
  ( [[ -z "$TODO" ]] || printf '%s\n' $TODO | xargs -P "$JOBS" -I{} sh -c \
      'x={}; d=${x%%:*}; r=${x##*:}; python experiments/posthoc/labelfree_table1.py --datasets $d --regime $r --seeds '"$SEEDS"' > '"$OUT"'/logs/labelfree_${d}_${r}.log 2>&1' ) &
  CPU_PID=$!
fi

E2E="python experiments/posthoc/e2e_latency.py --datasets $E2E_DATASETS --n $E2E_N --repeats $E2E_REPEATS"
if [[ -z "${SKIP_GPU:-}" ]]; then
  step "2. end-to-end latency, generation stage: $E2E_DATASETS (log: $OUT/logs/e2e_gen.log)"
  $E2E --stage gen > "$OUT/logs/e2e_gen.log" 2>&1 || echo "the generation stage failed, see $OUT/logs/e2e_gen.log"
  grep -E "^\[" "$OUT/logs/e2e_gen.log" || true
  step "3. end-to-end latency, NLI stage (log: $OUT/logs/e2e_nli.log)"
  $E2E --stage nli > "$OUT/logs/e2e_nli.log" 2>&1 || echo "the NLI stage failed, see $OUT/logs/e2e_nli.log"
  grep -E "^\[" "$OUT/logs/e2e_nli.log" || true
fi

if [[ -n "$CPU_PID" ]]; then
  wait "$CPU_PID" || echo "a replay job failed, see $OUT/logs/labelfree_*.log"
  python experiments/posthoc/summarize_labelfree.py > "$OUT/summary_labelfree.txt" 2>&1 || true
  echo "label-free replay done: $OUT/summary_labelfree.txt"
fi

if [[ -z "${SKIP_GPU:-}" ]]; then
  step "4. end-to-end latency, 32B judge stage, budget $JUDGE_MIN min (log: $OUT/logs/e2e_judge.log)"
  $E2E --stage judge --time-budget-min "$JUDGE_MIN" > "$OUT/logs/e2e_judge.log" 2>&1 \
    || echo "the judge stage failed, see $OUT/logs/e2e_judge.log"
  grep -E "^\[" "$OUT/logs/e2e_judge.log" || true
  step "5. latency report"
  $E2E --stage report | tee "$OUT/summary_latency.txt"
fi

step "summary"
python experiments/posthoc/summarize_labelfree.py | tee "$OUT/summary_labelfree.txt"
