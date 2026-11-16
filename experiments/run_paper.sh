#!/usr/bin/env bash
# CPU analysis behind every number in the paper, from work/<ds>/signals.parquet to results/.
#   bash experiments/run_paper.sh [--jobs 8]
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
JOBS=$(( $(nproc --all) / 2 )); [[ $JOBS -lt 1 ]] && JOBS=1
while [[ $# -gt 0 ]]; do case "$1" in --jobs) JOBS="$2"; shift;; esac; shift; done
mkdir -p logs
A=experiments/analysis
step () { echo; echo "=== $(date '+%F %T')  $1"; }
par () {  # run stdin commands in parallel, one log per job
  local name="$1" i=0 f; f=$(mktemp)
  while IFS= read -r cmd; do i=$((i + 1)); echo "$cmd > logs/${name}_$i.log 2>&1 || echo FAILED: $cmd" >> "$f"; done
  echo "$i jobs, $JOBS in parallel"; xargs -P "$JOBS" -I{} sh -c '{}' < "$f"; rm -f "$f"; }

DEV="squad2 hotpotqa popqa squad2__b hotpotqa__b popqa__b"
ALL="$DEV nq_w18 popqa_w18 nq_w18__b popqa_w18__b"
W18="nq_w18 popqa_w18"
C32="nq_w18__c popqa_w18__c"
STRONG="hotpotqa__c squad2__c"
SUBSET="pod_menu always_judge stage0_only stage1_only cheap_stack se_stack semantic_entropy"

step "unit tests"
python -m pytest -q

step "path design (development datasets only)"
if [[ ! -f results/design_choice.json ]]; then
  for d in $DEV; do for j in large self; do echo "python $A/design.py --datasets $d --judges $j --seeds 20"; done; done | par design
  python $A/design.py --choose
fi

step "certification, 100 seeds"
{ for d in $ALL; do for j in large self; do echo "python $A/certify.py --datasets $d --judge $j"; done; done
  for d in $W18; do for j in large self; do echo "python $A/certify.py --datasets $d --judge $j --rerank bge"; done; done
  for d in $C32; do echo "python $A/certify.py --datasets $d --judge self"; done
  for d in $STRONG; do echo "python $A/certify.py --datasets $d --judge self --eps 0.05 0.10 0.15 0.20 0.25 0.30 0.35"; done
} | par certify

step "sensitivity (delta, calibration size) and raw-judge baseline"
{ for d in $ALL; do
    echo "python $A/certify.py --datasets $d --judge large --seeds 50 --delta 0.05 --suffix _d0.05 --methods $SUBSET"
    for n in 300 600; do
      echo "python $A/certify.py --datasets $d --judge large --seeds 50 --n-cal $n --suffix _ncal$n --methods $SUBSET"
    done
  done
  for d in $ALL; do for j in large self; do echo "python $A/certify.py --datasets $d --judge $j --raw-judge --methods always_judge"; done; done
  for d in $C32; do echo "python $A/certify.py --datasets $d --judge self --raw-judge --methods always_judge"; done
} | par sensitivity

step "calibration labels, router, shift"
{ for d in $ALL; do for j in large self; do echo "python $A/labels.py --datasets $d --judge $j"; done; done
  for d in $C32 $STRONG; do echo "python $A/labels.py --datasets $d --judge self"; done
  for d in $ALL; do echo "python $A/router.py --datasets $d --judge large --seeds 3"; done
  for p in nq_w18:popqa_w18 popqa_w18:nq_w18 nq_w18__b:popqa_w18__b popqa_w18__b:nq_w18__b; do
    echo "python $A/shift.py --pairs $p --judge large --seeds 50"; done
  for d in $W18; do echo "python $A/graded_shift.py --datasets $d --judge large --seeds 50"; done
  for p in popqa_w18:nq_w18 nq_w18:popqa_w18; do
    echo "python $A/shift_guard.py --pairs $p --seeds 50"; echo "python $A/weighted_ltt.py --pairs $p --seeds 50"; done
  for d in $W18; do echo "python $A/shift_guard.py --graded $d --seeds 50"; echo "python $A/weighted_ltt.py --graded $d --seeds 50"; done
} | par labels_shift

step "tables"
MAIN_ONLY='^(hotpotqa|squad2)__c_|__d_'   # post-hoc runs stay out of the main aggregates
python $A/summarize.py --exclude "$MAIN_ONLY" > logs/summarize.log
python $A/perseed.py --exclude "$MAIN_ONLY" > logs/perseed.log
python $A/raw_judge.py > logs/raw_judge.log
python $A/summarize.py --out results/strong_gen > /dev/null
python $A/perseed.py --out results/strong_gen > /dev/null
if compgen -G "results/audit/*_audit.csv" > /dev/null; then python $A/audit.py score > logs/audit.log; fi
echo "done: results/SUMMARY.md"
