#!/usr/bin/env bash
# End-to-end CPU check of every pipeline and analysis step with synthetic LLM outputs (numbers are meaningless).
#   bash experiments/smoke_test.sh            # writes into smoke_run/
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1 POD_CONFIG=configs/smoke.yaml POD_ROOT=${POD_ROOT:-$PWD/smoke_run}
mkdir -p "$POD_ROOT"
P=experiments/pipeline
A=experiments/analysis
W="nq_w18 popqa_w18"
q () { echo "+ $*"; "$@" > "$POD_ROOT/last.log" 2>&1 || { cat "$POD_ROOT/last.log"; exit 1; }; }

q python $P/prepare_data.py --datasets squad2
q python $P/retrieve.py --datasets squad2 --dense tfidf
q python $P/prepare_wiki18.py --mock
q python $P/index_wiki18.py --mock
q python $P/retrieve_wiki18.py --mock --datasets $W
q python $P/rerank.py --mock --datasets squad2 $W
q python $P/generator_view.py --tag c --datasets nq_w18
for d in squad2 $W nq_w18__c; do
  q python $P/generate.py --mock --datasets $d
  q python $P/verify.py --mock --datasets $d
  q python $P/judge.py --mock --judge self --datasets $d
done
for d in squad2 $W; do q python $P/judge.py --mock --judge large --datasets $d; done
q python $P/semantic_entropy.py --mock --datasets $W
q python $P/build_signals.py --datasets squad2 $W nq_w18__c

q python $A/design.py --datasets squad2 --judges large --seeds 2
q python $A/design.py --choose
for d in squad2 $W; do for j in large self; do q python $A/certify.py --datasets $d --judge $j --seeds 3; done; done
q python $A/certify.py --datasets nq_w18__c --judge self --seeds 3
q python $A/certify.py --datasets nq_w18 --judge large --seeds 3 --rerank ce
q python $A/certify.py --datasets nq_w18 --judge large --seeds 3 --delta 0.05 --suffix _d0.05 --methods pod_menu always_judge
q python $A/certify.py --datasets nq_w18 --judge large --seeds 3 --raw-judge --methods always_judge
q python $A/labels.py --datasets nq_w18 --judge large --seeds 2
q python $A/router.py --datasets nq_w18 --judge large --seeds 1
q python $A/shift.py --pairs nq_w18:popqa_w18 --seeds 1 --n-labels 100 300
q python $A/graded_shift.py --datasets nq_w18 --seeds 1
q python $A/shift_guard.py --pairs nq_w18:popqa_w18 --seeds 1
q python $A/weighted_ltt.py --graded nq_w18 --seeds 1
q python $A/summarize.py
q python $A/perseed.py
q python $A/raw_judge.py
q python $A/audit.py export --datasets nq_w18
q python $A/audit.py score
echo "smoke test passed: $POD_ROOT/results/SUMMARY.md"
