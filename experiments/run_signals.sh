#!/usr/bin/env bash
# GPU pipeline: datasets, retrieval, generation, NLI, semantic entropy and judges -> work/<ds>/signals.parquet.
# Finished steps are skipped on re-run.
#   bash experiments/run_signals.sh
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1
mkdir -p logs
P=experiments/pipeline
step () { echo; echo "=== $(date '+%F %T')  $1"; }
have () { [[ -f "work/$1/$2" ]]; }
missing () { local f="$1"; shift; for d in "$@"; do have "$d" "$f" || echo -n "$d "; done; }
run () { local log="$1"; shift; echo "+ $*"; "$@" 2>&1 | tee "logs/$log.log"; }

OWN="squad2 hotpotqa popqa"
W18="nq_w18 popqa_w18"
BASE="$OWN $W18"
VB=$(for d in $BASE; do echo -n "${d}__b "; done)
VC="nq_w18__c popqa_w18__c hotpotqa__c squad2__c"

step "datasets with their own passage pools"
need=$(missing retrieval.parquet $OWN)
[[ -n "$need" ]] && { run prepare python $P/prepare_data.py --datasets $need; run retrieve python $P/retrieve.py --datasets $need; }

step "wiki-18 corpus, indexes and retrieval"
[[ -f work/_wiki18/corpus_done.json ]] || run prepare_wiki18 python $P/prepare_wiki18.py
run index_wiki18 python $P/index_wiki18.py
need=$(missing retrieval.parquet $W18)
[[ -n "$need" ]] && run retrieve_wiki18 python $P/retrieve_wiki18.py --datasets $need
need=$(missing rerank_bge.parquet $W18)
[[ -n "$need" ]] && run rerank python $P/rerank.py --models bge --datasets $need

step "generator views (b: second family, c: Qwen2.5-32B)"
python $P/generator_view.py --tag b --datasets $BASE
python $P/generator_view.py --tag c --datasets nq_w18 popqa_w18 hotpotqa squad2

step "generation"
for group in "$BASE" "$VB"; do
  need=$(missing generation.parquet $group)
  [[ -n "$need" ]] && run generate python $P/generate.py --datasets $need
done
need=$(missing generation.parquet $VC)
[[ -n "$need" ]] && run generate_c python $P/generate.py --datasets $need --gpu-mem 0.80

step "NLI and 5-sample semantic entropy"
need=$(missing verify.parquet $BASE $VB $VC)
[[ -n "$need" ]] && run verify python $P/verify.py --datasets $need

step "10-sample semantic entropy (wiki-18)"
for group in "$W18" "nq_w18__b popqa_w18__b"; do
  need=$(missing se10.parquet $group)
  [[ -n "$need" ]] && run semantic_entropy python $P/semantic_entropy.py --datasets $need
done

step "judges"
for group in "$BASE" "$VB"; do
  need=$(missing judge_self.parquet $group)
  [[ -n "$need" ]] && run judge_self python $P/judge.py --judge self --datasets $need
done
need=$(missing judge_self.parquet $VC)
[[ -n "$need" ]] && run judge_self_c python $P/judge.py --judge self --gpu-mem 0.80 --datasets $need
need=$(missing judge_large.parquet $BASE $VB)
[[ -n "$need" ]] && run judge_large python $P/judge.py --judge large --datasets $need

step "signal tables"
run build_signals python $P/build_signals.py --datasets $BASE $VB $VC
