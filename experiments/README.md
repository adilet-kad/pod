# Experiments

Everything here reads `configs/default.yaml`, writes signals to `work/<dataset>/` and results to `results/`.
Run the scripts from the repository root, inside the container (`bash docker/run.sh`).

## Entry points

| Script | Hardware | What it does |
|---|---|---|
| `run_signals.sh` | GPU | Data, retrieval, generation, NLI and both judges for every dataset. Output: `work/<ds>/signals.parquet`. |
| `run_paper.sh` | CPU | Certification and every analysis of the paper. Output: `results/`. |
| `smoke_test.sh` | CPU | End-to-end check with synthetic LLM outputs (`configs/smoke.yaml`). |
| `run_generator.sh --tag d` | GPU + CPU | The same pipeline with another generator, kept out of the main aggregates. |
| `run_posthoc_jung.sh` | CPU + GPU | Judge cascade of Jung et al. (2025) as a baseline. |
| `run_posthoc_camera.sh` | CPU + GPU | Label-free Table 1 and measured end-to-end latency. |

## `pipeline/`: one script per signal

`prepare_data.py` and `prepare_wiki18.py` sample the queries and build the passage pools. `retrieve.py`,
`retrieve_wiki18.py` and `index_wiki18.py` produce the retrieval lists and stage-0 features. `generate.py` writes the
answers and token features, `verify.py` the NLI features and semantic entropy, `judge.py` the judge probabilities,
`rerank.py` optional reranker features. `build_signals.py` joins them into `signals.parquet` and `costs.json`.
`generator_view.py` creates the dataset view of a second generator (`<ds>__b`, `<ds>__c`, `<ds>__d`).

## `analysis/`: one script per experiment

| Script | Paper |
|---|---|
| `design.py` | Path design, chosen on the development datasets only |
| `certify.py` | RQ1 and RQ2: PoD and every baseline over risk targets and budgets, 100 splits |
| `raw_judge.py` | Always-judge on the raw judge score, without a fitted scorer |
| `labels.py` | RQ3: certified coverage against calibration labels |
| `shift.py`, `graded_shift.py`, `shift_guard.py`, `weighted_ltt.py` | RQ4: query shift, its detection and recalibration |
| `router.py` | Learned router as an alternative controller |
| `audit.py` | Agreement of the automatic correctness labels with a manual audit |
| `compare_generators.py` | Post-hoc generators against the main runs |
| `summarize.py`, `perseed.py` | Tables and per-seed files in `results/` |

## `posthoc/`: checks added after submission

These read the logged signals and the frozen results and write only to `results/posthoc/`, so the paper results
cannot change.

| Script | What it does | Output |
|---|---|---|
| `jung_cascade.py`, `simulated_annotators.py`, `summarize_jung.py` | Two-judge cascade of Jung et al. (2025), with their calibration and with the two-risk test of this repository | `results/posthoc/jung_cascade/` |
| `labelfree_table1.py`, `summarize_labelfree.py` | Table 1 with judge soft scores in place of tune labels. The gold mode must reproduce `results/<tag>`, and each log prints the largest difference. | `results/posthoc/camera_ready/labelfree_table1.csv` |
| `e2e_latency.py` | Runs the policy certified at B = 0.5 on a stream of test queries, each stage only on the queries sent to it, and times it against always-judge. Prefix caching is off so that repeated passes are comparable. | `results/posthoc/camera_ready/e2e_latency.csv` |

Methods in the cascade output are `pod`, `cascade_published_*` (their Algorithm 2, risk only) and
`cascade_budgeted_*` (the same cascade certified at budget B). The suffix is the confidence, `raw` for the judge's
P(yes), `fit` for a logistic scorer on the free features and the judge's logit, `sa` for Simulated Annotators.
A rerun of either post-hoc script resumes where it stopped. `SKIP_GPU=1` runs the CPU part alone.
