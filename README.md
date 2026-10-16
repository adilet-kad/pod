# PoD: Pay Only for Doubt

Code for *Pay Only for Doubt: Efficient Risk Guarantees for Selective Retrieval-Augmented Generation* (WSDM 2027).

PoD answers a RAG query only when a cascade of checks (retrieval features, answer tokens, NLI, LLM judge) is confident enough, and buys the next check only when it can change the decision. Split Learn-then-Test certifies, with probability at least 1 - δ, that the error rate among answered queries is at most ε and that the mean verification cost stays within a budget.

## Install

```bash
pip install -e .            # library: numpy, scipy, scikit-learn, pandas
pip install -e ".[rag]"     # plus the retrieval and LLM pipeline used in the paper (vLLM from the Docker image)
```

## Use

You need, for each query, the features available after each of the four stages, a correctness label for labelled queries, a refusal flag, and the mean cost of each step.

```python
from pod import PoD

costs = {"c0": 1.0, "c_gen": 140.0, "c1": 0.05, "c2": 50.0, "c3": 620.0}  # retrieval, generation, tokens, NLI, judge
pod = PoD(costs).fit(features_train, y_train, refusal_train)
cert = pod.certify(
    tune=(features_tune, y_tune, refusal_tune),
    calibration=(features_cal, y_cal, refusal_cal),
    eps=0.2,
    budget=0.5,
    delta=0.1,
)  # budget: share of the always-judge cost
answer, stop_stage, cost = pod.route(features_new, refusal_new)
```

`features_*` is a list of four arrays `(n, d_k)`, one per stage, and the three labelled sets must be disjoint. A query's decision depends only on the stages up to its `stop_stage`, so in deployment later stages need not be computed for it. If nothing can be certified, `cert.certified` is false and `route` abstains on every query. A runnable example is in `examples/quickstart.py`.

The lower-level pieces are importable on their own: `pod.certify` (p-values, path construction, fixed-sequence testing), `pod.policies` (cascade policies), `pod.forecast` (Beta option value), `pod.ppi` (label-efficient tests).

## Reproduce the paper

The experiments ran on one DGX Spark inside the NVIDIA vLLM container.

```bash
bash docker/build.sh && bash docker/run.sh     # inside the container:
bash experiments/run_signals.sh                # GPU: datasets, retrieval, generation, NLI, judges -> work/
bash experiments/run_paper.sh                  # CPU: certification and every analysis -> results/
bash experiments/smoke_test.sh                 # CPU-only end-to-end check with synthetic LLM outputs
```

`configs/default.yaml` holds every setting. `results/SUMMARY.md`, `results/settings.csv`, `results/validity_cells.csv`, `results/labels.csv` and `results/perseed.csv` contain the numbers behind the tables and figures. Run `pytest` for the unit tests.

## Layout

```
pod/                  library: certification, cascade policies, forecasts, scorers, PoD class
pod/rag/              RAG harness: paths and config, answer labels, retrieval features, NLI, vLLM, BM25, replay
experiments/pipeline  one script per signal-collection step
experiments/analysis  one script per experiment or table
configs/              default.yaml (paper), smoke.yaml (CPU check)
docker/               container build and launch
tests/                validity and structure tests
```
