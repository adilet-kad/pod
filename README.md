# PoD: Pay Only for Doubt

Code for [*Pay Only for Doubt: Efficient Risk Guarantees for Selective Retrieval-Augmented Generation*](https://doi.org/10.1145/3862322.3877562) (**WSDM '27**).

PoD answers a RAG query only when a cascade of checks (retrieval features, answer tokens, NLI, LLM judge) is confident enough, and buys the next check only when it can change the decision. Split Learn-then-Test certifies, with probability at least 1 - δ, that the selective risk (the fraction of answered queries that are wrong) is at most ε and that the mean verification cost stays within a budget.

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
)  # budget: fraction of the always-judge cost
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
bash experiments/run_generator.sh --tag d      # post-hoc check with another generator (configs: generator_d)
bash experiments/run_posthoc_jung.sh           # post-hoc: judge cascade of Jung et al. (2025) as a baseline
bash experiments/run_posthoc_camera.sh         # post-hoc: label-free Table 1 and measured end-to-end latency
```

Compute: on one DGX Spark (128 GB unified memory) the GPU stage takes roughly 30 to 40 hours in total, dominated by the 32B judge over 14 dataset and generator combinations (about 1 hour per combination), the 7B/8B generations (about 20 to 40 minutes each) and embedding the 21M wiki-18 passages for the dense index (several hours, once). `run_paper.sh` is CPU only and took 2 h 45 min with 10 parallel jobs (certification 84 min, sensitivity 28 min, labels and shift 51 min). Every step is skipped on re-run if its output exists, so a partial run can be resumed, and a re-run of `run_paper.sh` on the stored signals reproduces `results/settings.csv` exactly. The post-hoc `--tag d` run (Qwen3-32B on NQ and PopQA) took about 5.5 hours end to end.

`configs/default.yaml` holds every setting. `run_paper.sh` writes the numbers behind the tables and figures to `results/SUMMARY.md`, `results/settings.csv`, `results/validity_cells.csv`, `results/labels.csv` and `results/perseed.csv`. Run `pytest` for the unit tests. The post-hoc checks are described in `experiments/README.md` and write to `results/posthoc/`.

## Layout

```
pod/                  library: certification, cascade policies, forecasts, scorers, PoD class
pod/rag/              RAG harness: paths and config, answer labels, retrieval features, NLI, vLLM, BM25, replay
experiments/pipeline  one script per signal-collection step
experiments/analysis  one script per experiment or table
experiments/posthoc   checks added after submission (judge-cascade baseline, label-free tuning, latency)
examples/             quickstart on synthetic data
configs/              default.yaml (paper), smoke.yaml (CPU check)
docker/               container build and launch
tests/                validity and structure tests
```

## Citation

```bibtex
@inproceedings{kadyrov2027pod,
  author    = {Kadyrov, Adilet and Nafikova, Sofi and Son, JunYoung},
  title     = {Pay Only for Doubt: Efficient Risk Guarantees for Selective Retrieval-Augmented Generation},
  booktitle = {Proceedings of the Twentieth ACM International Conference on Web Search and Data Mining (WSDM '27)},
  year      = {2027},
  address   = {Hong Kong},
  publisher = {Association for Computing Machinery},
  doi       = {10.1145/3862322.3877562}
}
```

## License

Apache License 2.0, see `LICENSE`.
