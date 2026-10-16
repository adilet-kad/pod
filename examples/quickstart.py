"""Certify a four-stage verification cascade on synthetic data and route new queries."""

import numpy as np

from pod import PoD

rng = np.random.default_rng(0)


def queries(n):
    """Stand-in for logged RAG signals: one feature block per stage, correctness labels, refusals."""
    z = rng.normal(size=n)
    y = (rng.random(n) < 1 / (1 + np.exp(-2 * z))).astype(int)
    stage_features = [z[:, None] + rng.normal(0, s, (n, 1)) for s in (2.0, 1.2, 0.9, 0.4)]
    refusal = (rng.random(n) < 0.05).astype(int)
    return stage_features, y, refusal


# mean cost per query of each step (here in ms): retrieval features, generation, token features, NLI, judge
costs = {"c0": 1.0, "c_gen": 140.0, "c1": 0.05, "c2": 50.0, "c3": 620.0}

pod = PoD(costs).fit(*queries(600))  # labelled scorer-train queries
cert = pod.certify(tune=queries(450), calibration=queries(900), eps=0.2, budget=0.5, delta=0.1)
print("certified rule:", cert.params, "| calibration coverage:", round(cert.calibration["coverage"], 3))

features, y, refusal = queries(10_000)
answer, stop_stage, cost = pod.route(features, refusal)
print(
    f"coverage {answer.mean():.3f}  risk {1 - y[answer].mean():.3f}  "
    f"cost {cost.mean() / sum(costs.values()):.2f} of always-judge  judge calls {np.mean(stop_stage == 3):.2f}"
)
