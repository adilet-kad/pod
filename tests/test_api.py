"""End-to-end use of the PoD class on synthetic stage features."""

from __future__ import annotations

import numpy as np

from pod import PoD

COSTS = {"c0": 1.0, "c_gen": 140.0, "c1": 0.05, "c2": 50.0, "c3": 620.0}


def draw(rng, n):
    z = rng.normal(size=n)
    y = (rng.random(n) < 1 / (1 + np.exp(-2 * z))).astype(int)
    feats = [z[:, None] + rng.normal(0, s, (n, 1)) for s in (2.0, 1.2, 0.9, 0.4)]
    refusal = (rng.random(n) < 0.05).astype(int)
    return feats, y, refusal


def test_fit_certify_route():
    rng = np.random.default_rng(0)
    pod = PoD(COSTS).fit(*draw(rng, 600))
    cert = pod.certify(draw(rng, 450), draw(rng, 900), eps=0.2, budget=0.5, delta=0.1)
    assert cert.certified and cert.n_certified > 0

    feats, y, refusal = draw(rng, 20000)
    answer, stage, cost = pod.route(feats, refusal)
    assert answer.mean() > 0.1
    assert not answer[refusal == 1].any()
    assert (stage >= 0).all() and (stage <= 3).all()
    assert cost.mean() <= 0.5 * sum(COSTS.values())
    assert 1 - y[answer].mean() <= 0.2 + 0.02

    A, C, _, params = pod.candidates(feats, refusal)
    col = params.index(cert.params)
    assert np.array_equal(A[:, col], answer) and np.allclose(C[:, col], cost)


def test_nothing_certified_abstains():
    rng = np.random.default_rng(1)
    pod = PoD(COSTS).fit(*draw(rng, 600))
    cert = pod.certify(draw(rng, 100), draw(rng, 100), eps=0.001)
    assert not cert.certified
    answer, _, cost = pod.route(*draw(rng, 50)[::2])
    assert not answer.any() and np.allclose(cost, COSTS["c0"])
