"""Validity of split LTT with fixed-sequence testing on a synthetic problem with known risk and cost."""

from __future__ import annotations

import numpy as np

from pod.certify import fixed_sequence_certify


def simulate(rng, n):
    x = rng.random(n)
    y = (rng.random(n) < 1 / (1 + np.exp(-5 * (x - 0.45)))).astype(int)
    return x, y


def policies(x, u_grid):
    A = x[:, None] >= u_grid[None, :]
    cost = 1.0 + 2.0 * (x[:, None] >= u_grid[None, :] - 0.05)
    return A, cost


def check(trials=1000, delta=0.1, eps=0.15, B=2.0, n_tune=200, n_cal=600, seed=0):
    rng = np.random.default_rng(seed)
    u_grid = np.linspace(0.2, 0.9, 36)
    x, y = simulate(rng, 2_000_000)
    A, cost = policies(x, u_grid)
    true_risk = (A & (y[:, None] == 0)).sum(0) / A.sum(0)
    true_cost = cost.mean(0)
    bad = (true_risk > eps) | (true_cost > B)
    viol, none, chosen_cov = 0, 0, []
    for _ in range(trials):
        xt, yt = simulate(rng, n_tune)
        xc, yc = simulate(rng, n_cal)
        At, Ct = policies(xt, u_grid)
        Ac, Cc = policies(xc, u_grid)
        r = fixed_sequence_certify(At, yt, Ct, Ac, yc, Cc, eps, B, 3.0, delta, u=u_grid)
        if r["selected"] is None:
            none += 1
            continue
        viol += int(bad[r["selected"]])
        chosen_cov.append(A[:, r["selected"]].mean())
    rate = viol / trials
    se = np.sqrt(delta * (1 - delta) / trials)
    assert rate <= delta + 2 * se, f"violation rate {rate:.3f} > delta = {delta}"
    assert none < trials and np.mean(chosen_cov) > 0


def test_risk_and_cost():
    check(eps=0.15, B=2.0, seed=0)


def test_risk_and_tight_cost():
    check(eps=0.25, B=2.4, seed=1)
