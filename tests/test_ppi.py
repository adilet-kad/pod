"""Validity of the prediction-powered risk test with good, biased and useless predictors of the error."""

from __future__ import annotations

import numpy as np
import pytest

from pod.certify import build_path, sequential_test
from pod.ppi import ppi_lambda, risk_pass_binom, risk_pass_ppi


def sig(z):
    return 1 / (1 + np.exp(-z))


def draw(rng, n, kind):
    x = rng.random(n)
    q = sig(5 * (x - 0.45))
    y = (rng.random(n) < q).astype(int)
    if kind == "good":
        eh = np.clip(1 - q + rng.normal(0, 0.1, n), 0, 1)
    elif kind == "biased":
        eh = 0.3 * np.clip(1 - q + rng.normal(0, 0.1, n), 0, 1)
    else:
        eh = rng.random(n)
    return x, y, eh


def run(kind, trials=400, eps=0.15, delta=0.1, n_tune=300, n_lab=200, n_unl=3000, seed=0):
    rng = np.random.default_rng(seed)
    u_grid = np.linspace(0.2, 0.9, 36)
    xb, yb, _ = draw(rng, 2_000_000, "good")
    Ab = xb[:, None] >= u_grid[None, :]
    true_risk = (Ab & (yb[:, None] == 0)).sum(0) / Ab.sum(0)
    bad = true_risk > eps
    res = {"binom": [0, 0, []], "ppi": [0, 0, []]}
    for _ in range(trials):
        xt, yt, et = draw(rng, n_tune, kind)
        xl, yl, el = draw(rng, n_lab, kind)
        xu, _, eu = draw(rng, n_unl, kind)
        At, Al = xt[:, None] >= u_grid, xl[:, None] >= u_grid
        Ap = np.vstack([xu[:, None] >= u_grid, Al])
        ep = np.concatenate([eu, el])
        ct = np.ones_like(At, dtype=float)
        path, _ = build_path(At, yt, ct, eps, np.inf, 1.0, delta, u=u_grid, n_cal=n_lab)
        lam = ppi_lambda(At, yt, et, n_lab, len(ep))
        fns = {
            "binom": lambda idx: risk_pass_binom(Al[:, idx], yl, eps, delta),
            "ppi": lambda idx: risk_pass_ppi(Al[:, idx], yl, el, Ap[:, idx], ep, eps, delta, lam[idx]),
        }
        for name, fn in fns.items():
            cert = sequential_test(path, fn, delta)
            if not cert:
                res[name][1] += 1
                res[name][2].append(0.0)
                continue
            sel = cert[int(np.argmax(Ap[:, cert].mean(0)))]
            res[name][0] += int(bad[sel])
            res[name][2].append(Ab[:, sel].mean())
    se = np.sqrt(delta * (1 - delta) / trials)
    for name, (v, none, cov) in res.items():
        assert v / trials <= delta + 2 * se, f"{kind}/{name}: violation rate {v / trials:.3f} > delta = {delta}"


@pytest.mark.parametrize("seed,kind", list(enumerate(["good", "biased", "useless"])))
def test_ppi_validity(seed, kind):
    run(kind, seed=seed)
