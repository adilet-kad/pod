"""Structural checks of the verifier-menu controller: k_max is respected, kappa = 0 reproduces the static
rules without paying more, and the menu contains pod_policy and every static rule."""

from __future__ import annotations

import numpy as np

from pod.forecast import beta_hinge
from pod.policies import menu_policy, pod_policy, single_stage_policy


def synthetic():
    rng = np.random.default_rng(0)
    N = 4000
    z = rng.normal(size=N)
    p = {
        0: np.full(N, 0.5),
        1: 1 / (1 + np.exp(-(z + rng.normal(0, 0.8, N)))),
        2: 1 / (1 + np.exp(-(z + rng.normal(0, 0.7, N)))),
        3: 1 / (1 + np.exp(-(z + rng.normal(0, 0.4, N)))),
    }
    refusal = (rng.random(N) < 0.1).astype(int)
    u_grid = np.round(np.arange(0.3, 0.981, 0.04), 4)
    H = {(k, j): beta_hinge(p[k], np.full(N, 8.0), u_grid) for k, j in [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]}
    c = {"c0": 0.1, "c_gen": 140.0, "c1": 0.05, "c2": 50.0, "c3": 620.0}
    kappa = np.array([0.0, 1e-4, 1e-3])
    return p, refusal, u_grid, H, c, kappa


def test_menu_policy():
    p, refusal, u_grid, H, c, kappa = synthetic()
    A, cost, judged, params = menu_policy(p, refusal, H, c, u_grid, kappa)
    km = np.array([q.get("kmax", -1) for q in params])
    st = np.array([q.get("static", -1) for q in params])
    c_nli = c["c0"] + c["c_gen"] + c["c1"] + c["c2"]
    assert not judged[:, (km >= 0) & (km < 3)].any(), "judge bought outside the k_max = 3 menu"
    assert (cost[:, km == 1] < c_nli - 1e-9).all(), "NLI bought with k_max = 1"

    A3, cost3, judged3, _ = pod_policy(p, refusal, H, c, u_grid, kappa)
    assert np.array_equal(A[:, km == 3], A3) and np.allclose(cost[:, km == 3], cost3), "k_max = 3 block != pod_policy"

    for k in (1, 2, 3):
        As, cs, _, _ = single_stage_policy(p[k], refusal, k, c, u_grid)
        blk = (km == k) & (np.array([q.get("kappa", -1.0) for q in params]) == 0.0)
        agree = (A[:, blk] == As).mean()
        assert agree > 0.995, f"kappa=0, k_max={k} differs from static stage-{k} rule ({agree:.4f})"
        assert (cost[:, blk] <= cs + 1e-9).all(), f"menu with kappa=0, k_max={k} pays more than the static rule"
    for k in (0, 1, 2, 3):
        As, cs, _, _ = single_stage_policy(p[k], refusal, k, c, u_grid, needs_answer=k >= 1)
        assert np.array_equal(A[:, st == k], As) and np.allclose(cost[:, st == k], cs), f"static rule {k} not contained"
