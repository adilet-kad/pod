"""Cascade policies replayed on logged stage scores.

Each policy returns (A, cost, judged, params): accept matrix (N, M), per-query cost (N, M),
judge-reached matrix (N, M) and one parameter dict per candidate column.
Stages: 0 retrieval, 1 answer tokens, 2 NLI, 3 judge. Generator refusals abstain at stage 1.
"""

from __future__ import annotations

import numpy as np

from .forecast import hinge


def path_cost(tau: np.ndarray, A: np.ndarray, c: dict) -> np.ndarray:
    """Cost of stopping at stage tau with decision A (vectorised)."""
    gen = (tau >= 1) | A
    cum = np.array([0.0, c["c1"], c["c1"] + c["c2"], c["c1"] + c["c2"] + c["c3"]])
    return c["c0"] + c["c_gen"] * gen + cum[tau]


def pod_policy(p, refusal, H, c, u_grid, kappa_grid, k_max=3):
    """Option-value controller over stages 0..k_max.

    p: stage scores {k: (N,)}; H: hinge forecasts {(k, j): (N, n_u)}.
    Candidates are (u, kappa) pairs, kappa-major.
    """
    N, nu = len(p[0]), len(u_grid)
    U = u_grid[None, :]
    stop = {k: hinge(p[k], u_grid) for k in (1, 2)}
    # cumulative price of reaching stage j from stage k
    price = {
        (0, 1): c["c_gen"] + c["c1"],
        (0, 2): c["c_gen"] + c["c1"] + c["c2"],
        (0, 3): c["c_gen"] + c["c1"] + c["c2"] + c["c3"],
        (1, 2): c["c2"],
        (1, 3): c["c2"] + c["c3"],
        (2, 3): c["c3"],
    }
    A_all, tau_all, params = [], [], []
    ref = refusal.astype(bool)[:, None]
    for kappa in kappa_grid:
        # answering at stage 0 still pays generation
        stop0 = np.maximum(p[0][:, None] - U - kappa * c["c_gen"], 0.0)
        cont0 = np.max(np.stack([H[(0, j)] - kappa * price[(0, j)] for j in (1, 2, 3) if j <= k_max]), axis=0)
        go1 = cont0 > stop0
        ans0 = (~go1) & (stop0 > 0)
        # stage 1
        if k_max >= 2:
            cont1 = np.max(np.stack([H[(1, j)] - kappa * price[(1, j)] for j in (2, 3) if j <= k_max]), axis=0)
            go2 = go1 & (~ref) & (cont1 > stop[1])
        else:
            go2 = np.zeros_like(go1)
        ans1 = go1 & (~ref) & (~go2) & (p[1][:, None] >= U)
        # stage 2
        if k_max >= 3:
            cont2 = H[(2, 3)] - kappa * price[(2, 3)]
            go3 = go2 & (cont2 > stop[2])
        else:
            go3 = np.zeros_like(go2)
        ans2 = go2 & (~go3) & (p[2][:, None] >= U)
        # stage 3
        ans3 = go3 & (p[3][:, None] >= U)
        A = ans0 | ans1 | ans2 | ans3
        tau = np.zeros((N, nu), dtype=np.int8)
        tau[go1] = 1
        tau[go2] = 2
        tau[go3] = 3
        A_all.append(A)
        tau_all.append(tau)
        params += [
            {"u": float(u), "kappa": float(kappa)} | ({} if k_max == 3 else {"kmax": int(k_max)}) for u in u_grid
        ]
    A = np.concatenate(A_all, axis=1)
    tau = np.concatenate(tau_all, axis=1)
    return A, path_cost(tau, A, c), tau == 3, params


def menu_policy(p, refusal, H, c, u_grid, kappa_grid, menus=(1, 2, 3), static=(0, 1, 2, 3)):
    """Union of pod_policy for each k_max in menus and the static rules "stop at stage k".

    The menu entry is a nuisance parameter chosen on tune.
    """
    parts = [pod_policy(p, refusal, H, c, u_grid, kappa_grid, k_max=m) for m in menus]
    labels = [{"kmax": int(m)} for m in menus]
    for k in static:
        parts.append(single_stage_policy(p[k], refusal, k, c, u_grid, needs_answer=k >= 1))
        labels.append({"static": int(k)})
    A = np.concatenate([q[0] for q in parts], axis=1)
    cost = np.concatenate([q[1] for q in parts], axis=1)
    judged = np.concatenate([q[2] for q in parts], axis=1)
    params = []
    for lab, q in zip(labels, parts):
        params += [dict(d, **lab) for d in q[3]]
    return A, cost, judged, params


def single_stage_policy(p_k, refusal, k_stop, c, u_grid, extra_cost=0.0, needs_answer=True):
    """Threshold on one scorer, always stopping at stage k_stop."""
    N, nu = len(p_k), len(u_grid)
    A = p_k[:, None] >= u_grid[None, :]
    if needs_answer and k_stop >= 1:
        A &= ~refusal.astype(bool)[:, None]
    tau = np.full((N, nu), k_stop, dtype=np.int8)
    cost = path_cost(tau, A, c) + extra_cost
    params = [{"u": float(u)} for u in u_grid]
    return A, cost, tau == 3, params


def fixed_band_policy(p, refusal, c, u_grid, w0_grid, w_grid):
    """Band cascade: continue iff |p_k - u| < w (w0 at stage 0), else answer iff p_k >= u."""
    N, nu = len(p[0]), len(u_grid)
    U = u_grid[None, :]
    ref = refusal.astype(bool)[:, None]
    A_all, tau_all, params = [], [], []
    for w0 in w0_grid:
        go1 = np.abs(p[0][:, None] - U) < w0
        ans0 = (~go1) & (p[0][:, None] >= U)
        for w in w_grid:
            go2 = go1 & (~ref) & (np.abs(p[1][:, None] - U) < w)
            ans1 = go1 & (~ref) & (~go2) & (p[1][:, None] >= U)
            go3 = go2 & (np.abs(p[2][:, None] - U) < w)
            ans2 = go2 & (~go3) & (p[2][:, None] >= U)
            ans3 = go3 & (p[3][:, None] >= U)
            A = ans0 | ans1 | ans2 | ans3
            tau = np.zeros((N, nu), dtype=np.int8)
            tau[go1] = 1
            tau[go2] = 2
            tau[go3] = 3
            A_all.append(A)
            tau_all.append(tau)
            params += [{"u": float(u), "w0": float(w0), "w": float(w)} for u in u_grid]
    A = np.concatenate(A_all, axis=1)
    tau = np.concatenate(tau_all, axis=1)
    return A, path_cost(tau, A, c), tau == 3, params


def two_stage_policy(p2, p3, refusal, delegate_mask_fn, c, u_grid, t_grid, name):
    """Stages 0-2 always paid, judge where delegate_mask_fn(t) is true (router, random, oracle)."""
    N, nu = len(p2), len(u_grid)
    U = u_grid[None, :]
    ref = refusal.astype(bool)[:, None]
    A_all, tau_all, params = [], [], []
    for t in t_grid:
        D = delegate_mask_fn(t)  # (N,) or (N, nu) bool
        D = D[:, None] if D.ndim == 1 else D
        D = np.broadcast_to(D & (~ref), (N, nu))
        A = np.where(D, p3[:, None] >= U, p2[:, None] >= U) & (~ref)
        tau = np.where(D, 3, 2).astype(np.int8)
        A_all.append(A)
        tau_all.append(tau)
        params += [{"u": float(u), name: float(t)} for u in u_grid]
    A = np.concatenate(A_all, axis=1)
    tau = np.concatenate(tau_all, axis=1)
    return A, path_cost(tau, A, c), tau == 3, params
