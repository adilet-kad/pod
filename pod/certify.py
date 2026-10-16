"""Split Learn-then-Test for selective risk and mean cost, with fixed-sequence testing."""

from __future__ import annotations

from contextlib import contextmanager

import numpy as np
from scipy.stats import binom


def risk_pvalues(A: np.ndarray, y: np.ndarray, eps: float) -> np.ndarray:
    """Exact binomial p-values for H0: R > eps. A: (n, M) accept matrix, y: (n,) labels."""
    n_acc = A.sum(0)
    e = (A & (y[:, None] == 0)).sum(0)
    p = binom.cdf(e, np.maximum(n_acc, 1), eps)
    return np.where(n_acc > 0, p, 1.0)


def _h1(a, b):
    a = np.clip(a, 1e-12, 1 - 1e-12)
    b = np.clip(b, 1e-12, 1 - 1e-12)
    return a * np.log(a / b) + (1 - a) * np.log((1 - a) / (1 - b))


def hb_pvalue(zbar: np.ndarray, n: int, b: float) -> np.ndarray:
    """Hoeffding-Bentkus p-value for H0: E[Z] > b, Z in [0, 1] (Bates et al. 2021)."""
    zbar = np.asarray(zbar, dtype=float)
    if b >= 1.0:
        return np.zeros_like(zbar)
    a = np.minimum(zbar, b)
    hoeff = np.exp(-n * _h1(a, b))
    bent = np.e * binom.cdf(np.ceil(n * zbar), n, b)
    return np.minimum(1.0, np.minimum(hoeff, bent))


def cost_pvalues(cost: np.ndarray, B: float, c_max: float) -> np.ndarray:
    """p-values for H0: mean cost > B. cost: (n, M)."""
    if not np.isfinite(B):
        return np.zeros(cost.shape[1])
    zbar = cost.mean(0) / c_max
    return hb_pvalue(zbar, cost.shape[0], B / c_max)


def joint_pvalues(A, y, cost, eps, B, c_max):
    """Intersection-union p-value max(p_R, p_C)."""
    return np.maximum(risk_pvalues(A, y, eps), cost_pvalues(cost, B, c_max))


# Path construction uses tune data only, so every design below is valid; they differ in power.
SLICE_SELECT = "simulate"  # "simulate": rank slices by a replay of the test on tune; "best": max tune coverage
SIM_PROJECT = True  # project tune counts to the calibration size in the replay
SIM_LEVEL = 1.0  # replay level as a multiple of delta
N_PATHS = 1  # slices tested on calibration, each at level delta / N_PATHS
START_RULE = "safest"  # "safest": start at the tune-safest candidate; "margin": widest with margin
START_MARGIN = 0.1  # projected p-value <= START_MARGIN * level counts as a wide margin
DESIGN_KEYS = ("SLICE_SELECT", "SIM_PROJECT", "SIM_LEVEL", "N_PATHS", "START_RULE", "START_MARGIN")
# design selected on the development datasets and used for every reported result
PAPER_DESIGN = {"SLICE_SELECT": "simulate", "SIM_LEVEL": 0.3, "N_PATHS": 1, "START_RULE": "safest"}


def apply_design(design: dict | None):
    """Set the path-construction design (keys as in DESIGN_KEYS); returns the active design."""
    g = globals()
    for k, v in (design or {}).items():
        if k in DESIGN_KEYS:
            g[k] = v
    return {k: g[k] for k in DESIGN_KEYS}


@contextmanager
def use_design(design: dict | None):
    """Temporarily apply a path-construction design."""
    old = apply_design(None)
    apply_design(design)
    try:
        yield
    finally:
        apply_design(old)


def build_path(
    A_tune,
    y_tune,
    cost_tune,
    eps,
    B,
    c_max,
    delta,
    groups=None,
    u=None,
    n_cal=None,
    p_tune_max: float = 0.5,
    procedure: str = "monotone",
    extra_feasible=None,
    select=None,
):
    """Single best path, see build_paths."""
    paths, info = build_paths(
        A_tune,
        y_tune,
        cost_tune,
        eps,
        B,
        c_max,
        delta,
        groups,
        u,
        n_cal,
        p_tune_max,
        procedure,
        extra_feasible,
        select,
        n_paths=1,
    )
    return (paths[0] if paths else []), info


def build_paths(
    A_tune,
    y_tune,
    cost_tune,
    eps,
    B,
    c_max,
    delta,
    groups=None,
    u=None,
    n_cal=None,
    p_tune_max: float = 0.5,
    procedure: str = "monotone",
    extra_feasible=None,
    select=None,
    n_paths: int = 1,
):
    """Ordered test paths of the n_paths best nuisance slices, built from tune data only."""
    select = select or SLICE_SELECT
    M = A_tune.shape[1]
    n_t = A_tune.shape[0]
    n_c = n_cal or n_t
    groups = np.zeros(M, dtype=int) if groups is None else np.asarray(groups)
    cov_t = A_tune.mean(0)
    n_acc_t = A_tune.sum(0)
    # y_tune may be soft (judge pseudo-labels); tune only orders candidates
    e_t = 1.0 - np.asarray(y_tune, dtype=float)
    err_t = (A_tune * e_t[:, None]).sum(0)
    risk_t = np.where(n_acc_t > 0, err_t / np.maximum(n_acc_t, 1), 1.0)
    cost_t = cost_tune.mean(0)
    # smallest calibration n_acc at which zero errors can reject R > eps, scaled to tune size
    n_min_cal = int(np.ceil(np.log(delta) / np.log(1 - eps)))
    n_min_t = int(np.ceil(n_min_cal * n_t / n_c)) + 1
    feasible = (risk_t <= eps) & (cost_t <= B) & (n_acc_t >= n_min_t)
    if extra_feasible is not None:
        feasible &= extra_feasible
    p_r = np.where(n_acc_t > 0, binom.cdf(np.floor(err_t), np.maximum(n_acc_t, 1), eps), 1.0)
    p_t = np.maximum(p_r, cost_pvalues(cost_tune, B, c_max))
    usable = feasible & (p_t <= p_tune_max)
    info = {"M": M, "group": None, "tune_best_cov": 0.0, "tune_best_cov_any": 0.0}
    if not usable.any():
        return [], info
    level = delta / max(n_paths, 1)
    # tune statistics projected to the calibration size (what the calibration test is expected to see)
    r = n_c / n_t if SIM_PROJECT else 1.0
    n_proj = np.maximum(np.round(n_acc_t * r), 1)
    p_rp = np.where(n_acc_t > 0, binom.cdf(np.floor(err_t * r), n_proj, eps), 1.0)
    p_cp = hb_pvalue(cost_t / c_max, n_c if SIM_PROJECT else n_t, B / c_max) if np.isfinite(B) else np.zeros(M)
    p_proj = np.maximum(p_rp, p_cp)

    def slice_path(g):
        # start point, then descend in u towards the risk boundary
        uu = np.asarray(u, dtype=float)
        in_s = feasible & (groups == g)
        strong = in_s & (p_proj <= START_MARGIN * level)
        if START_RULE == "margin" and strong.any():
            start = int(np.argmax(np.where(strong, cov_t, -1.0)))
        else:
            start = int(np.lexsort((-cov_t, np.where(in_s, p_t, 2.0)))[0])
        cand = np.where((groups == g) & (uu <= uu[start] + 1e-12))[0]
        return [int(i) for i in cand[np.argsort(-uu[cand], kind="stable")]]

    keys = {}
    if select == "simulate" and procedure == "monotone" and u is not None:
        # rank slices by the coverage their fixed-sequence test certifies when replayed on tune
        for g in np.unique(groups[usable]):
            sim = 0.0
            for i in slice_path(g):
                if p_proj[i] > SIM_LEVEL * level:
                    break
                sim = max(sim, cov_t[i])
            m = usable & (groups == g)
            keys[g] = (sim, cov_t[np.argmax(np.where(m, cov_t, -1.0))])
    else:
        for g in np.unique(groups[usable]):
            m = usable & (groups == g)
            i = np.argmax(np.where(m, cov_t, -1.0))
            keys[g] = (cov_t[i], -cost_t[i])
    ranked = sorted(keys, key=lambda g: keys[g], reverse=True)[: max(n_paths, 1)]
    best_g = ranked[0]
    info.update(
        {
            "group": int(best_g),
            "tune_best_cov": float(cov_t[np.where(usable & (groups == best_g))[0]].max()),
            "tune_best_cov_any": float(cov_t[usable].max()),
            "groups_tested": [int(g) for g in ranked],
        }
    )
    paths = []
    for g in ranked:
        if procedure == "monotone" and u is not None:
            paths.append(slice_path(g))
        else:
            order = np.lexsort((-cov_t, p_t))
            in_slice = feasible & (groups == g)
            paths.append([int(i) for i in order if in_slice[i]])
    return paths, info


def sequential_test(path, pass_fn, delta, procedure="monotone", chunk=8):
    """Fixed-sequence test along path; pass_fn(indices) returns booleans. Stops at the first failure."""
    certified = []
    for s in range(0, len(path), chunk):
        idx = path[s : s + chunk]
        ok = np.asarray(pass_fn(idx), dtype=bool)
        for i, o in zip(idx, ok):
            if o:
                certified.append(i)
            else:
                return certified
    return certified


def fixed_sequence_certify(
    A_tune,
    y_tune,
    cost_tune,
    A_cal,
    y_cal,
    cost_cal,
    eps,
    B,
    c_max,
    delta,
    groups=None,
    u=None,
    p_tune_max: float = 0.5,
    procedure: str = "monotone",
    n_paths=None,
):
    """Split LTT: build paths on tune, test them on calibration at level delta / n_paths.

    Returns the selected candidate (highest calibration coverage among the certified ones, ties by cost),
    the certified set and path diagnostics.
    """
    k = N_PATHS if n_paths is None else n_paths
    paths, info = build_paths(
        A_tune, y_tune, cost_tune, eps, B, c_max, delta, groups, u, A_cal.shape[0], p_tune_max, procedure, n_paths=k
    )
    level = delta / max(len(paths), 1) if paths else delta
    p_cal_path = []

    def pass_fn(idx):
        pv = joint_pvalues(A_cal[:, idx], y_cal, cost_cal[:, idx], eps, B, c_max)
        p_cal_path.extend(pv.tolist())
        return pv <= level

    certified = []
    for path in paths:
        certified += [i for i in sequential_test(path, pass_fn, level) if i not in certified]
    path = [i for pth in paths for i in pth]
    sel = None
    if certified:
        cov_c = A_cal[:, certified].mean(0)
        cost_c = cost_cal[:, certified].mean(0)
        best = cov_c.max()
        tied = np.where(cov_c >= best - 1e-9)[0]
        sel = certified[int(tied[np.argmin(cost_c[tied])])]
    return {
        "selected": sel,
        "certified": certified,
        "path_len": len(path),
        "n_certified": len(certified),
        "p_cal_path": p_cal_path,
        **info,
    }


def evaluate(A, y, cost, c_pregen_max, idx, c_abstain: float = 0.0):
    """Test metrics of candidate idx; idx=None means abstain on every query."""
    if idx is None:
        return {
            "coverage": 0.0,
            "risk": 0.0,
            "cost": float(c_abstain),
            "n_acc": 0,
            "pregen_exit": 1.0,
            "abstain_all": 1,
        }
    a = A[:, idx]
    n_acc = int(a.sum())
    risk = float(((a) & (y == 0)).sum() / n_acc) if n_acc else 0.0
    c = cost[:, idx]
    return {
        "coverage": float(a.mean()),
        "risk": risk,
        "cost": float(c.mean()),
        "n_acc": n_acc,
        "pregen_exit": float((c <= c_pregen_max + 1e-9).mean()),
        "abstain_all": 0,
    }
