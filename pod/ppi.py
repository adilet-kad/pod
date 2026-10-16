"""Label-efficient tests: betting bounds, prediction-powered and IPW risk tests, label-free cost
and fidelity tests."""

from __future__ import annotations

import numpy as np
from scipy.stats import binom

from .certify import hb_pvalue

# Betting confidence bounds (Waudby-Smith & Ramdas 2024, predictable plug-in)


def _plugin_lambdas(Z, alpha):
    """Predictable plug-in bet sizes for the fixed-n WSR test. Z: (n, P) in [0,1]."""
    n = Z.shape[0]
    t = np.arange(1, n + 1)[:, None]
    mu = (0.5 + np.cumsum(Z, 0)) / (t + 1)
    var = (0.25 + np.cumsum((Z - mu) ** 2, 0)) / (t + 1)
    var_prev = np.vstack([np.full((1, Z.shape[1]), 0.25), var[:-1]])
    return np.sqrt(2 * np.log(1 / alpha) / (n * var_prev))


def betting_reject(Z, m, alpha, lam=None, c=0.75):
    """Reject H0: E[Z] >= m (per column) at level alpha. Z: (n, P) in [0,1], m: (P,)."""
    m = np.broadcast_to(np.asarray(m, dtype=float), (Z.shape[1],))
    if Z.shape[0] == 0:
        return np.zeros(Z.shape[1], dtype=bool)
    lam = _plugin_lambdas(Z, alpha) if lam is None else lam
    cap = c / np.maximum(1 - m, 1e-12)
    lt = np.minimum(lam, cap[None, :])
    logK = np.cumsum(np.log1p(lt * (m[None, :] - Z)), 0)
    return (logK.max(0) >= np.log(1 / alpha)) & (m < 1.0)


def betting_ucb(X, lo, hi, alpha, iters=24):
    """Upper confidence bound on E[X] per column, X: (n, P) with values in [lo, hi]
    (lo, hi scalars or (P,)). Valid at level alpha for i.i.d. rows."""
    lo = np.broadcast_to(np.asarray(lo, dtype=float), (X.shape[1],))
    hi = np.broadcast_to(np.asarray(hi, dtype=float), (X.shape[1],))
    if X.shape[0] == 0:
        return hi.copy()
    rng = np.maximum(hi - lo, 1e-12)
    Z = np.clip((X - lo[None, :]) / rng[None, :], 0, 1)
    lam = _plugin_lambdas(Z, alpha)
    a = Z.mean(0)
    b = np.ones(Z.shape[1])
    ok_top = betting_reject(Z, np.full(Z.shape[1], 1 - 1e-9), alpha, lam)
    for _ in range(iters):
        mid = 0.5 * (a + b)
        r = betting_reject(Z, mid, alpha, lam)
        b = np.where(r, mid, b)
        a = np.where(r, a, mid)
    ucb = np.where(ok_top, b, 1.0)
    return lo + rng * ucb


# Risk tests (each returns a boolean "certified at level delta" per column)


def risk_pass_binom(A, y, eps, delta):
    """Plain LTT: conditional exact binomial on errors among accepted labelled queries."""
    n_acc = A.sum(0)
    e = (A & (y[:, None] == 0)).sum(0)
    p = np.where(n_acc > 0, binom.cdf(e, np.maximum(n_acc, 1), eps), 1.0)
    return p <= delta


def risk_pass_betting(A, y, eps, delta):
    """Betting test on labelled queries only."""
    L = A * ((y[:, None] == 0) - eps)
    Z = L + eps
    return betting_reject(Z, np.full(A.shape[1], eps), delta)


def ppi_lambda(A_t, y_t, eh_t, n_lab, n_unl):
    """PPI++ power-tuning weight per candidate, from the tune split only."""
    e = (y_t == 0).astype(float)[:, None]
    Ae, Ah = A_t * e, A_t * eh_t[:, None]
    cov = ((Ae - Ae.mean(0)) * (Ah - Ah.mean(0))).mean(0)
    var = Ah.var(0)
    lam = cov / np.maximum((1 + n_lab / max(n_unl, 1)) * var, 1e-12)
    return np.clip(lam, 0.0, 1.0)


def risk_pass_ppi(A_lab, y_lab, eh_lab, A_pool, eh_pool, eps, delta, lam, frac_f=0.2):
    """Prediction-powered test of E[A (e - eps)] <= 0 with a predictor ehat of e = 1[y = 0].

    The unlabelled term E[A (lam ehat - eps)] uses the pool, the correction E[A (e - lam ehat)] the
    labelled queries; each gets a betting upper bound.
    """
    lam = np.broadcast_to(np.asarray(lam, dtype=float), (A_lab.shape[1],))
    d_f, d_g = frac_f * delta, (1 - frac_f) * delta
    f = A_pool * (lam[None, :] * eh_pool[:, None] - eps)
    f_lo, f_hi = -eps * np.ones_like(lam), np.maximum(lam - eps, 0.0) + 1e-9
    g = A_lab * ((y_lab[:, None] == 0) - lam[None, :] * eh_lab[:, None])
    g_lo, g_hi = -lam - 1e-9, np.ones_like(lam)
    ucb = betting_ucb(f, f_lo, f_hi, d_f) + betting_ucb(g, g_lo, g_hi, d_g)
    return ucb <= 0


def risk_pass_ipw(I, pi, A_pool, y_pool, eps, delta):
    """Horvitz-Thompson betting test of R <= eps under Poisson label sampling with known pi."""
    pi = np.asarray(pi, dtype=float)
    pmin = float(pi[pi > 0].min())
    e = (y_pool == 0).astype(float)
    Z = (I[:, None] * A_pool * (e[:, None] - eps)) / np.maximum(pi, 1e-12)[:, None]
    lo, hi = -eps / pmin, (1 - eps) / pmin
    Zs = (Z - lo) / (hi - lo)
    return betting_reject(Zs, np.full(A_pool.shape[1], -lo / (hi - lo)), delta)


# Label-free tests on the pool


def cost_pass(cost_pool, B, c_max, delta):
    if not np.isfinite(B):
        return np.ones(cost_pool.shape[1], dtype=bool)
    return hb_pvalue(cost_pool.mean(0) / c_max, cost_pool.shape[0], B / c_max) <= delta


def fidelity_pass(D_pool, eta, delta):
    """D_pool: (N, P) bool disagreement with always-judge at the same u.
    Exact binomial test of H0: P(disagree) > eta."""
    k = D_pool.sum(0)
    return binom.cdf(k, D_pool.shape[0], eta) <= delta
