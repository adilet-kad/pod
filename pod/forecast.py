"""Beta forecast of the next-stage score and its hinge expectation.

p_j | x_{<=k} ~ Beta with mean p_k and dispersion learned from (p_j - p_k)^2, so that
E[(X - u)^+] = m (1 - I_u(a + 1, b)) - u (1 - I_u(a, b)).
"""

from __future__ import annotations

import numpy as np
from scipy.special import betainc
from sklearn.ensemble import HistGradientBoostingRegressor

P_EPS = 1e-4
NU_MIN, NU_MAX = 0.5, 1e5


def beta_hinge(p: np.ndarray, nu: np.ndarray, u_grid: np.ndarray) -> np.ndarray:
    """E[(X-u)^+] for X ~ Beta(p*nu, (1-p)*nu); returns (n, n_u)."""
    p = np.clip(p, P_EPS, 1 - P_EPS)[:, None]
    nu = np.clip(nu, NU_MIN, NU_MAX)[:, None]
    a, b = p * nu, (1 - p) * nu
    u = u_grid[None, :]
    return p * (1 - betainc(a + 1, b, u)) - u * (1 - betainc(a, b, u))


def hinge(p: np.ndarray, u_grid: np.ndarray) -> np.ndarray:
    """(p - u)^+ as (n, n_u)."""
    return np.maximum(p[:, None] - u_grid[None, :], 0.0)


class BetaForecaster:
    """Regressor of the squared score displacement for one stage pair."""

    def __init__(self, seed: int = 0):
        self.model = HistGradientBoostingRegressor(
            max_depth=3, max_iter=150, learning_rate=0.05, min_samples_leaf=20, l2_regularization=1.0, random_state=seed
        )

    @staticmethod
    def _X(Xk, pk):
        return np.column_stack([Xk, pk, np.log(np.clip(pk, P_EPS, 1 - P_EPS) / np.clip(1 - pk, P_EPS, 1))])

    def fit(self, Xk, pk_oof, pj_oof):
        d = (pj_oof - pk_oof) ** 2
        self.model.fit(self._X(Xk, pk_oof), d)
        return self

    def nu(self, Xk, pk):
        d = np.clip(self.model.predict(self._X(Xk, pk)), 1e-6, None)
        p = np.clip(pk, P_EPS, 1 - P_EPS)
        return np.clip(p * (1 - p) / d - 1.0, NU_MIN, NU_MAX)

    def sd(self, Xk, pk):
        nu = self.nu(Xk, pk)
        p = np.clip(pk, P_EPS, 1 - P_EPS)
        return np.sqrt(p * (1 - p) / (nu + 1))
