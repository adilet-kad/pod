"""High-level interface: fit stage scorers, certify a cascade, and route new queries."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, cross_val_predict

from pod.certify import PAPER_DESIGN, evaluate, fixed_sequence_certify, use_design
from pod.forecast import BetaForecaster, beta_hinge
from pod.policies import menu_policy, pod_policy, single_stage_policy
from pod.scorers import make_scorer

STAGES = (0, 1, 2, 3)
PAIRS = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
COST_KEYS = ("c0", "c_gen", "c1", "c2", "c3")


@dataclass
class Certificate:
    """Result of PoD.certify. params is None when nothing could be certified (abstain on every query)."""

    eps: float
    budget: float
    delta: float
    params: dict | None
    n_certified: int
    calibration: dict = field(default_factory=dict)

    @property
    def certified(self) -> bool:
        return self.params is not None


class PoD:
    """Pay-only-for-Doubt cascade over four stages: 0 retrieval, 1 answer tokens, 2 NLI, 3 judge.

    stage_features: list of four arrays (n, d_k) with the features that become available at each stage;
    a stage-k scorer sees the features of stages 0..k. refusal: (n,) generator refusals (never answered).
    costs: mean cost of each step in any unit, keys c0 (stage-0 features), c_gen (generation),
    c1, c2, c3 (stage-1, NLI and judge features). kappa_grid: prices of one cost unit tried by the
    controller (default: 25 values up to 30 / total cost).
    """

    def __init__(self, costs: dict, u_grid=None, kappa_grid=None, menus=(1, 2, 3), static=(0, 1, 2, 3), seed: int = 0):
        self.c = {k: float(costs[k]) for k in COST_KEYS}
        self.c_max = sum(self.c.values())
        self.u_grid = np.round(np.arange(0.30, 0.98 + 1e-9, 0.02), 4) if u_grid is None else np.asarray(u_grid)
        self.kappa_grid = (
            np.concatenate([[0.0], np.logspace(-3, 1.5, 24)]) / self.c_max
            if kappa_grid is None
            else np.asarray(kappa_grid)
        )
        self.menus, self.static, self.seed = tuple(menus), tuple(static), seed
        self.scorers, self.nu_band = {}, {}

    def _stack(self, stage_features, refusal):
        blocks = [np.nan_to_num(np.asarray(b, dtype=float)).reshape(len(refusal), -1) for b in stage_features]
        if len(blocks) != 4:
            raise ValueError("stage_features needs one block per stage (4)")
        blocks[1] = np.column_stack([blocks[1], np.asarray(refusal, dtype=float)])
        return {k: np.column_stack(blocks[: k + 1]) for k in STAGES}

    def fit(self, stage_features, y, refusal):
        """Fit the stage scorers and band dispersions on labelled scorer-train queries."""
        X, y = self._stack(stage_features, refusal), np.asarray(y, dtype=int)
        kf = KFold(5, shuffle=True, random_state=self.seed)
        p_oof = {}
        for k in STAGES:
            self.scorers[k] = make_scorer(self.seed).fit(X[k], y)
            p_oof[k] = cross_val_predict(make_scorer(self.seed), X[k], y, cv=kf, method="predict_proba")[:, 1]
        for k, j in PAIRS:
            fc = BetaForecaster(self.seed).fit(X[k], p_oof[k], p_oof[j])
            self.nu_band[(k, j)] = float(np.median(fc.nu(X[k], p_oof[k])))
        return self

    def scores(self, stage_features, refusal) -> dict:
        """Calibrated probability of a correct answer after each stage, {k: (n,)}."""
        X = self._stack(stage_features, refusal)
        return {k: self.scorers[k].predict_proba(X[k])[:, 1] for k in STAGES}

    def _hinges(self, p, u_grid):
        return {kj: beta_hinge(p[kj[0]], np.full(len(p[0]), self.nu_band[kj]), u_grid) for kj in PAIRS}

    def candidates(self, stage_features, refusal):
        """Replay every candidate cascade: (accept, cost, judged, params)."""
        p = self.scores(stage_features, refusal)
        ref = np.asarray(refusal).astype(int)
        return menu_policy(
            p, ref, self._hinges(p, self.u_grid), self.c, self.u_grid, self.kappa_grid, self.menus, self.static
        )

    def certify(
        self, tune, calibration, eps: float, budget: float = np.inf, delta: float = 0.1, design: dict | None = None
    ) -> Certificate:
        """Certify selective risk <= eps and mean cost <= budget * (cost of always judging) w.p. >= 1 - delta.

        tune, calibration: (stage_features, y, refusal) of disjoint labelled query sets that are independent
        of the scorer-train queries.
        """
        (Ft, yt, rt), (Fc, yc, rc) = tune, calibration
        At, Ct, _, params = self.candidates(Ft, rt)
        Ac, Cc, _, _ = self.candidates(Fc, rc)
        yt, yc = np.asarray(yt, dtype=int), np.asarray(yc, dtype=int)
        keys = [tuple(sorted((k, v) for k, v in q.items() if k != "u")) for q in params]
        groups = pd.factorize(pd.Series(keys).astype(str))[0]
        u = np.array([q["u"] for q in params])
        B = budget * self.c_max
        with use_design(PAPER_DESIGN if design is None else design):
            res = fixed_sequence_certify(At, yt, Ct, Ac, yc, Cc, eps, B, self.c_max, delta, groups=groups, u=u)
        sel = res["selected"]
        cal = evaluate(Ac, yc, Cc, self.c["c0"], sel, c_abstain=self.c["c0"])
        self.certificate = Certificate(
            eps, budget, delta, params[sel] if sel is not None else None, res["n_certified"], cal
        )
        return self.certificate

    def route(self, stage_features, refusal, params: dict | None = None):
        """Apply a certified cascade. Returns (answer, stop_stage, cost) per query.

        stop_stage is the last stage whose features the cascade used: features of later stages are never
        read, so in deployment they need not be computed.
        """
        params = params if params is not None else self.certificate.params
        n = len(refusal)
        ref = np.asarray(refusal).astype(int)
        if params is None:
            return np.zeros(n, bool), np.zeros(n, np.int8), np.full(n, self.c["c0"])
        p = self.scores(stage_features, refusal)
        u = np.array([params["u"]])
        if "static" in params:
            k = params["static"]
            A, cost, _, _ = single_stage_policy(p[k], ref, k, self.c, u, needs_answer=k >= 1)
            tau = np.full(n, k, np.int8)
        else:
            k_max = params.get("kmax", 3)
            A, cost, _, _ = pod_policy(p, ref, self._hinges(p, u), self.c, u, [params["kappa"]], k_max=k_max)
            tau = self._stop_stage(cost[:, 0], A[:, 0])
        return A[:, 0], tau, cost[:, 0]

    def _stop_stage(self, cost, answered):
        c = self.c
        rest = cost - c["c0"] - c["c_gen"] * ((cost > c["c0"] + 1e-12) | answered)
        cum = np.array([0.0, c["c1"], c["c1"] + c["c2"], c["c1"] + c["c2"] + c["c3"]])
        return np.argmin(np.abs(rest[:, None] - cum[None, :]), axis=1).astype(np.int8)
