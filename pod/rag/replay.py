"""Per-seed replay: splits, stage scorers, forecasts and every policy family on logged signals."""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from pod.forecast import BetaForecaster, beta_hinge
from pod.policies import fixed_band_policy, menu_policy, pod_policy, single_stage_policy, two_stage_policy
from pod.scorers import fit_scorers, logit, make_scorer

PAIRS = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
RERANK_PREFIX = {"ce": "s0_ce_", "bge": "s0_bge_"}
ALL_METHODS = [
    "pod_menu",
    "pod_band",
    "pod",
    "always_judge",
    "stage0_only",
    "stage1_only",
    "cheap_stack",
    "semantic_entropy",
    "se_stack",
    "fixed_bands",
    "ctd_style",
    "random_routing",
    "oracle",
    "pod_onestep",
]
# single-stage rules: the static envelope
STATIC = ["stage0_only", "stage1_only", "cheap_stack", "always_judge", "semantic_entropy", "se_stack"]
SE5 = ["se_entropy", "se_n_clusters", "se_greedy_agreement"]
SE10 = ["se10_entropy", "se10_n_clusters", "se10_greedy_agreement"]


def se_columns(df, costs):
    """Semantic-entropy columns and cost: 10 samples when logged, else 5."""
    if all(c in df.columns for c in SE10) and "c_se10" in costs:
        return SE10, costs["c_se10"], 10
    return SE5, costs["c_se"], 5


def rerank_sets(rerank: str):
    if rerank in (None, "none"):
        return []
    if rerank == "both":
        return ["ce", "bge"]
    return [rerank]


def feature_groups(df, regime, rerank="none"):
    use = rerank_sets(rerank)
    excl = [v for k, v in RERANK_PREFIX.items() if k not in use]
    F0 = [c for c in df.columns if c.startswith("s0_") and not any(c.startswith(e) for e in excl)]
    F1 = [c for c in df.columns if c.startswith("s1_")] + ["refusal"]
    F2 = [c for c in df.columns if c.startswith("s2_")]
    return F0, F1, F2


def stage_costs(costs, regime, rerank="none"):
    c0 = costs["c0"] + sum(costs.get(f"c_rr_{k}", 0.0) for k in rerank_sets(rerank))
    c = {"c0": c0, "c_gen": costs["c_gen"], "c1": costs["c1"], "c2": costs["c2"], "c3": costs[f"c3_{regime}"]}
    c_aj = c["c0"] + c["c_gen"] + c["c1"] + c["c2"] + c["c3"]
    return c, c_aj


def make_split(N, fractions, rng):
    perm = rng.permutation(N)
    cuts = (np.cumsum(np.array(fractions)) * N).astype(int)
    return np.split(perm, cuts[:-1])


def build_seed(
    df, costs, regime, pc, seed, rerank="none", split=None, methods=None, alt_judges=(), parts=None, raw_judge=False
):
    """Fit the stage scorers on the first split part and replay every policy in `methods`.

    split: fractions [scorer-train, ..., test] (default pc["split"]); parts: explicit index arrays instead.
    alt_judges: other judge regimes whose stage-3 scorer is also fitted (out["p3_alt"]).
    raw_judge: stage 3 is the judge's raw P(yes), rank-transformed on the unlabelled scorer-train split.
    """
    methods = methods or ALL_METHODS
    rng = np.random.default_rng(seed)
    N = len(df)
    parts = [np.asarray(q) for q in parts] if parts is not None else make_split(N, split or pc["split"], rng)
    tr = parts[0]
    y = df["y"].to_numpy().astype(int)
    refusal = df["refusal"].to_numpy().astype(int)

    F0, F1, F2 = feature_groups(df, regime, rerank)
    jl = logit(df[f"p_yes_{regime}"].to_numpy())
    base = {0: F0, 1: F0 + F1, 2: F0 + F1 + F2}
    X = {k: np.nan_to_num(df[g].to_numpy(dtype=float)) for k, g in base.items()}
    X[3] = np.column_stack([X[2], jl])
    c, c_aj = stage_costs(costs, regime, rerank)

    p, p_oof = fit_scorers(X, y, tr, seed)
    if raw_judge:
        raw = df[f"p_yes_{regime}"].to_numpy(dtype=float)
        ref = np.sort(raw[tr])
        p[3] = np.clip(np.searchsorted(ref, raw, side="right") / len(ref), 1e-4, 1 - 1e-4)
        p_oof[3] = p[3][tr].copy()
    FSE, c_se, n_se = se_columns(df, costs)
    Xse = np.nan_to_num(df[FSE].to_numpy(dtype=float))
    p_se = make_scorer(seed).fit(Xse[tr], y[tr]).predict_proba(Xse)[:, 1]
    # SE stacked on the features that are free once the answer exists
    Xses = np.column_stack([X[1], Xse])
    p_se_stack = make_scorer(seed).fit(Xses[tr], y[tr]).predict_proba(Xses)[:, 1]
    p3_alt = {}
    for r in alt_judges:
        if f"p_yes_{r}" in df.columns and r != regime:
            Xa = np.column_stack([X[2], logit(df[f"p_yes_{r}"].to_numpy())])
            p3_alt[r] = make_scorer(seed).fit(Xa[tr], y[tr]).predict_proba(Xa)[:, 1]

    u_grid = np.round(np.arange(pc["u_grid"]["start"], pc["u_grid"]["stop"] + 1e-9, pc["u_grid"]["step"]), 4)
    kg = pc["kappa_grid"]
    kappa_grid = np.concatenate([[0.0], np.logspace(kg["log10_min"], kg["log10_max"], kg["n"])])
    H, H_band, disp, sd_all = {}, {}, {}, {}
    te = parts[-1]
    for k, j in PAIRS:
        fc = BetaForecaster(seed)
        fc.fit(X[k][tr], p_oof[k], p_oof[j])
        nu = fc.nu(X[k], p[k])
        # band rule: one dispersion per stage pair (median over scorer-train)
        nu_band = np.full(len(p[k]), float(np.median(fc.nu(X[k][tr], p_oof[k]))))
        H_band[(k, j)] = beta_hinge(p[k], nu_band, u_grid)
        H[(k, j)] = beta_hinge(p[k], nu, u_grid)
        sd = fc.sd(X[k], p[k])
        sd_all[(k, j)] = sd
        disp[f"sd_{k}{j}_mean"] = float(sd[te].mean())
        disp[f"sd_{k}{j}_cv"] = float(sd[te].std() / (sd[te].mean() + 1e-12))
        disp[f"within80_{k}{j}"] = float((np.abs(p[j][te] - p[k][te]) <= 1.2816 * sd[te]).mean())

    probe = HistGradientBoostingRegressor(
        max_depth=3, max_iter=150, learning_rate=0.05, min_samples_leaf=20, random_state=seed
    )
    probe.fit(X[2][tr], np.abs(p_oof[3] - p_oof[2]))
    g = probe.predict(X[2])
    t_grid = np.concatenate([[-np.inf], np.quantile(g[tr], np.linspace(0.1, 0.9, 9)), [np.inf]])
    rand_u = rng.random(N)

    pols = {}
    if "pod_menu" in methods:
        pols["pod_menu"] = menu_policy(p, refusal, H_band, c, u_grid, kappa_grid)
    if "pod_band" in methods:
        pols["pod_band"] = pod_policy(p, refusal, H_band, c, u_grid, kappa_grid)
    if "pod" in methods:
        pols["pod"] = pod_policy(p, refusal, H, c, u_grid, kappa_grid)
    if "always_judge" in methods:
        pols["always_judge"] = single_stage_policy(p[3], refusal, 3, c, u_grid)
    if "stage0_only" in methods:
        pols["stage0_only"] = single_stage_policy(p[0], refusal, 0, c, u_grid, needs_answer=False)
    if "stage1_only" in methods:
        pols["stage1_only"] = single_stage_policy(p[1], refusal, 1, c, u_grid)
    if "cheap_stack" in methods:
        pols["cheap_stack"] = single_stage_policy(p[2], refusal, 2, c, u_grid)
    if "semantic_entropy" in methods:
        pols["semantic_entropy"] = single_stage_policy(p_se, refusal, 1, c, u_grid, extra_cost=c_se)
    if "se_stack" in methods:
        pols["se_stack"] = single_stage_policy(p_se_stack, refusal, 1, c, u_grid, extra_cost=c_se)
    if "fixed_bands" in methods:
        w_grid = np.array([0.0, 0.03, 0.06, 0.1, 0.15, 0.2, 0.3, 0.5])
        pols["fixed_bands"] = fixed_band_policy(p, refusal, c, u_grid, w_grid, w_grid)
    if "ctd_style" in methods:
        pols["ctd_style"] = two_stage_policy(p[2], p[3], refusal, lambda t: g >= t, c, u_grid, t_grid, "t")
    if "random_routing" in methods:
        r_grid = np.linspace(0, 1, 11)
        pols["random_routing"] = two_stage_policy(p[2], p[3], refusal, lambda r: rand_u < r, c, u_grid, r_grid, "r")
    if "oracle" in methods:
        cheap_wrong = (p[2][:, None] >= u_grid[None, :]) != (y[:, None] == 1)
        pols["oracle"] = two_stage_policy(p[2], p[3], refusal, lambda _: cheap_wrong, c, u_grid, [0.0], "o")
    if "pod_onestep" in methods:
        H1 = {kj: (H[kj] if kj[1] == kj[0] + 1 else np.full_like(H[kj], -np.inf)) for kj in PAIRS}
        pols["pod_onestep"] = pod_policy(p, refusal, H1, c, u_grid, kappa_grid)

    return {
        "parts": parts,
        "y": y,
        "refusal": refusal,
        "X": X,
        "p": p,
        "p_oof": p_oof,
        "p_se": p_se,
        "p_se_stack": p_se_stack,
        "n_se": n_se,
        "c_se": c_se,
        "p3_alt": p3_alt,
        "H": H,
        "sd": sd_all,
        "disp": disp,
        "c": c,
        "c_aj": c_aj,
        "u_grid": u_grid,
        "kappa_grid": kappa_grid,
        "pols": pols,
        "judge_raw": df[f"p_yes_{regime}"].to_numpy(),
    }
