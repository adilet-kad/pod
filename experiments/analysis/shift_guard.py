"""Label-free shift detection before trusting a certificate: classifier two-sample test and acceptance-rate test.

Writes results/shift_guard/<scenario>/rows.json.
"""

from __future__ import annotations

import argparse
import time
import warnings

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, norm
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from pod.certify import evaluate, fixed_sequence_certify
from pod.rag.io import RESULTS, load_config, load_design, save_json, work_path
from pod.rag.replay import build_seed, feature_groups

warnings.filterwarnings("ignore")
METHODS = ["pod_menu", "always_judge"]
F_GRID = [0.0, 0.1, 0.25, 0.5, 1.0]
W_GRID = [100, 200, 400]
ALPHA = 0.05


def groups(df, ds):
    if ds.startswith("popqa") and "s_pop" in df.columns:
        return (df["s_pop"] < df["s_pop"].median()).to_numpy(), "tail entities"
    w = df["question"].str.lower().str.extract(r"^(who|when|what|where|how|which)")[0].fillna("other")
    return (w != "who").to_numpy(), "non-'who' questions"


def c2st_pvalue(X_ref, X_win, rng):
    """Classifier two-sample test with sample splitting; valid level under exchangeability."""
    n = min(len(X_ref), len(X_win))
    r = X_ref[rng.permutation(len(X_ref))[:n]]
    w = X_win[rng.permutation(len(X_win))[:n]]
    h = n // 2
    Xtr = np.vstack([r[:h], w[:h]])
    ytr = np.r_[np.zeros(h), np.ones(h)]
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000))
    clf.fit(Xtr, ytr)
    s_r = clf.decision_function(r[h:])
    s_w = clf.decision_function(w[h:])
    return float(mannwhitneyu(s_w, s_r, alternative="greater").pvalue)


def acc_rate_pvalue(a_ref, a_win):
    """Two-sided two-proportion z-test of acceptance rates."""
    n1, n2 = len(a_ref), len(a_win)
    p1, p2 = a_ref.mean(), a_win.mean()
    p = (a_ref.sum() + a_win.sum()) / (n1 + n2)
    se = np.sqrt(max(p * (1 - p) * (1 / n1 + 1 / n2), 1e-12))
    return float(2 * norm.sf(abs(p1 - p2) / se))


def run_seed(df, costs, is_b, regime, pc, seed, eps_list, budgets, delta, feats, n_test=600):
    rng = np.random.default_rng(seed)
    A_idx = rng.permutation(np.where(~is_b)[0])
    B_idx = rng.permutation(np.where(is_b)[0])
    nA = len(A_idx)
    cut = (np.cumsum([0.3, 0.15, 0.3]) * nA).astype(int)
    tr, tu, ca, restA = np.split(A_idx, cut)
    hA = len(restA) // 2
    winA, teA = restA[:hA], restA[hA:]  # source-distribution window pool and test pool
    hB = len(B_idx) // 2
    winB, teB = B_idx[:hB], B_idx[hB:]  # shifted window pool and test pool
    b = build_seed(df, costs, regime, pc, seed, methods=METHODS, parts=[tr, tu, ca, teA])
    y, c, c_aj = b["y"], b["c"], b["c_aj"]
    Xf = {k: np.nan_to_num(df[cols].to_numpy(dtype=float)) for k, cols in feats.items()}

    def mix(poolA, poolB, n, f):
        nb = int(round(f * n))
        nb = min(nb, len(poolB))
        na = min(n - nb, len(poolA))
        return np.concatenate([rng.permutation(poolA)[:na], rng.permutation(poolB)[:nb]])

    # one window per (f, W), shared by all policies
    windows = {(f, W): mix(winA, winB, W, f) for f in F_GRID for W in W_GRID}
    tests = {f: mix(teA, teB, n_test, f) for f in F_GRID}
    c2st = {(f, W, k): c2st_pvalue(Xf[k][ca], Xf[k][win], rng) for (f, W), win in windows.items() for k in Xf}
    out = []
    for name, (A, cost, judged, params) in b["pols"].items():
        c_max = float(cost.max())
        keys = [tuple(sorted((k, v) for k, v in q.items() if k != "u")) for q in params]
        gid = pd.factorize(pd.Series(keys).astype(str))[0]
        u_vals = np.array([q["u"] for q in params])
        for eps in eps_list:
            for br in budgets:
                B = br * c_aj
                res = fixed_sequence_certify(
                    A[tu], y[tu], cost[tu], A[ca], y[ca], cost[ca], eps, B, c_max, delta, groups=gid, u=u_vals
                )
                sel = res["selected"]
                if sel is None:
                    continue
                for f in F_GRID:
                    te = tests[f]
                    ev = evaluate(A[te], y[te], cost[te], c["c0"], sel, c_abstain=c["c0"])
                    band = 1.645 * np.sqrt(eps * (1 - eps) / max(ev["n_acc"], 1))
                    viol = int(ev["risk"] > eps + band or ev["cost"] > 1.02 * B)
                    for W in W_GRID:
                        win = windows[(f, W)]
                        row = {
                            "method": name,
                            "eps": eps,
                            "B_rel": float(br),
                            "seed": seed,
                            "f": f,
                            "W": W,
                            "coverage": ev["coverage"],
                            "risk": ev["risk"],
                            "violation_adj": viol,
                            "p_acc": acc_rate_pvalue(A[ca, sel], A[win, sel]),
                        }
                        for k in Xf:
                            row[f"p_c2st_{k}"] = c2st[(f, W, k)]
                        out.append(row)
    return out


def summarise(r):
    r = r.copy()
    for k in [c_ for c_ in r.columns if c_.startswith("p_")]:
        r["alarm_" + k[2:]] = (r[k] <= ALPHA).astype(int)
        r["silent_" + k[2:]] = ((r.violation_adj == 1) & (r[k] > ALPHA)).astype(int)
    agg = {"viol": ("violation_adj", "mean")}
    for k in [c_ for c_ in r.columns if c_.startswith("alarm_") or c_.startswith("silent_")]:
        agg[k] = (k, "mean")
    return r.groupby(["method", "eps", "B_rel", "W", "f"]).agg(**agg).round(3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--pairs", nargs="*", default=[], help="src:tgt (cross-dataset)")
    ap.add_argument("--graded", nargs="*", default=[], help="datasets for the within-dataset shift")
    ap.add_argument("--judge", default="large", choices=["self", "large"])
    ap.add_argument("--seeds", type=int, default=50)
    ap.add_argument("--budgets", type=float, nargs="+", default=[0.5, float("inf")])
    args = ap.parse_args()
    cfg = load_config(args.config)
    pc = cfg["pod"]
    print("path design:", load_design())
    jobs = []
    for pair in args.pairs:
        s_ds, t_ds = pair.split(":")
        dfs = [pd.read_parquet(work_path(d, "signals.parquet")) for d in (s_ds, t_ds)]
        common = [c_ for c_ in dfs[0].columns if c_ in dfs[1].columns]
        df = pd.concat([dfs[0][common], dfs[1][common]], ignore_index=True)
        costs = pd.read_json(work_path(s_ds, "costs.json"), typ="series").to_dict()
        is_b = np.r_[np.zeros(len(dfs[0]), bool), np.ones(len(dfs[1]), bool)]
        eps = [0.25] if t_ds.startswith("nq") else [0.2]
        jobs.append((f"cross_{s_ds}__to__{t_ds}_{args.judge}", df, costs, is_b, eps, f"{s_ds} -> {t_ds}"))
    for ds in args.graded:
        df = pd.read_parquet(work_path(ds, "signals.parquet"))
        costs = pd.read_json(work_path(ds, "costs.json"), typ="series").to_dict()
        is_b, label = groups(df, ds)
        eps = [0.25] if ds.startswith("nq") else [0.2]
        jobs.append((f"graded_{ds}_{args.judge}", df, costs, is_b, eps, f"{ds}: B = {label}"))
    for tag, df, costs, is_b, eps, desc in jobs:
        F0, F1, _ = feature_groups(df, args.judge)
        feats = {"s0": F0, "s01": F0 + [c_ for c_ in F1 if c_ != "refusal"]}
        print(
            f"[shift guard {tag}] {desc}; |A|={int((~is_b).sum())} |B|={int(is_b.sum())}; features s0={len(F0)} "
            f"s01={len(feats['s01'])}"
        )
        rows, t0 = [], time.time()
        for s in range(args.seeds):
            rows += run_seed(df, costs, is_b, args.judge, pc, cfg["seed"] + s, eps, args.budgets, pc["delta"], feats)
            if s == 0 or (s + 1) % 10 == 0:
                print(f"  seed {s + 1}/{args.seeds} ({time.time() - t0:.0f}s)", flush=True)
        outdir = RESULTS / "shift_guard" / tag
        outdir.mkdir(parents=True, exist_ok=True)
        r = pd.DataFrame(rows)
        r.to_json(outdir / "rows.json", orient="records")
        save_json({"tag": tag, "desc": desc, "alpha": ALPHA, "F_GRID": F_GRID, "W_GRID": W_GRID}, outdir / "meta.json")
        s_ = summarise(r)
        print(s_.loc[("pod_menu")].to_string())


if __name__ == "__main__":
    main()
