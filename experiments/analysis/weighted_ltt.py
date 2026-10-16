"""Covariate-shift-weighted re-certification with source labels and estimated likelihood ratios.

Writes results/weighted_ltt/<scenario>/rows.json.
"""

from __future__ import annotations

import argparse
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from pod.certify import build_path, evaluate, sequential_test
from pod.ppi import betting_reject, cost_pass
from pod.rag.io import RESULTS, load_config, load_design, save_json, work_path
from pod.rag.replay import build_seed, feature_groups

warnings.filterwarnings("ignore")
METHODS = ["pod_menu", "always_judge"]
F_GRID = [0.0, 0.25, 0.5, 1.0]
W_WINDOW = 240
W_MAX = 10.0
WH = ["who", "when", "what", "where", "how", "which"]


def groups(df, ds):
    if ds.startswith("popqa") and "s_pop" in df.columns:
        return (df["s_pop"] < df["s_pop"].median()).to_numpy(), "tail entities"
    w = df["question"].str.lower().str.extract(r"^(who|when|what|where|how|which)")[0].fillna("other")
    return (w != "who").to_numpy(), "non-'who' questions"


def query_features(df, F0, F1):
    """Label-free features visible for every served query: retrieval statistics, token statistics,
    and the question's first wh-word (one-hot)."""
    X = [np.nan_to_num(df[F0 + [c for c in F1 if c != "refusal"]].to_numpy(dtype=float))]
    first = df["question"].str.lower().str.extract(r"^(\w+)")[0].fillna("")
    X.append(np.column_stack([(first == w).to_numpy(float) for w in WH]))
    return np.hstack(X)


def weighted_risk_pass(A_cal, y_cal, w, eps, delta):
    """Valid test of target selective risk <= eps from source labels with likelihood-ratio weights w."""
    e = (y_cal == 0).astype(float)
    wmax = float(w.max())
    Z = w[:, None] * A_cal * (e[:, None] - eps)
    lo, hi = -eps * wmax, (1 - eps) * wmax
    Zs = (Z - lo) / (hi - lo)
    return betting_reject(Zs, np.full(A_cal.shape[1], -lo / (hi - lo)), delta)


def estimate_w(X, src_fit, tgt_fit, cal):
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.02, max_iter=3000))
    Xf = np.vstack([X[src_fit], X[tgt_fit]])
    yf = np.r_[np.zeros(len(src_fit)), np.ones(len(tgt_fit))]
    clf.fit(Xf, yf)
    p = np.clip(clf.predict_proba(X[cal])[:, 1], 1e-6, 1 - 1e-6)
    w = (p / (1 - p)) * (len(src_fit) / len(tgt_fit))
    w = np.minimum(w, W_MAX)
    return w / w.mean()


def run_seed(df, costs, is_b, Xq, regime, pc, seed, eps_list, budgets, delta, source_all, f_grid, n_test=300):
    """source_all=False: source = group A only, target mixes in group B (support mismatch: cross-dataset).
    source_all=True: source = the dataset's natural mix of A and B, target over-weights B (proportion drift:
    the covariate-shift setting, bounded likelihood ratio)."""
    rng = np.random.default_rng(seed)
    if source_all:
        idx = rng.permutation(len(df))
    else:
        idx = rng.permutation(np.where(~is_b)[0])
    # drift: hold out 40% so that streams up to f = 1 can be drawn without re-using queries
    frac = [0.25, 0.10, 0.25] if source_all else [0.3, 0.15, 0.3]
    cut = (np.cumsum(frac) * len(idx)).astype(int)
    tr, tu, ca, rest = np.split(idx, cut)
    if source_all:
        restA, restB = rest[~is_b[rest]], rest[is_b[rest]]
    else:
        restA, restB = rest, rng.permutation(np.where(is_b)[0])
    hA, hB = len(restA) // 3, len(restB) // 3  # 1/3 window pool, 2/3 test pool
    winA, teA, winB, teB = restA[:hA], restA[hA:], restB[:hB], restB[hB:]
    b = build_seed(df, costs, regime, pc, seed, methods=METHODS, parts=[tr, tu, ca, rest])
    y, c, c_aj = b["y"], b["c"], b["c_aj"]
    pB = float(is_b[ca].mean())

    def mix(poolA, poolB, n, f):
        nb = min(int(round(f * n)), len(poolB))
        na = min(n - nb, len(poolA))
        return np.concatenate([rng.permutation(poolA)[:na], rng.permutation(poolB)[:nb]])

    stream = {}
    for f in f_grid:
        win = rng.permutation(mix(winA, winB, W_WINDOW, f))
        # the unlabelled window fits the domain classifier and serves the label-free cost test
        w_hat = estimate_w(Xq, tu, win, ca)
        g = is_b[ca]
        if source_all and 0 < pB < 1:
            w_true = np.where(g, f / pB, (1 - f) / (1 - pB))  # exact ratio of the drifted mix to the source
            w_true = w_true / w_true.mean()
        else:
            w_true = None  # unbounded (support mismatch)
        te = mix(teA, teB, n_test, f)
        stream[f] = (win, w_hat, w_true, te)
    out = []
    for name, (A, cost, judged, params) in b["pols"].items():
        c_max = float(cost.max())
        keys = [tuple(sorted((k, v) for k, v in q.items() if k != "u")) for q in params]
        gid = pd.factorize(pd.Series(keys).astype(str))[0]
        u_vals = np.array([q["u"] for q in params])
        for eps in eps_list:
            for br in budgets:
                B = br * c_aj
                path, _ = build_path(
                    A[tu], y[tu].astype(float), cost[tu], eps, B, c_max, delta, gid, u_vals, n_cal=len(ca)
                )
                for f, (cost_win, w_hat, w_true, te) in stream.items():
                    base = {
                        "method": name,
                        "eps": eps,
                        "B_rel": float(br),
                        "seed": seed,
                        "f": f,
                        "pB_src": pB,
                        "f_test": float(is_b[te].mean()),
                        "f_win": float(is_b[cost_win].mean()),
                        "n_eff": float(w_hat.sum() ** 2 / (w_hat**2).sum()),
                        "w_max": float(w_hat.max()),
                        "path_len": len(path),
                    }
                    modes = [("naive", np.ones(len(ca)), ca), ("weighted", w_hat, cost_win)]
                    if w_true is not None:
                        modes.append(("oracle_w", w_true, cost_win))
                    for mode, w, cost_ref in modes:
                        sel = None
                        if path:

                            def pass_fn(idx, w=w, cost_ref=cost_ref):
                                idx = list(idx)
                                return cost_pass(cost[cost_ref][:, idx], B, c_max, delta) & weighted_risk_pass(
                                    A[ca][:, idx], y[ca], w, eps, delta
                                )

                            cert = sequential_test(path, pass_fn, delta)
                            sel = cert[int(np.argmax(A[ca][:, cert].mean(0)))] if cert else None
                        if sel is None:
                            out.append(
                                {**base, "mode": mode, "certified": 0, "coverage": 0.0, "risk": 0.0, "violation_adj": 0}
                            )
                            continue
                        ev = evaluate(A[te], y[te], cost[te], c["c0"], sel, c_abstain=c["c0"])
                        band = 1.645 * np.sqrt(eps * (1 - eps) / max(ev["n_acc"], 1))
                        out.append(
                            {
                                **base,
                                "mode": mode,
                                "certified": 1,
                                "coverage": ev["coverage"],
                                "risk": ev["risk"],
                                "violation_adj": int(ev["risk"] > eps + band or ev["cost"] > 1.02 * B),
                            }
                        )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--pairs", nargs="*", default=[])
    ap.add_argument("--graded", nargs="*", default=[])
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
        jobs.append(
            (
                f"cross_{s_ds}__to__{t_ds}_{args.judge}",
                df,
                costs,
                is_b,
                [0.25] if t_ds.startswith("nq") else [0.2],
                False,
                [0.0, 0.25, 0.5, 1.0],
            )
        )
    for ds in args.graded:
        df = pd.read_parquet(work_path(ds, "signals.parquet"))
        costs = pd.read_json(work_path(ds, "costs.json"), typ="series").to_dict()
        is_b, _ = groups(df, ds)
        pB = float(is_b.mean())
        jobs.append(
            (
                f"drift_{ds}_{args.judge}",
                df,
                costs,
                is_b,
                [0.25] if ds.startswith("nq") else [0.2],
                True,
                sorted({round(pB, 2), 0.75, 0.9, 1.0}),
            )
        )
    for tag, df, costs, is_b, eps, source_all, f_grid in jobs:
        F0, F1, _ = feature_groups(df, args.judge)
        Xq = query_features(df, F0, F1)
        print(f"[weighted LTT {tag}] |A|={int((~is_b).sum())} |B|={int(is_b.sum())} features={Xq.shape[1]}")
        rows, t0 = [], time.time()
        for s in range(args.seeds):
            rows += run_seed(
                df, costs, is_b, Xq, args.judge, pc, cfg["seed"] + s, eps, args.budgets, pc["delta"], source_all, f_grid
            )
            if s == 0 or (s + 1) % 10 == 0:
                print(f"  seed {s + 1}/{args.seeds} ({time.time() - t0:.0f}s)", flush=True)
        outdir = RESULTS / "weighted_ltt" / tag
        outdir.mkdir(parents=True, exist_ok=True)
        r = pd.DataFrame(rows)
        r.to_json(outdir / "rows.json", orient="records")
        save_json(
            {"tag": tag, "W_WINDOW": W_WINDOW, "W_MAX": W_MAX, "F_GRID": f_grid, "source_all": source_all},
            outdir / "meta.json",
        )
        print(
            r.groupby(["method", "B_rel", "f", "mode"])
            .agg(
                cert=("certified", "mean"),
                cov=("coverage", "mean"),
                viol=("violation_adj", "mean"),
                n_eff=("n_eff", "mean"),
            )
            .round(3)
            .to_string()
        )


if __name__ == "__main__":
    main()
