"""Graded covariate shift within one dataset (PopQA head/tail entities, NQ "who"/other questions).

Writes results/graded_shift/<ds>_<judge>/rows.json.
"""

from __future__ import annotations

import argparse
import time
import warnings

import numpy as np
import pandas as pd

from pod.certify import evaluate, fixed_sequence_certify
from pod.rag.io import RESULTS, load_config, load_design, save_json, work_path
from pod.rag.replay import build_seed

warnings.filterwarnings("ignore")
METHODS = ["pod_menu", "always_judge", "cheap_stack"]
F_GRID = [0.0, 0.25, 0.5, 0.75, 1.0]


def groups(df, ds):
    if ds.startswith("popqa") and "s_pop" in df.columns:
        return (df["s_pop"] < df["s_pop"].median()).to_numpy(), "tail entities"
    w = df["question"].str.lower().str.extract(r"^(who|when|what|where|how|which)")[0].fillna("other")
    return (w != "who").to_numpy(), "non-'who' questions"


def run_seed(df, costs, is_b, regime, pc, seed, eps_list, budgets, delta, n_test=600):
    rng = np.random.default_rng(seed)
    A_idx = rng.permutation(np.where(~is_b)[0])
    B_idx = rng.permutation(np.where(is_b)[0])
    # source splits from group A only; hold out test pools from both groups
    nA = len(A_idx)
    n_te_A = min(n_test, nA // 4)
    teA, restA = A_idx[:n_te_A], A_idx[n_te_A:]
    cut = (np.cumsum([0.3, 0.2]) * len(restA)).astype(int)
    tr, tu, ca = np.split(restA, cut)
    teB = B_idx[: min(n_test, len(B_idx))]
    b = build_seed(df, costs, regime, pc, seed, methods=METHODS, parts=[tr, tu, ca, teA])
    y, c, c_aj = b["y"], b["c"], b["c_aj"]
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
                base = {"method": name, "eps": eps, "B_rel": float(br), "seed": seed, "certified": int(sel is not None)}
                acc_src = float(A[teA, sel].mean()) if sel is not None else 0.0
                for f in F_GRID:
                    nB = int(round(f * n_test))
                    nA_ = n_test - nB
                    te = np.concatenate([teA[: min(nA_, len(teA))], teB[: min(nB, len(teB))]])
                    ev = evaluate(A[te], y[te], cost[te], c["c0"], sel, c_abstain=c["c0"])
                    band = 1.645 * np.sqrt(eps * (1 - eps) / max(ev["n_acc"], 1))
                    out.append(
                        {
                            **base,
                            "f": f,
                            "coverage": ev["coverage"],
                            "risk": ev["risk"],
                            "cost_rel": ev["cost"] / c_aj,
                            "violation_adj": int(
                                sel is not None and (ev["risk"] > eps + band or ev["cost"] > 1.02 * B)
                            ),
                            "acc_change": ev["coverage"] - acc_src,
                        }
                    )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--datasets", nargs="+", required=True)
    ap.add_argument("--judge", default="large", choices=["self", "large"])
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--eps", type=float, nargs="+", default=None)
    ap.add_argument("--budgets", type=float, nargs="+", default=[0.5, float("inf")])
    args = ap.parse_args()
    cfg = load_config(args.config)
    pc = cfg["pod"]
    print("path design:", load_design())
    for ds in args.datasets:
        df = pd.read_parquet(work_path(ds, "signals.parquet"))
        costs = pd.read_json(work_path(ds, "costs.json"), typ="series").to_dict()
        is_b, label = groups(df, ds)
        eps_list = args.eps or [0.2, 0.25]
        print(
            f"[graded shift {ds}_{args.judge}] source = complement of '{label}' ({(~is_b).sum()} queries), "
            f"target group = {label} ({is_b.sum()}), natural share of B = {is_b.mean():.2f}"
        )
        rows, t0 = [], time.time()
        for s in range(args.seeds):
            rows += run_seed(df, costs, is_b, args.judge, pc, cfg["seed"] + s, eps_list, args.budgets, pc["delta"])
            if s == 0 or (s + 1) % 5 == 0:
                print(f"  seed {s + 1}/{args.seeds} ({time.time() - t0:.0f}s)", flush=True)
        outdir = RESULTS / "graded_shift" / f"{ds}_{args.judge}"
        outdir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_json(outdir / "rows.json", orient="records")
        save_json(
            {"ds": ds, "judge": args.judge, "group_B": label, "share_B": float(is_b.mean()), "delta": pc["delta"]},
            outdir / "meta.json",
        )
        r = pd.DataFrame(rows)
        r = r[r.certified == 1]
        print(
            r.groupby(["method", "eps", "f"])
            .agg(
                viol=("violation_adj", "mean"),
                risk=("risk", "mean"),
                cov=("coverage", "mean"),
                dacc=("acc_change", "mean"),
            )
            .round(3)
            .to_string()
        )


if __name__ == "__main__":
    main()
