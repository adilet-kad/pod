"""Is the value of a judge call predictable per query? Compares distance, Beta option value and a learned router.

Writes results/router/<tag>.json.
"""

from __future__ import annotations

import argparse
import warnings

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import roc_auc_score

from pod.forecast import BetaForecaster, beta_hinge, hinge
from pod.rag.io import RESULTS, load_config, save_json, work_path
from pod.rag.replay import build_seed

warnings.filterwarnings("ignore")
U = [0.6, 0.7, 0.8]
RATES = [0.2, 0.3]


def recall_at(pred, F, r):
    k = max(1, int(round(r * len(pred))))
    top = np.argsort(-pred)[:k]
    tot = F.sum()
    return float(F[top].sum() / tot) if tot else float("nan"), float(min(1.0, k / tot)) if tot else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--datasets", nargs="*", default=None)
    ap.add_argument("--judge", default="large", choices=["self", "large"])
    ap.add_argument("--rerank", default="none", choices=["none", "ce", "bge", "both"])
    ap.add_argument("--seeds", type=int, default=5)
    args = ap.parse_args()
    cfg = load_config(args.config)
    pc = cfg["pod"]
    for ds in args.datasets or cfg["datasets"]:
        df = pd.read_parquet(work_path(ds, "signals.parquet"))
        costs = pd.read_json(work_path(ds, "costs.json"), typ="series").to_dict()
        if f"c3_{args.judge}" not in costs:
            continue
        if args.rerank != "none" and not any(c.startswith(("s0_ce_", "s0_bge_")) for c in df.columns):
            continue
        tag = f"{ds}_{args.judge}" + ("" if args.rerank == "none" else f"_rr-{args.rerank}")
        rows = []
        for s in range(args.seeds):
            seed = cfg["seed"] + s
            b = build_seed(df, costs, args.judge, pc, seed, rerank=args.rerank, methods=["always_judge"])
            tr, te = b["parts"][0], b["parts"][-1]
            p, po, X = b["p"], b["p_oof"], b["X"]
            for k in (0, 1, 2):
                fc = BetaForecaster(seed).fit(X[k][tr], po[k], po[3])
                nu = fc.nu(X[k], p[k])
                nu_h = np.full_like(nu, np.median(fc.nu(X[k][tr], po[k])))
                for u in U:
                    ug = np.array([u])
                    G = (hinge(p[3], ug) - hinge(p[k], ug))[:, 0]
                    F = ((p[3] >= u) != (p[k] >= u)).astype(int)
                    Gtr = (hinge(po[3], ug) - hinge(po[k], ug))[:, 0]
                    Z = np.column_stack([X[k], p[k], np.abs(p[k] - u)])
                    Ztr = np.column_stack([X[k][tr], po[k], np.abs(po[k] - u)])
                    gbm = HistGradientBoostingRegressor(
                        max_depth=3, max_iter=200, learning_rate=0.05, min_samples_leaf=20, random_state=seed
                    ).fit(Ztr, Gtr)
                    preds = {
                        "distance": -np.abs(p[k] - u),
                        "homosc": (beta_hinge(p[k], nu_h, ug) - hinge(p[k], ug))[:, 0],
                        "beta": (beta_hinge(p[k], nu, ug) - hinge(p[k], ug))[:, 0],
                        "direct": gbm.predict(Z),
                    }
                    for name, pr in preds.items():
                        rec = {
                            "seed": seed,
                            "stage": k,
                            "u": u,
                            "predictor": name,
                            "spearman_G": float(spearmanr(pr[te], G[te]).correlation),
                            "auroc_flip": float(roc_auc_score(F[te], pr[te])) if 0 < F[te].sum() < len(te) else np.nan,
                            "flip_rate": float(F[te].mean()),
                        }
                        for r in RATES:
                            rr, orc = recall_at(pr[te], F[te], r)
                            rec[f"flip_recall@{r}"] = rr
                            rec[f"oracle_recall@{r}"] = orc
                        rows.append(rec)
        R = pd.DataFrame(rows)
        summ = R.groupby(["stage", "predictor"]).mean(numeric_only=True).drop(columns=["seed", "u"]).round(3)
        print(f"[router {tag}]\n{summ.to_string()}")
        outdir = RESULTS / "router"
        outdir.mkdir(parents=True, exist_ok=True)
        R.to_json(outdir / f"{tag}.json", orient="records")
        save_json(summ.reset_index().to_dict(orient="records"), outdir / f"{tag}_summary.json")


if __name__ == "__main__":
    main()
