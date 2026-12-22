"""Cascaded selective evaluation (Jung et al., 2025) replayed on the logged judge scores.

Two judges, the generator itself (weak) and the 32B model (strong). A query is answered if the weak judge's
confidence is at least lambda_1, otherwise it is escalated and answered if the strong judge's confidence is at
least lambda_2, otherwise the system abstains. Confidence is the judge's P(yes), rank-transformed on the
unlabelled scorer-train split.

  published : thresholds calibrated with their Algorithm 2 (fixed-sequence test per judge at delta / 2 on the
              labelled calibration split); risk guarantee only, the cost is whatever results.
  budgeted  : the same cascade family certified with the two-risk test of this repository at budget B.

    python experiments/posthoc/jung_cascade.py --seeds 100

Writes results/posthoc/jung_cascade/cascade*.csv.
"""

from __future__ import annotations

import argparse
import time
import warnings

import numpy as np
import pandas as pd

from pod.certify import evaluate, fixed_sequence_certify, risk_pvalues
from pod.rag.io import RESULTS, WORK, load_config, load_design, work_path
from pod.rag.replay import build_seed, feature_groups
from pod.rag.results import load_results, main_eps
from pod.scorers import logit, make_scorer

warnings.filterwarnings("ignore")
OUT = RESULTS / "posthoc" / "jung_cascade"
BUDGETS = (0.3, 0.5, 0.7, np.inf)


def rank_on(ref, x):
    r = np.sort(ref)
    return np.clip(np.searchsorted(r, x, side="right") / len(r), 1e-4, 1 - 1e-4)


def calibrate_single(conf, y, eps, delta, grid, n_min):
    """Fixed-sequence test from the largest threshold down; returns the smallest certified threshold or None."""
    lam = None
    started = False
    for g in grid:  # descending
        a = conf >= g
        if not started and a.sum() < n_min:
            continue  # too few accepted queries for any test to pass
        started = True
        p = risk_pvalues(a[:, None], y, eps)[0]
        if p > delta:
            break
        lam = g
    return lam


def cascade_family(w, s, refusal, c, l1_grid, u_grid):
    """Candidates (lambda_1, lambda_2) plus the weak-judge-only and strong-judge-only rules."""
    ok = ~refusal.astype(bool)
    base = c["c0"] + c["c_gen"]
    A, cost, params = [], [], []
    U = u_grid[None, :]
    for l1 in l1_grid:
        a1 = ok & (w >= l1)
        esc = ok & ~a1
        A.append(a1[:, None] | (esc[:, None] & (s[:, None] >= U)))
        cost.append(np.repeat((base + ok * c["c3_weak"] + esc * c["c3"])[:, None], len(u_grid), 1))
        params += [{"u": float(u), "l1": float(l1)} for u in u_grid]
    A.append(ok[:, None] & (w[:, None] >= U))  # weak judge only
    cost.append(np.repeat((base + ok * c["c3_weak"])[:, None], len(u_grid), 1))
    params += [{"u": float(u), "only": "weak"} for u in u_grid]
    A.append(ok[:, None] & (s[:, None] >= U))  # strong judge only
    cost.append(np.repeat((base + ok * c["c3"])[:, None], len(u_grid), 1))
    params += [{"u": float(u), "only": "strong"} for u in u_grid]
    return np.concatenate(A, 1), np.concatenate(cost, 1), params


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=100)
    ap.add_argument("--datasets", nargs="*", default=None)
    ap.add_argument("--out-suffix", default="")
    ap.add_argument(
        "--sa",
        action="store_true",
        help="also use the simulated-annotator confidences in results/posthoc/jung_cascade/<ds>/",
    )
    ap.add_argument(
        "--eps-file", default=None, help="csv with columns tag, eps_main (default: the main eps of results/<tag>)"
    )
    args = ap.parse_args()
    cfg = load_config()
    load_design()
    pc = dict(cfg["pod"])
    delta = pc["delta"]
    u_grid = np.round(np.arange(pc["u_grid"]["start"], pc["u_grid"]["stop"] + 1e-9, pc["u_grid"]["step"]), 4)
    l1_grid = np.round(np.arange(0.30, 0.99, 0.04), 4)
    desc = np.round(np.arange(0.99, 0.0, -0.01), 4)
    eps_main = (
        pd.read_csv(args.eps_file).drop_duplicates("tag").set_index("tag").eps_main.to_dict() if args.eps_file else None
    )
    # default: the ten main settings with both judges logged (post-hoc generators __c and __d are left out)
    datasets = args.datasets or sorted(
        p.parent.name for p in WORK.glob("*/signals.parquet") if not p.parent.name.endswith(("__c", "__d"))
    )
    rows = []
    for ds in datasets:
        tag = f"{ds}_large"
        df = pd.read_parquet(work_path(ds, "signals.parquet"))
        costs = pd.read_json(work_path(ds, "costs.json"), typ="series").to_dict()
        if "p_yes_self" not in df or "p_yes_large" not in df:
            continue
        if eps_main is not None and tag not in eps_main:
            continue
        if eps_main is None and not (RESULTS / tag / "seed_results.json").exists():
            continue
        eps = float(eps_main[tag]) if eps_main is not None else main_eps(load_results(tag))
        sa = None
        if args.sa:
            fs = [OUT / ds / f"judge_sa_{r}.parquet" for r in ("self", "large")]
            if not all(f.exists() for f in fs):
                print(f"[{tag}] no simulated-annotator scores; skipping")
                continue
            sa = pd.read_parquet(fs[0]).merge(pd.read_parquet(fs[1]), on="qid", suffixes=("", "_l"))
            df = df.merge(sa[["qid", "sa_p_yes_self", "sa_p_yes_large", "sa_pool"]], on="qid", how="left")
            df = df[df.sa_pool != 1].dropna(subset=["sa_p_yes_self", "sa_p_yes_large"]).reset_index(drop=True)
            print(f"[{tag}] simulated annotators: {len(df)} queries after removing the in-context examples")
        n_min = int(np.ceil(np.log(delta / 2) / np.log(1 - eps)))
        t0 = time.time()
        for k in range(args.seeds):
            seed = cfg["seed"] + k
            b = build_seed(df, costs, "large", pc, seed, methods=["pod_menu"])
            tr, tu, ca, te = b["parts"]
            y, refusal, c, c_aj = b["y"], b["refusal"], dict(b["c"]), b["c_aj"]
            c["c3_weak"] = costs["c3_self"]
            w = rank_on(df["p_yes_self"].to_numpy(float)[tr], df["p_yes_self"].to_numpy(float))
            s = rank_on(df["p_yes_large"].to_numpy(float)[tr], df["p_yes_large"].to_numpy(float))
            ok = ~refusal.astype(bool)
            w, s = np.where(ok, w, 0.0), np.where(ok, s, 0.0)

            # PoD, as in certify.py
            A, cost, judged, params = b["pols"]["pod_menu"]
            keys = [tuple(sorted((kk, v) for kk, v in p.items() if kk != "u")) for p in params]
            groups = pd.factorize(pd.Series(keys).astype(str))[0]
            u_vals = np.array([p["u"] for p in params])
            for br in BUDGETS:
                res = fixed_sequence_certify(
                    A[tu],
                    y[tu],
                    cost[tu],
                    A[ca],
                    y[ca],
                    cost[ca],
                    eps,
                    br * c_aj,
                    float(cost.max()),
                    delta,
                    groups=groups,
                    u=u_vals,
                )
                ev = evaluate(A[te], y[te], cost[te], c["c0"], res["selected"], c_abstain=c["c0"])
                rows.append(
                    {
                        "tag": tag,
                        "seed": seed,
                        "method": "pod",
                        "B_rel": br,
                        "coverage": ev["coverage"],
                        "risk": ev["risk"],
                        "cost_rel": ev["cost"] / c_aj,
                        "eps": eps,
                    }
                )

            # two confidence choices: the judge's raw P(yes) (their predictive-probability confidence), and a
            # logistic scorer on the free features plus the judge's logit, fitted on the scorer-train split
            F0, F1, _ = feature_groups(df, "large")
            Xf = np.nan_to_num(df[F0 + F1].to_numpy(dtype=float))
            fit = {}
            for name, col in (("weak", "p_yes_self"), ("strong", "p_yes_large")):
                Xj = np.column_stack([Xf, logit(df[col].to_numpy(float))])
                fit[name] = make_scorer(seed).fit(Xj[tr], y[tr]).predict_proba(Xj)[:, 1]
            confs = {"raw": (w, s), "fit": (np.where(ok, fit["weak"], 0.0), np.where(ok, fit["strong"], 0.0))}
            if sa is not None:
                sw = rank_on(df["sa_p_yes_self"].to_numpy(float)[tr], df["sa_p_yes_self"].to_numpy(float))
                ss = rank_on(df["sa_p_yes_large"].to_numpy(float)[tr], df["sa_p_yes_large"].to_numpy(float))
                confs["sa"] = (np.where(ok, sw, 0.0), np.where(ok, ss, 0.0))
            for cname, (cw, cs) in confs.items():
                # cascade, budgeted with the two-risk test
                Aj, cj, pj = cascade_family(cw, cs, refusal, c, l1_grid, u_grid)
                keys = [tuple(sorted((kk, v) for kk, v in p.items() if kk != "u")) for p in pj]
                gj = pd.factorize(pd.Series(keys).astype(str))[0]
                uj = np.array([p["u"] for p in pj])
                for br in BUDGETS:
                    res = fixed_sequence_certify(
                        Aj[tu],
                        y[tu],
                        cj[tu],
                        Aj[ca],
                        y[ca],
                        cj[ca],
                        eps,
                        br * c_aj,
                        float(cj.max()),
                        delta,
                        groups=gj,
                        u=uj,
                    )
                    ev = evaluate(Aj[te], y[te], cj[te], c["c0"], res["selected"], c_abstain=c["c0"])
                    rows.append(
                        {
                            "tag": tag,
                            "seed": seed,
                            "method": f"cascade_budgeted_{cname}",
                            "B_rel": br,
                            "coverage": ev["coverage"],
                            "risk": ev["risk"],
                            "cost_rel": ev["cost"] / c_aj,
                            "eps": eps,
                        }
                    )
                # cascade, as published (Algorithm 2 of Jung et al.): risk only, the whole calibration split labelled
                l1 = calibrate_single(cw[ca], y[ca], eps, delta / 2, desc, n_min)
                rest = ca if l1 is None else ca[cw[ca] < l1]
                l2 = calibrate_single(cs[rest], y[rest], eps, delta / 2, desc, n_min) if len(rest) else None
                a1 = (cw >= l1) if l1 is not None else np.zeros(len(y), bool)
                esc = ok & ~a1
                a2 = esc & ((cs >= l2) if l2 is not None else False)
                acc = a1 | a2
                cq = c["c0"] + c["c_gen"] + ok * c["c3_weak"] + esc * c["c3"]
                n_acc = int(acc[te].sum())
                rows.append(
                    {
                        "tag": tag,
                        "seed": seed,
                        "method": f"cascade_published_{cname}",
                        "B_rel": np.inf,
                        "coverage": float(acc[te].mean()),
                        "risk": float((acc[te] & (y[te] == 0)).sum() / n_acc) if n_acc else 0.0,
                        "cost_rel": float(cq[te].mean() / c_aj),
                        "eps": eps,
                        "weak_frac": float(a1[te].mean()),
                        "labels": int(len(ca)),
                    }
                )
        print(f"[{tag}] eps={eps} {args.seeds} seeds in {time.time() - t0:.0f}s", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / f"cascade{'_sa' if args.sa else ''}{args.out_suffix}.csv", index=False)
    if not rows:
        return
    R = pd.DataFrame(rows)
    R["B_rel"] = R.B_rel.replace(np.inf, 99)
    print(R.groupby(["method", "B_rel"])[["coverage", "risk", "cost_rel"]].mean().round(3))


if __name__ == "__main__":
    main()
