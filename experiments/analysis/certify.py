"""Certify PoD and every baseline over eps x budget on random re-splits of one signal table.

    python experiments/analysis/certify.py --datasets nq_w18 --judge large

Writes results/<tag>/seed_results.json and diagnostics.json.
"""

from __future__ import annotations

import argparse
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from pod.certify import evaluate, fixed_sequence_certify
from pod.rag.io import RESULTS, load_config, load_design, save_json, work_path
from pod.rag.replay import build_seed

warnings.filterwarnings("ignore")


def ece(p, y, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    e, n = 0.0, len(p)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & (p < hi) if hi < 1 else (p >= lo) & (p <= hi)
        if m.any():
            e += m.sum() / n * abs(p[m].mean() - y[m].mean())
    return float(e)


def safe_auc(y, s):
    try:
        return float(roc_auc_score(y, s))
    except ValueError:
        return float("nan")


def stage_reach(cost_col, c):
    """Shares of queries that paid generation, NLI and the judge, decoded from per-query cost."""
    gen = cost_col > c["c0"] + 1e-9
    rem = cost_col - c["c0"] - c["c_gen"] * gen
    nli = gen & (rem >= c["c1"] + c["c2"] - 1e-6)
    judge = gen & (rem >= c["c1"] + c["c2"] + c["c3"] - 1e-6)
    return float(gen.mean()), float(nli.mean()), float(judge.mean())


def violation_adj(ev, eps, B):
    """Violation beyond test-split sampling noise (one-sided 95% for risk, 2% for cost)."""
    return int((ev["risk"] > eps + 1.645 * np.sqrt(eps * (1 - eps) / max(ev["n_acc"], 1))) or (ev["cost"] > B * 1.02))


def run_seed(df, costs, regime, pc, seed, rerank="none", n_cal=None, methods=None, raw_judge=False):
    b = build_seed(df, costs, regime, pc, seed, rerank=rerank, methods=methods, raw_judge=raw_judge)
    tr, tu, ca, te = b["parts"]
    if n_cal:
        ca = ca[:n_cal]
    y, refusal, p, p_se, c, c_aj, pols, disp = (
        b[k] for k in ("y", "refusal", "p", "p_se", "c", "c_aj", "pols", "disp")
    )
    c_se_extra = b["c_se"]

    B_rel = np.concatenate([np.linspace(0.1, 1.0, pc["n_budgets"]), [np.inf]])
    delta = pc["delta"]
    out = []
    for name, (A, cost, judged, params) in pols.items():
        c_max = float(cost.max())
        # nuisance slices: every parameter except the answer threshold u
        keys = [tuple(sorted((k, v) for k, v in p.items() if k != "u")) for p in params]
        groups = pd.factorize(pd.Series(keys).astype(str))[0]
        u_vals = np.array([p["u"] for p in params])
        for eps in pc["eps"]:
            for br in B_rel:
                B = br * c_aj
                res = fixed_sequence_certify(
                    A[tu], y[tu], cost[tu], A[ca], y[ca], cost[ca], eps, B, c_max, delta, groups=groups, u=u_vals
                )
                sel = res["selected"]
                ev = evaluate(A[te], y[te], cost[te], c["c0"], sel, c_abstain=c["c0"])
                g_, n_, j_ = stage_reach(cost[te][:, sel], c) if sel is not None else (0.0, 0.0, 0.0)
                ev.update(
                    {
                        "method": name,
                        "eps": eps,
                        "B_rel": float(br),
                        "seed": seed,
                        "gen_rate": g_,
                        "nli_rate": n_,
                        "judge_reach": j_,
                        "judge_rate": float(judged[te, sel].mean()) if sel is not None else 0.0,
                        "cost_rel": ev["cost"] / c_aj,
                        "n_certified": res["n_certified"],
                        "path_len": res["path_len"],
                        "tune_best_cov": res["tune_best_cov"],
                        "first_p_cal": res["p_cal_path"][0] if res["p_cal_path"] else None,
                        "violation": int((ev["risk"] > eps) or (ev["cost"] > B)),
                        "violation_adj": violation_adj(ev, eps, B),
                        "params": params[sel] if sel is not None else None,
                    }
                )
                out.append(ev)
            # simultaneous budgets: each finite budget at level delta / n_budgets; the operating point
            # at B is the best candidate certified at any budget <= B
            if name in ("pod_menu", "pod_band", "fixed_bands"):
                fin = [br for br in B_rel if np.isfinite(br)]
                d_sim = delta / len(fin)
                cert_pool = []
                for br in fin:
                    B = br * c_aj
                    res = fixed_sequence_certify(
                        A[tu], y[tu], cost[tu], A[ca], y[ca], cost[ca], eps, B, c_max, d_sim, groups=groups, u=u_vals
                    )
                    cert_pool += [(br, i) for i in res["certified"]]
                    cands = [i for _, i in cert_pool]
                    sel = None
                    if cands:
                        cov_c = A[ca][:, cands].mean(0)
                        cst_c = cost[ca][:, cands].mean(0)
                        tied = np.where(cov_c >= cov_c.max() - 1e-9)[0]
                        sel = cands[int(tied[np.argmin(cst_c[tied])])]
                    ev = evaluate(A[te], y[te], cost[te], c["c0"], sel, c_abstain=c["c0"])
                    ev.update(
                        {
                            "method": name + "+sim",
                            "eps": eps,
                            "B_rel": float(br),
                            "seed": seed,
                            "judge_rate": float(judged[te, sel].mean()) if sel is not None else 0.0,
                            "cost_rel": ev["cost"] / c_aj,
                            "n_certified": len(cands),
                            "path_len": res["path_len"],
                            "tune_best_cov": res["tune_best_cov"],
                            "first_p_cal": None,
                            "violation": int((ev["risk"] > eps) or (ev["cost"] > B)),
                            "violation_adj": violation_adj(ev, eps, B),
                            "params": params[sel] if sel is not None else None,
                        }
                    )
                    out.append(ev)
        # uncalibrated control: best tune-feasible candidate, no test
        if name == "fixed_bands":
            for eps in pc["eps"]:
                for br in B_rel:
                    B = br * c_aj
                    cov_t = A[tu].mean(0)
                    n_acc = A[tu].sum(0)
                    risk_t = np.where(n_acc > 0, (A[tu] & (y[tu][:, None] == 0)).sum(0) / np.maximum(n_acc, 1), 1)
                    cost_t = cost[tu].mean(0)
                    feas = (risk_t <= eps) & (cost_t <= B)
                    score = np.where(feas, cov_t - 1e-6 * cost_t / c_aj, -1)
                    sel = int(np.argmax(score)) if feas.any() else None
                    ev = evaluate(A[te], y[te], cost[te], c["c0"], sel, c_abstain=c["c0"])
                    ev.update(
                        {
                            "method": "uncalibrated_cascade",
                            "eps": eps,
                            "B_rel": float(br),
                            "seed": seed,
                            "judge_rate": float(judged[te, sel].mean()) if sel is not None else 0.0,
                            "cost_rel": ev["cost"] / c_aj,
                            "n_certified": -1,
                            "path_len": -1,
                            "violation": int((ev["risk"] > eps) or (ev["cost"] > B)),
                            "violation_adj": violation_adj(ev, eps, B),
                            "params": params[sel] if sel is not None else None,
                        }
                    )
                    out.append(ev)

    diag = {
        "seed": seed,
        "n_train": len(tr),
        "n_tune": len(tu),
        "n_cal": len(ca),
        "n_test": len(te),
        "base_accuracy_test": float(y[te].mean()),
        "refusal_rate": float(refusal.mean()),
        "c_always_judge_ms": c_aj,
        "c_se_total_ms": c["c0"] + c["c_gen"] + c_se_extra,
        **disp,
    }
    for k in range(4):
        diag[f"auroc_p{k}"] = safe_auc(y[te], p[k][te])
        diag[f"ece_p{k}"] = ece(p[k][te], y[te])
    diag["auroc_p_se"] = safe_auc(y[te], p_se[te])
    diag["auroc_p_se_stack"] = safe_auc(y[te], b["p_se_stack"][te])
    diag["n_se_samples"] = b["n_se"]
    diag["c_se_ms"] = b["c_se"]
    for k_, v_ in c.items():
        diag[f"cost_{k_}"] = v_
    diag["auroc_judge_raw"] = safe_auc(y[te], b["judge_raw"][te])
    diag["rerank"] = rerank
    # martingale check: E[p3 | p0 bin] against p0 on test
    bins = np.digitize(p[0][te], np.linspace(0, 1, 11)) - 1
    dev = [abs(p[3][te][bins == b].mean() - p[0][te][bins == b].mean()) for b in range(10) if (bins == b).sum() >= 20]
    diag["martingale_absdev_03"] = float(np.mean(dev)) if dev else float("nan")
    return out, diag


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--datasets", nargs="*", default=None)
    ap.add_argument("--judge", default="large", choices=["self", "large"])
    ap.add_argument("--seeds", type=int, default=None)
    ap.add_argument(
        "--rerank",
        default="none",
        choices=["none", "ce", "bge", "both"],
        help="add reranker features and their cost to stage 0",
    )
    ap.add_argument("--delta", type=float, default=None, help="override pod.delta")
    ap.add_argument("--n-cal", type=int, default=None, help="use only the first n calibration queries")
    ap.add_argument("--eps", type=float, nargs="*", default=None, help="override pod.eps")
    ap.add_argument("--methods", nargs="*", default=None, help="subset of methods (default: all)")
    ap.add_argument("--suffix", default="", help="appended to the result tag, e.g. _d0.05")
    ap.add_argument("--raw-judge", action="store_true", help="stage 3 = raw judge score (no stage-3 scorer)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    print("path design:", load_design())
    pc = dict(cfg["pod"])
    if args.delta is not None:
        pc["delta"] = args.delta
    if args.eps:
        pc["eps"] = args.eps
    n_seeds = args.seeds or pc["seeds"]
    for ds in args.datasets or cfg["datasets"]:
        df = pd.read_parquet(work_path(ds, "signals.parquet"))
        costs = pd.read_json(work_path(ds, "costs.json"), typ="series").to_dict()
        if f"c3_{args.judge}" not in costs:
            print(f"[{ds}] no judge '{args.judge}' logged; skipping")
            continue
        if args.rerank != "none" and not any(c.startswith("s0_ce_") or c.startswith("s0_bge_") for c in df.columns):
            print(f"[{ds}] no reranker features in signals.parquet; skipping")
            continue
        tag = (
            f"{ds}_{args.judge}"
            + ("" if args.rerank == "none" else f"_rr-{args.rerank}")
            + ("_rawjudge" if args.raw_judge else "")
            + args.suffix
        )
        print(f"[{tag}] n={len(df)} seeds={n_seeds}")
        rows, diags, t0 = [], [], time.time()
        for s in range(n_seeds):
            r, d = run_seed(
                df,
                costs,
                args.judge,
                pc,
                cfg["seed"] + s,
                args.rerank,
                n_cal=args.n_cal,
                methods=args.methods,
                raw_judge=args.raw_judge,
            )
            d.update({"delta": pc["delta"], "n_cal_used": args.n_cal or d["n_cal"]})
            rows += r
            diags.append(d)
            if s == 0 or (s + 1) % 5 == 0:
                print(
                    f"  seed {s + 1}/{n_seeds} done ({time.time() - t0:.0f}s)  "
                    f"AUROC p0..p3 = {[round(d[f'auroc_p{k}'], 3) for k in range(4)]}"
                )
        outdir = RESULTS / tag
        outdir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_json(outdir / "seed_results.json", orient="records")
        save_json(diags, outdir / "diagnostics.json")
        print(f"  wrote {outdir}")


if __name__ == "__main__":
    main()
