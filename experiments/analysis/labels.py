"""Label-efficient certification: coverage against the number of calibration labels.

Variants: random labels (exact binomial or betting), acceptance-targeted labels, uncertainty sampling with
IPW, and prediction-powered tests. Tune uses gold labels or judge pseudo-labels.

Writes results/labels/<tag>/rows.json.
"""

from __future__ import annotations

import argparse
import time
import warnings
from functools import lru_cache

import numpy as np
import pandas as pd

from pod.certify import build_path, sequential_test
from pod.ppi import (
    cost_pass,
    fidelity_pass,
    ppi_lambda,
    risk_pass_betting,
    risk_pass_binom,
    risk_pass_ipw,
    risk_pass_ppi,
)
from pod.rag.io import RESULTS, load_config, load_design, save_json, work_path
from pod.rag.replay import build_seed
from pod.rag.results import load_results, main_eps

warnings.filterwarnings("ignore")
WH = ["what", "how", "who", "when"]


def make_groups(df, ds):
    base = ds.split("__")[0]
    if base == "hotpotqa" and "qtype" in df.columns:
        return df["qtype"].fillna("other").to_numpy()
    if base == "popqa" and "s_pop" in df.columns:
        q = df["s_pop"].rank(pct=True).to_numpy()
        return np.where(q < 1 / 3, "tail", np.where(q < 2 / 3, "mid", "head"))
    w = df["question"].str.lower().str.extract(r"\b(" + "|".join(WH) + r")\b", expand=False).fillna("other")
    return w.to_numpy()


@lru_cache(maxsize=None)
def setting_eps(tag):
    """Main eps of the setting, from its certification run."""
    return main_eps(load_results(tag))


def run_seed(df, costs, ds, regime, pc, ac, seed, rerank, tune_modes, delta):
    other = "self" if regime == "large" else "large"
    b = build_seed(
        df, costs, regime, pc, seed, rerank=rerank, split=ac["split"], methods=ac["methods"], alt_judges=(other,)
    )
    tr, tu, pool, te = b["parts"]
    y, p, c, c_aj, u_grid = b["y"], b["p"], b["c"], b["c_aj"], b["u_grid"]
    tag = f"{ds}_{regime}"
    eps = setting_eps(tag)
    groups = make_groups(df, ds)
    rng = np.random.default_rng(seed + 1000)
    lab_order = pool[rng.permutation(len(pool))]
    preds = {"ppi_judge": 1 - p[3], "ppi_cheap": 1 - p[2]}
    if other in b["p3_alt"]:
        preds["ppi_audit"] = 1 - b["p3_alt"][other]
    # always-judge acceptance per u (fidelity reference)
    A_aj = b["pols"]["always_judge"][0]
    u_to_col = {round(float(u), 4): i for i, u in enumerate(u_grid)}
    out = []
    for name, (A, cost, judged, params) in b["pols"].items():
        c_max = float(cost.max())
        keys = [tuple(sorted((k, v) for k, v in q.items() if k != "u")) for q in params]
        gid = pd.factorize(pd.Series(keys).astype(str))[0]
        u_vals = np.array([q["u"] for q in params])
        ref_col = np.array([u_to_col[round(float(u), 4)] for u in u_vals])
        for tmode in tune_modes:
            y_tu = y[tu].astype(float) if tmode == "gold" else p[3][tu]
            for br in ac["budgets"]:
                B = br * c_aj
                for n in ac["n_labels"]:
                    path, info = build_path(A[tu], y_tu, cost[tu], eps, B, c_max, delta, gid, u_vals, n_cal=n)
                    if not path:
                        S = np.zeros(len(pool), dtype=bool)
                    else:
                        S = A[pool][:, path].any(1)
                    S_set = set(pool[S].tolist())
                    lab_rand = lab_order[:n]
                    lab_targ = np.array([i for i in lab_order if i in S_set][:n], dtype=int)
                    # uncertainty sampling: inclusion probability rises towards u_ref, mixed 50/50 with
                    # uniform so the Horvitz-Thompson range stays bounded
                    N_pool = len(pool)
                    u_ref = u_vals[max(path, key=lambda i: A[tu][:, i].mean())] if path else 0.5
                    wgt = np.exp(-np.abs(p[3][pool] - u_ref) / 0.1)
                    pi_unc = np.minimum(1.0, n * (0.5 * wgt / wgt.sum() + 0.5 / N_pool))
                    I_unc = rng.random(N_pool) < pi_unc
                    pi_tgt = np.where(S, min(1.0, n / max(S.sum(), 1)), 0.0)
                    I_tgt = rng.random(N_pool) < pi_tgt
                    variants = ["binom", "betting", "targeted", "uncert_naive", "uncert_ipw", "targeted_ipw"] + list(
                        preds
                    )
                    ext = n in (300, max(ac["n_labels"]))
                    if ext:
                        variants += ["binom+fid", "targeted+fid", "binom+group", "targeted+group"]
                    for var in variants:
                        if var.startswith("uncert"):
                            lab = pool[I_unc]
                        elif var == "targeted_ipw":
                            lab = pool[I_tgt]
                        elif var.startswith("targeted"):
                            lab = lab_targ
                        else:
                            lab = lab_rand
                        if len(lab) == 0:
                            lab = lab_rand[:0]
                        yl = y[lab]

                        def pass_fn(idx, var=var, lab=lab, yl=yl):
                            idx = list(idx)
                            Al, Ap = A[lab][:, idx], A[pool][:, idx]
                            ok = cost_pass(cost[pool][:, idx], B, c_max, delta)
                            base = var.split("+")[0]
                            if base in ("binom", "targeted"):
                                if var.endswith("+group"):
                                    r = np.ones(len(idx), dtype=bool)
                                    for gname in np.unique(groups[pool]):
                                        m = groups[lab] == gname
                                        r &= risk_pass_binom(Al[m], yl[m], eps, delta)
                                else:
                                    r = risk_pass_binom(Al, yl, eps, delta)
                            elif base == "betting":
                                r = risk_pass_betting(Al, yl, eps, delta)
                            elif base == "uncert_naive":  # invalid control: ignores the sampling design
                                r = risk_pass_binom(Al, yl, eps, delta)
                            elif base in ("uncert_ipw", "targeted_ipw"):
                                I_ = I_unc if base == "uncert_ipw" else I_tgt
                                pi_ = pi_unc if base == "uncert_ipw" else pi_tgt
                                r = risk_pass_ipw(I_.astype(float), pi_, Ap, y[pool], eps, delta)
                            else:
                                eh = preds[base]
                                if tmode == "gold":
                                    lam = ppi_lambda(A[tu][:, idx], y[tu], eh[tu], len(lab), len(pool))
                                else:  # no gold tune: weight from scorer-train rows
                                    lam = ppi_lambda(A[tr][:, idx], y[tr], eh[tr], len(lab), len(pool))
                                r = risk_pass_ppi(Al, yl, eh[lab], Ap, eh[pool], eps, delta, lam, ac["ppi_frac_f"])
                            ok &= r
                            if var.endswith("+fid"):
                                D = A[pool][:, idx] != A_aj[pool][:, ref_col[idx]]
                                ok &= fidelity_pass(D, ac["eta"], delta)
                            return ok

                        cert = sequential_test(path, pass_fn, delta) if len(lab) else []
                        sel = None
                        if cert:
                            cov_p = A[pool][:, cert].mean(0)
                            cst_p = cost[pool][:, cert].mean(0)
                            tied = np.where(cov_p >= cov_p.max() - 1e-9)[0]
                            sel = cert[int(tied[np.argmin(cst_p[tied])])]
                        row = {
                            "method": name,
                            "variant": var,
                            "tune": tmode,
                            "n_labels": n,
                            "labels_used": len(lab),
                            "B_rel": float(br),
                            "eps": eps,
                            "seed": seed,
                            "n_certified": len(cert),
                            "path_len": len(path),
                            "S_share": float(S.mean()),
                        }
                        if sel is None:
                            row.update(
                                {
                                    "coverage": 0.0,
                                    "risk": 0.0,
                                    "cost_rel": c["c0"] / c_aj,
                                    "abstain_all": 1,
                                    "violation_adj": 0,
                                    "disagree": float("nan"),
                                    "cov_ratio_aj": 0.0,
                                    "worst_group_risk": 0.0,
                                    "worst_group": None,
                                }
                            )
                        else:
                            a = A[te, sel]
                            n_acc = int(a.sum())
                            risk = float((a & (y[te] == 0)).sum() / n_acc) if n_acc else 0.0
                            cst = float(cost[te, sel].mean())
                            band = 1.645 * np.sqrt(eps * (1 - eps) / max(n_acc, 1))
                            ref = A_aj[te, ref_col[sel]]
                            gr = {}
                            for gname in np.unique(groups[te]):
                                m = (groups[te] == gname) & a
                                if m.sum() >= 20:
                                    gr[gname] = float((y[te][m] == 0).mean())
                            wg = max(gr, key=gr.get) if gr else None
                            row.update(
                                {
                                    "coverage": float(a.mean()),
                                    "risk": risk,
                                    "cost_rel": cst / c_aj,
                                    "abstain_all": 0,
                                    "violation_adj": int(risk > eps + band or cst > 1.02 * B),
                                    "disagree": float((a != ref).mean()),
                                    "cov_ratio_aj": float(a.mean() / max(ref.mean(), 1e-9)),
                                    "worst_group_risk": gr.get(wg, 0.0) if wg else 0.0,
                                    "worst_group": wg,
                                    "params": params[sel],
                                }
                            )
                        out.append(row)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--datasets", nargs="*", default=None)
    ap.add_argument("--judge", default="large", choices=["self", "large"])
    ap.add_argument("--rerank", default="none", choices=["none", "ce", "bge", "both"])
    ap.add_argument("--seeds", type=int, default=None)
    ap.add_argument("--tune", nargs="*", default=["gold", "pseudo"])
    args = ap.parse_args()
    cfg = load_config(args.config)
    print("path design:", load_design())
    pc, ac = cfg["pod"], cfg["labels"]
    n_seeds = args.seeds or ac["seeds"]
    for ds in args.datasets or cfg["datasets"]:
        df = pd.read_parquet(work_path(ds, "signals.parquet"))
        costs = pd.read_json(work_path(ds, "costs.json"), typ="series").to_dict()
        if f"c3_{args.judge}" not in costs:
            print(f"[{ds}] judge {args.judge} not logged; skipping")
            continue
        if args.rerank != "none" and not any(c.startswith(("s0_ce_", "s0_bge_")) for c in df.columns):
            print(f"[{ds}] no reranker features; skipping")
            continue
        tag = f"{ds}_{args.judge}" + ("" if args.rerank == "none" else f"_rr-{args.rerank}")
        print(f"[labels {tag}] n={len(df)} seeds={n_seeds}")
        rows, t0 = [], time.time()
        for s in range(n_seeds):
            rows += run_seed(df, costs, ds, args.judge, pc, ac, cfg["seed"] + s, args.rerank, args.tune, pc["delta"])
            print(f"  seed {s + 1}/{n_seeds} ({time.time() - t0:.0f}s)", flush=True)
        outdir = RESULTS / "labels" / tag
        outdir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_json(outdir / "rows.json", orient="records")
        save_json({"eps": setting_eps(f"{ds}_{args.judge}"), "delta": pc["delta"]}, outdir / "meta.json")
        print(f"  wrote {outdir}")


if __name__ == "__main__":
    main()
