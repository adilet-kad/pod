"""Cross-dataset shift: deploy a source certificate on a target and re-certify with target labels.

    python experiments/analysis/shift.py --pairs nq_w18:popqa_w18 --judge large

Writes results/shift/<src>__to__<tgt>_<judge>/rows.json.
"""

from __future__ import annotations

import argparse
import time
import warnings

import numpy as np
import pandas as pd

from pod.certify import build_path, fixed_sequence_certify, sequential_test
from pod.ppi import cost_pass, risk_pass_binom
from pod.rag.io import RESULTS, load_config, load_design, save_json, work_path
from pod.rag.replay import build_seed

warnings.filterwarnings("ignore")
METHODS = ["pod_menu", "always_judge", "cheap_stack", "stage1_only"]


def test_metrics(A, y, cost, sel, eps, B, c_aj, c0):
    if sel is None:
        return {
            "coverage": 0.0,
            "risk": 0.0,
            "cost_rel": c0 / c_aj,
            "abstain_all": 1,
            "violation_adj": 0,
            "risk_viol": 0,
            "cost_viol": 0,
        }
    a = A[:, sel]
    n_acc = int(a.sum())
    risk = float((a & (y == 0)).sum() / n_acc) if n_acc else 0.0
    cst = float(cost[:, sel].mean())
    rv = int(risk > eps + 1.645 * np.sqrt(eps * (1 - eps) / max(n_acc, 1)))
    cv = int(cst > 1.02 * B)
    return {
        "coverage": float(a.mean()),
        "risk": risk,
        "cost_rel": cst / c_aj,
        "abstain_all": 0,
        "violation_adj": int(rv or cv),
        "risk_viol": rv,
        "cost_viol": cv,
    }


def pick(cert, A_ref, cost_ref):
    if not cert:
        return None
    cov = A_ref[:, cert].mean(0)
    cst = cost_ref[:, cert].mean(0)
    tied = np.where(cov >= cov.max() - 1e-9)[0]
    return cert[int(tied[np.argmin(cst[tied])])]


def certify_on_target(A, cost, y, p3_path, ptune, pcal, teT, eps, B, c_max, c_aj, c0, gid, u_vals, n, delta, rng):
    """Path chosen on the target pseudo-tune split with pseudo-labels p3_path (no gold); risk certified with n
    acceptance-targeted gold labels from pcal; cost certified label-free on pcal. Returns test metrics on teT."""
    path, _ = build_path(A[ptune], p3_path[ptune], cost[ptune], eps, B, c_max, delta, gid, u_vals, n_cal=n)
    if not path:
        return test_metrics(A[teT], y[teT], cost[teT], None, eps, B, c_aj, c0)
    S = A[pcal][:, path].any(1)
    cand = pcal[S]
    lab = cand[rng.permutation(len(cand))[:n]]
    yl = y[lab]

    def pass_fn(idx):
        idx = list(idx)
        return cost_pass(cost[pcal][:, idx], B, c_max, delta) & risk_pass_binom(A[lab][:, idx], yl, eps, delta)

    cert = sequential_test(path, pass_fn, delta) if len(lab) else []
    return test_metrics(A[teT], y[teT], cost[teT], pick(cert, A[pcal], cost[pcal]), eps, B, c_aj, c0)


def run_seed(df, costs, n_src, regime, pc, seed, eps_list, budgets, n_labels, delta):
    rng = np.random.default_rng(seed)
    src = rng.permutation(n_src)
    tgt = n_src + rng.permutation(len(df) - n_src)
    cut = (np.cumsum([0.3, 0.15, 0.3]) * n_src).astype(int)
    trS, tuS, caS, teS = np.split(src, cut)
    nT = len(tgt)
    # target: adaptation split (scorers retrained here, gold never read in the pseudo mode),
    # pseudo-tune, label pool, test
    cutT = (np.cumsum([0.3, 0.15, 0.2]) * nT).astype(int)
    adT, ptune, pcal, teT = np.split(tgt, cutT)
    b = build_seed(df, costs, regime, pc, seed, methods=METHODS, parts=[trS, tuS, caS, teS, adT, ptune, pcal, teT])
    y, p, c, c_aj = b["y"], b["p"], b["c"], b["c_aj"]
    # gold-free adaptation: source-trained p3 binarised at the quantile matching its mean, then every
    # scorer is retrained on the target adaptation split with these pseudo-labels
    p3_src = p[3]
    thr = np.quantile(p3_src[tgt], 1 - float(p3_src[tgt].mean()))
    df_pseudo = df.copy()
    df_pseudo["y"] = (p3_src >= thr).astype(int)
    b_ps = build_seed(df_pseudo, costs, regime, pc, seed, methods=METHODS, parts=[adT, ptune, pcal, teT])
    # oracle: scorers retrained on the target adaptation split with gold labels
    b_or = build_seed(df, costs, regime, pc, seed, methods=METHODS, parts=[adT, ptune, pcal, teT])
    out = []
    for name in b["pols"]:
        A, cost, judged, params = b["pols"][name]
        c_max = float(cost.max())
        keys = [tuple(sorted((k, v) for k, v in q.items() if k != "u")) for q in params]
        gid = pd.factorize(pd.Series(keys).astype(str))[0]
        u_vals = np.array([q["u"] for q in params])
        variants = {"src_scorers": (b, A, cost, gid, u_vals, c_max)}
        for lab_, bb in (("adapt_pseudo", b_ps), ("adapt_gold", b_or)):
            A2, cost2, _, params2 = bb["pols"][name]
            k2 = [tuple(sorted((k, v) for k, v in q.items() if k != "u")) for q in params2]
            variants[lab_] = (
                bb,
                A2,
                cost2,
                pd.factorize(pd.Series(k2).astype(str))[0],
                np.array([q["u"] for q in params2]),
                float(cost2.max()),
            )
        for eps in eps_list:
            for br in budgets:
                B = br * c_aj
                base = {"method": name, "eps": eps, "B_rel": float(br), "seed": seed}
                res = fixed_sequence_certify(
                    A[tuS], y[tuS], cost[tuS], A[caS], y[caS], cost[caS], eps, B, c_max, delta, groups=gid, u=u_vals
                )
                sel = res["selected"]
                out.append(
                    {
                        **base,
                        "mode": "in_domain",
                        "n_labels": len(tuS) + len(caS),
                        **test_metrics(A[teS], y[teS], cost[teS], sel, eps, B, c_aj, c["c0"]),
                    }
                )
                out.append(
                    {
                        **base,
                        "mode": "naive_transfer",
                        "n_labels": len(tuS) + len(caS),
                        **test_metrics(A[teT], y[teT], cost[teT], sel, eps, B, c_aj, c["c0"]),
                    }
                )
                # target ceiling: target scorers (gold) + full in-domain certification on the target (gold tune)
                bb, A2, cost2, gid2, u2, cm2 = variants["adapt_gold"]
                res2 = fixed_sequence_certify(
                    A2[ptune],
                    y[ptune],
                    cost2[ptune],
                    A2[pcal],
                    y[pcal],
                    cost2[pcal],
                    eps,
                    B,
                    cm2,
                    delta,
                    groups=gid2,
                    u=u2,
                )
                out.append(
                    {
                        **base,
                        "mode": "target_in_domain",
                        "n_labels": len(adT) + len(ptune) + len(pcal),
                        **test_metrics(A2[teT], y[teT], cost2[teT], res2["selected"], eps, B, c_aj, c["c0"]),
                    }
                )
                for n in n_labels:
                    for vname, (bb, A2, cost2, gid2, u2, cm2) in variants.items():
                        m = certify_on_target(
                            A2,
                            cost2,
                            y,
                            bb["p"][3],
                            ptune,
                            pcal,
                            teT,
                            eps,
                            B,
                            cm2,
                            c_aj,
                            c["c0"],
                            gid2,
                            u2,
                            n,
                            delta,
                            rng,
                        )
                        out.append({**base, "mode": f"recert_{vname}", "n_labels": n, **m})
                        if vname == "adapt_pseudo":
                            # the pseudo-trained p3 is over-confident on its own pseudo-labels; order the
                            # path with the source-trained p3 instead
                            m = certify_on_target(
                                A2,
                                cost2,
                                y,
                                p3_src,
                                ptune,
                                pcal,
                                teT,
                                eps,
                                B,
                                cm2,
                                c_aj,
                                c["c0"],
                                gid2,
                                u2,
                                n,
                                delta,
                                rng,
                            )
                            out.append({**base, "mode": "recert_adapt_pseudo_srcpath", "n_labels": n, **m})
                            # and with the pseudo-labels themselves (hard 0/1) as the tune signal
                            m = certify_on_target(
                                A2,
                                cost2,
                                y,
                                df_pseudo["y"].to_numpy().astype(float),
                                ptune,
                                pcal,
                                teT,
                                eps,
                                B,
                                cm2,
                                c_aj,
                                c["c0"],
                                gid2,
                                u2,
                                n,
                                delta,
                                rng,
                            )
                            out.append({**base, "mode": "recert_adapt_pseudo_hardpath", "n_labels": n, **m})
                    # control: source path, random target labels
                    path, _ = build_path(
                        A[tuS], y[tuS].astype(float), cost[tuS], eps, B, c_max, delta, gid, u_vals, n_cal=n
                    )
                    if path:
                        lab = pcal[rng.permutation(len(pcal))[:n]]
                        yl = y[lab]
                        cert = sequential_test(
                            path,
                            lambda idx, lab=lab, yl=yl: (
                                cost_pass(cost[pcal][:, list(idx)], B, c_max, delta)
                                & risk_pass_binom(A[lab][:, list(idx)], yl, eps, delta)
                            ),
                            delta,
                        )
                        sel_r = pick(cert, A[pcal], cost[pcal])
                    else:
                        sel_r = None
                    out.append(
                        {
                            **base,
                            "mode": "recert_random",
                            "n_labels": n,
                            **test_metrics(A[teT], y[teT], cost[teT], sel_r, eps, B, c_aj, c["c0"]),
                        }
                    )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--pairs", nargs="+", required=True, help="src:tgt dataset keys (same generator view)")
    ap.add_argument("--judge", default="large", choices=["self", "large"])
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--eps", type=float, nargs="+", default=[0.2, 0.25])
    ap.add_argument("--budgets", type=float, nargs="+", default=[0.5, float("inf")])
    ap.add_argument("--n-labels", type=int, nargs="+", default=[100, 200, 300])
    args = ap.parse_args()
    cfg = load_config(args.config)
    print("path design:", load_design())
    pc = cfg["pod"]
    for pair in args.pairs:
        s_ds, t_ds = pair.split(":")
        dfs = [pd.read_parquet(work_path(d, "signals.parquet")) for d in (s_ds, t_ds)]
        cs = [pd.read_json(work_path(d, "costs.json"), typ="series").to_dict() for d in (s_ds, t_ds)]
        if any(f"c3_{args.judge}" not in c_ for c_ in cs):
            print(f"[{pair}] judge {args.judge} missing; skipping")
            continue
        common = [c_ for c_ in dfs[0].columns if c_ in dfs[1].columns]
        df = pd.concat([dfs[0][common], dfs[1][common]], ignore_index=True)
        # the policy is priced with the source costs
        costs = cs[0]
        tag = f"{s_ds}__to__{t_ds}_{args.judge}"
        print(f"[shift {tag}] n_src={len(dfs[0])} n_tgt={len(dfs[1])} seeds={args.seeds}")
        rows, t0 = [], time.time()
        for s in range(args.seeds):
            rows += run_seed(
                df,
                costs,
                len(dfs[0]),
                args.judge,
                pc,
                cfg["seed"] + s,
                args.eps,
                args.budgets,
                args.n_labels,
                pc["delta"],
            )
            if s == 0 or (s + 1) % 5 == 0:
                print(f"  seed {s + 1}/{args.seeds} ({time.time() - t0:.0f}s)", flush=True)
        outdir = RESULTS / "shift" / tag
        outdir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_json(outdir / "rows.json", orient="records")
        save_json({"src": s_ds, "tgt": t_ds, "judge": args.judge, "delta": pc["delta"]}, outdir / "meta.json")
        r = pd.DataFrame(rows)
        print(
            r[r.abstain_all == 0]
            .groupby(["mode", "method"])
            .agg(cov=("coverage", "mean"), risk=("risk", "mean"), viol=("violation_adj", "mean"))
            .round(3)
            .to_string()
        )


if __name__ == "__main__":
    main()
