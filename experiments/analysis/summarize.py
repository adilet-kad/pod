"""Aggregate every certification run into per-setting tables, validity cells and a markdown summary.

    python experiments/analysis/summarize.py [--exclude REGEX] [--out DIR]

Writes settings.csv, validity_cells.csv, labels.csv and SUMMARY.md.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binom, spearmanr

from pod.rag.io import RESULTS
from pod.rag.replay import STATIC
from pod.rag.results import load_results, main_eps

TAG = re.compile(
    r"^(?P<ds>[a-z0-9]+(?:_w18)?)(?:__(?P<gen>[a-z0-9]+))?_(?P<judge>self|large)"
    r"(?:_rr-(?P<rr>[a-z]+))?(?P<suf>_(?:d|ncal)[0-9.]+)?$"
)
BUDGETS = (0.3, 0.5, 0.7)
MAIN = "pod_menu"
CERTIFIED = [
    "pod_menu",
    "pod_band",
    "pod",
    "fixed_bands",
    "ctd_style",
    "random_routing",
    "oracle",
    "pod_onestep",
    "pod_menu+sim",
    "pod_band+sim",
    "fixed_bands+sim",
] + STATIC
SHORT = {
    "stage0_only": "ret",
    "stage1_only": "tok",
    "cheap_stack": "nli",
    "always_judge": "AJ",
    "semantic_entropy": "SE",
    "se_stack": "SE+tok",
}
N_TUNE = 450


def cov_at(r, m, B):
    g = r[(r.method == m) & (np.isclose(r.B_rel, B) if np.isfinite(B) else ~np.isfinite(r.B_rel))]
    return g.set_index("seed").coverage


def ci(x):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return np.nan, np.nan, np.nan
    h = 1.96 * x.std(ddof=1) / np.sqrt(len(x))
    return float(x.mean()), float(x.mean() - h), float(x.mean() + h)


def base_tag(m):
    return f"{m['ds']}" + (f"__{m['gen']}" if m["gen"] else "") + f"_{m['judge']}"


def summarize_tag(tag, r, eps=None):
    """Settings record (None without pod_menu) and validity cells of one result set."""
    m = TAG.match(tag)
    if MAIN not in set(r.method):
        return None, []
    cells = []
    dg = pd.DataFrame(json.load(open(RESULTS / tag / "diagnostics.json")))
    delta = float(dg["delta"].iloc[0]) if "delta" in dg else 0.10
    # a seed that certifies nothing abstains on every query and makes no claim
    for (meth, e, B), g in r[r.method.isin(CERTIFIED)].groupby(["method", "eps", "B_rel"]):
        k, n = int(((g.abstain_all == 0) & (g.violation_adj == 1)).sum()), len(g)
        cells.append(
            {
                "tag": tag,
                "method": meth,
                "eps": e,
                "B": B,
                "rate": k / n,
                "n": n,
                "delta": delta,
                "p": float(binom.sf(k - 1, n, delta)) if k > 0 else 1.0,
            }
        )
    eps = main_eps(r) if eps is None else eps
    re_ = r[np.isclose(r.eps, eps)]
    rec = {
        "tag": tag,
        "ds": m["ds"],
        "gen": m["gen"] or "a",
        "judge": m["judge"],
        "rr": m["rr"] or "none",
        "suffix": m["suf"] or "",
        "eps": eps,
        "delta": delta,
        "seeds": r.seed.nunique(),
        "acc": dg.base_accuracy_test.mean(),
    }
    for k in range(4):
        rec[f"auroc_p{k}"] = dg[f"auroc_p{k}"].mean()
    rec["auroc_se"] = dg.auroc_p_se.mean()
    rec["auroc_se_stack"] = dg.auroc_p_se_stack.mean() if "auroc_p_se_stack" in dg else np.nan
    rec["n_se"] = int(dg.n_se_samples.iloc[0]) if "n_se_samples" in dg else 5
    rec["judge_gap"] = rec["auroc_p3"] - np.nanmax([rec["auroc_p1"], rec["auroc_p2"], rec["auroc_se_stack"]])
    rec["aj_inf"] = cov_at(re_, "always_judge", np.inf).mean()
    if "cost_c_gen" in dg:
        rec["gen_share"] = float((dg.cost_c0 + dg.cost_c_gen).mean() / dg.c_always_judge_ms.mean())
    stat_present = [s for s in STATIC if s in set(re_.method)]
    for B in BUDGETS + (np.inf,):
        key = "inf" if not np.isfinite(B) else B
        pm = cov_at(re_, MAIN, B)
        means = {s: cov_at(re_, s, B).mean() for s in stat_present}
        best = max(means, key=lambda s: (means[s], -STATIC.index(s)))
        env = cov_at(re_, best, B)
        mu, lo, hi = ci((pm - env.reindex(pm.index)).values)
        rec.update(
            {
                f"pod@{key}": pm.mean(),
                f"env@{key}": means[best],
                f"env_m@{key}": best,
                f"gain@{key}": mu,
                f"gain_lo@{key}": lo,
                f"gain_hi@{key}": hi,
            }
        )
        for o in ("pod_band", "fixed_bands", "ctd_style", "se_stack", "pod_menu+sim"):
            if o in set(re_.method) and (np.isfinite(B) or not o.endswith("+sim")):
                rec[f"{o}@{key}"] = cov_at(re_, o, B).mean()
    g = re_[(re_.method == MAIN) & np.isclose(re_.B_rel, 0.5) & (re_.abstain_all == 0)]
    if len(g) and "gen_rate" in g:
        c_aj = dg.c_always_judge_ms.mean()
        rec.update(
            {
                "gen_rate@0.5": g.gen_rate.mean(),
                "nli_rate@0.5": g.nli_rate.mean(),
                "judge_rate@0.5": g.judge_reach.mean(),
                "cost@0.5": g.cost_rel.mean(),
            }
        )
        if "cost_c_gen" in dg:
            rec["save_gen@0.5"] = (1 - g.gen_rate.mean()) * dg.cost_c_gen.mean() / c_aj
            rec["save_nli@0.5"] = (1 - g.nli_rate.mean()) * dg.cost_c2.mean() / c_aj
            rec["save_judge@0.5"] = (1 - g.judge_reach.mean()) * dg.cost_c3.mean() / c_aj
    if "se_stack" in set(re_.method):
        rec["se_minus_pod_max"] = max(
            cov_at(re_, "se_stack", B).mean() - cov_at(re_, MAIN, B).mean() for B in BUDGETS + (np.inf,)
        )
    if "pod_menu+sim" in set(re_.method):
        rec["sim_loss@0.7"] = cov_at(re_, MAIN, 0.7).mean() - cov_at(re_, "pod_menu+sim", 0.7).mean()
    return rec, cells


def settings(tags):
    rows, cells, eps_of = [], [], {}
    for tag in tags:  # sorted: a setting's base tag comes before its variants
        r = load_results(tag)
        base = base_tag(TAG.match(tag))
        if base not in eps_of and (RESULTS / base / "seed_results.json").exists():
            eps_of[base] = main_eps(r if tag == base else load_results(base))
        rec, c = summarize_tag(tag, r, eps_of.get(base))
        cells += c
        if rec is not None:
            rows.append(rec)
    return pd.DataFrame(rows), pd.DataFrame(cells)


def n_at(curve: pd.Series, target: float):
    """Labels at which a coverage curve first reaches target (linear interpolation)."""
    c = curve.sort_index()
    idx, val = c.index.to_numpy(dtype=float), c.to_numpy(dtype=float)
    hit = np.where(val >= target)[0]
    if not len(hit):
        return np.nan
    i = hit[0]
    if i == 0:
        return idx[0]
    x0, x1, y0, y1 = idx[i - 1], idx[i], val[i - 1], val[i]
    return float(x0 + (target - y0) * (x1 - x0) / max(y1 - y0, 1e-12))


def labels(exclude):
    out = []
    ldir = RESULTS / "labels"
    if not ldir.exists():
        return pd.DataFrame()
    for d in sorted(p for p in ldir.iterdir() if (p / "rows.json").exists()):
        if exclude and exclude.search(d.name):
            continue
        r = pd.read_json(d / "rows.json")
        r["B_rel"] = r["B_rel"].astype(float).fillna(np.inf)
        r = r[~np.isfinite(r.B_rel)]
        pt = r.groupby(["tune", "variant", "n_labels"]).coverage.mean()
        if ("gold", "binom") not in pt.index or ("pseudo", "targeted") not in pt.index:
            continue
        plain_c, ours_c = pt.loc[("gold", "binom")], pt.loc[("pseudo", "targeted")]
        target = plain_c.iloc[-1] - 0.01
        n_plain, n_ours = n_at(plain_c, target), n_at(ours_c, target)
        s_bar = r[(r.tune == "pseudo") & (r.variant == "targeted")].S_share.mean()
        rec = {
            "tag": d.name,
            "cov_full": plain_c.iloc[-1],
            "n_plain_cal": n_plain,
            "gold_plain": n_plain + N_TUNE,
            "gold_ours": n_ours,
            "factor": (n_plain + N_TUNE) / n_ours if n_ours else np.nan,
            "S_share": s_bar,
            "pred_ours": n_plain * s_bar,
            "pred_factor": (n_plain + N_TUNE) / (n_plain * s_bar) if n_plain and s_bar else np.nan,
        }
        vio = r[(r.abstain_all == 0) & (r.variant != "uncert_naive")].groupby("variant").violation_adj.mean()
        rec["viol_max"] = float(vio.max()) if len(vio) else np.nan
        rec["n_seeds"] = r.seed.nunique()
        g = r[(r.tune == "gold") & (r.n_labels == 300)]
        ps = g.groupby(["seed", "variant"]).coverage.mean().unstack()
        for other in ("binom", "uncert_ipw", "ppi_judge", "targeted_ipw"):
            if "targeted" in ps and other in ps:
                mu, lo, hi = ci(ps["targeted"] - ps[other])
                rec.update({f"d_{other}": mu, f"d_{other}_lo": lo, f"d_{other}_hi": hi})
        for v in ("binom", "targeted", "uncert_ipw", "ppi_judge"):
            if v in ps:
                rec[f"cov300_{v}"] = ps[v].mean()
        out.append(rec)
    return pd.DataFrame(out)


def shift():
    sdir = RESULTS / "shift"
    if not sdir.exists():
        return pd.DataFrame()
    out = []
    for d in sorted(p for p in sdir.iterdir() if (p / "rows.json").exists()):
        r = pd.read_json(d / "rows.json")
        r["B_rel"] = r["B_rel"].astype(float).fillna(np.inf)
        r = r[(r["mode"].isin(["in_domain", "naive_transfer"])) | (r.n_labels == 300)]
        for (mode, meth, eps, B), g in r.groupby(["mode", "method", "eps", "B_rel"]):
            out.append(
                {
                    "pair": d.name,
                    "mode": mode,
                    "method": meth,
                    "eps": eps,
                    "B": B,
                    "seeds": g.seed.nunique(),
                    "coverage": g.coverage.mean(),
                    "risk": g[g.abstain_all == 0].risk.mean(),
                    "viol": g.violation_adj.mean(),
                    "risk_viol": g.risk_viol.mean(),
                    "cost_viol": g.cost_viol.mean(),
                }
            )
    return pd.DataFrame(out)


def holm(p):
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    adj[order] = np.minimum(np.maximum.accumulate((m - np.arange(m)) * p[order]), 1.0)
    return adj


def report(S, C, L, SH):
    M = S[(S.suffix == "") & (S.rr == "none")]
    md = ["# Summary", "", f"{len(S)} result sets, {len(M)} main settings (no reranker, default delta and n_cal).", ""]
    dc = RESULTS / "design_choice.json"
    if dc.exists():
        d = json.load(open(dc))
        md += [
            "## Path design (development datasets only)",
            "",
            f"Chosen: **{d['chosen']}** = {d['design']}; datasets: {', '.join(d['datasets'])}.",
            "",
            "```",
            pd.DataFrame(d["table"]).to_string(index=False),
            "```",
            "",
        ]

    md += [
        "## A. Certified coverage against the best static rule",
        "",
        "Budget = mean cost as a share of always-judge. env = best single-stage rule at that budget; "
        "gain = PoD - env with paired 95% CI over seeds; judge gap = AUROC(+judge) - best AUROC without judge.",
        "",
        "| setting | eps | acc | judge gap | AJ cov | B=0.3 PoD / env | B=0.5 PoD / env | gain@0.5 [95% CI] | "
        "B=0.7 PoD / env | unlimited PoD / env |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for _, x in M.sort_values(["judge", "ds", "gen"]).iterrows():

        def cell(k):
            return f"{x[f'pod@{k}']:.3f} / {x[f'env@{k}']:.3f} ({SHORT[x[f'env_m@{k}']]})"

        md.append(
            f"| {x.ds}/{x.gen}/{x.judge} | {x.eps:g} | {x.acc:.2f} | {x.judge_gap:+.3f} | {x.aj_inf:.3f} | "
            f"{cell(0.3)} | {cell(0.5)} | {x['gain@0.5']:+.3f} [{x['gain_lo@0.5']:+.3f}, {x['gain_hi@0.5']:+.3f}] | "
            f"{cell(0.7)} | {cell('inf')} |"
        )
    if len(M) >= 4:
        rho = spearmanr(M["gain@0.5"], M.judge_gap).correlation
        rho_p0 = spearmanr(M["gain@0.5"], M.auroc_p0).correlation
        md += ["", f"Spearman(gain@0.5, judge gap) = {rho:.2f}; Spearman(gain@0.5, AUROC p0) = {rho_p0:.2f}.", ""]

    if "save_judge@0.5" in M:
        md += [
            "## B. Where PoD saves at half the always-judge budget",
            "",
            "```",
            M.groupby("judge")[
                [
                    "cost@0.5",
                    "gen_rate@0.5",
                    "nli_rate@0.5",
                    "judge_rate@0.5",
                    "save_gen@0.5",
                    "save_nli@0.5",
                    "save_judge@0.5",
                ]
            ]
            .mean()
            .round(3)
            .to_string(),
            "```",
            "",
        ]

    md += [
        "## C. Semantic entropy",
        "",
        "| setting | SE samples | AUROC SE | AUROC SE+token | AUROC token | AUROC +NLI | AUROC +judge | "
        "max (SE+token - PoD) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for _, x in M.sort_values(["judge", "ds", "gen"]).iterrows():
        md.append(
            f"| {x.ds}/{x.gen}/{x.judge} | {x.n_se} | {x.auroc_se:.3f} | {x.auroc_se_stack:.3f} | "
            f"{x.auroc_p1:.3f} | {x.auroc_p2:.3f} | {x.auroc_p3:.3f} | {x.get('se_minus_pod_max', np.nan):+.3f} |"
        )
    md.append("")

    if len(C):
        worst = C.sort_values("rate", ascending=False).head(8)
        md += [
            "## D. Validity (certified method x eps x budget x result set)",
            "",
            f"{len(C)} cells; rate > delta in {(C.rate > C.delta).mean():.1%}; "
            f"significant after Holm (p < 0.05): {(C.p_holm < 0.05).sum()}.",
            "",
            "```",
            worst[["tag", "method", "eps", "B", "rate", "n", "p_holm"]].round(4).to_string(index=False),
            "```",
            "",
        ]

    if not L.empty:
        md += [
            "## E. Calibration labels (B = inf)",
            "",
            f"Plain = {N_TUNE} gold tune + random calibration labels. Ours = judge pseudo-labelled tune + "
            "acceptance-targeted labels. Labels to reach full-label plain coverage - 0.01; predicted ours = "
            "n_plain_cal x S.",
            "",
            "| setting | full cov | plain | ours | factor | predicted ours | predicted factor | "
            "targeted - random @300 [CI] | "
            "targeted - uncertainty IPW @300 [CI] | max viol |",
            "|---|---|---|---|---|---|---|---|---|---|",
        ]
        for _, x in L.iterrows():
            md.append(
                f"| {x.tag} | {x.cov_full:.3f} | {x.gold_plain:.0f} | {x.gold_ours:.0f} | {x.factor:.1f}x | "
                f"{x.pred_ours:.0f} | {x.pred_factor:.1f}x | {x.get('d_binom', np.nan):+.3f} "
                f"[{x.get('d_binom_lo', np.nan):+.3f}, {x.get('d_binom_hi', np.nan):+.3f}] | "
                f"{x.get('d_uncert_ipw', np.nan):+.3f} [{x.get('d_uncert_ipw_lo', np.nan):+.3f}, "
                f"{x.get('d_uncert_ipw_hi', np.nan):+.3f}] | {x.viol_max:.3f} |"
            )
        Lv = L[np.isfinite(L.pred_ours) & np.isfinite(L.gold_ours)]
        if len(Lv) >= 4:
            rho_l = spearmanr(Lv.pred_ours, Lv.gold_ours).correlation
            mlr = float(np.median(np.abs(np.log2(Lv.pred_ours / Lv.gold_ours))))
            md += [
                "",
                f"Spearman(predicted, observed) = {rho_l:.2f}; median |log2(predicted/observed)| = {mlr:.2f}.",
                "",
            ]

    sens = S[S.suffix != ""]
    if len(sens):
        md += [
            "## F. Sensitivity (delta, calibration size)",
            "",
            "```",
            sens[["tag", "eps", "delta", "pod@0.5", "env@0.5", "gain@0.5", "pod@inf", "aj_inf"]]
            .round(3)
            .to_string(index=False),
            "```",
            "",
        ]

    if not SH.empty:
        t = SH[SH.method.isin([MAIN, "always_judge"])]
        md += [
            "## G. Cross-dataset shift (re-certification with 300 target labels)",
            "",
            "```",
            t.pivot_table(index=["pair", "method", "eps", "B"], columns="mode", values=["coverage", "viol"])
            .round(3)
            .to_string(),
            "```",
            "",
        ]
    return "\n".join(md)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exclude", default=None, help="regex of result tags to leave out")
    ap.add_argument("--out", default=None, help="output directory (default: results/)")
    args = ap.parse_args()
    exclude = re.compile(args.exclude) if args.exclude else None
    out = Path(args.out) if args.out else RESULTS
    out.mkdir(parents=True, exist_ok=True)
    tags = sorted(
        p.name
        for p in RESULTS.iterdir()
        if (p / "seed_results.json").exists() and TAG.match(p.name) and not (exclude and exclude.search(p.name))
    )
    S, C = settings(tags)
    if S.empty:
        print("no results with pod_menu")
        return
    if len(C):
        C["p_holm"] = holm(C.p.to_numpy())
    L, SH = labels(exclude), shift()
    S.to_csv(out / "settings.csv", index=False)
    C.to_csv(out / "validity_cells.csv", index=False)
    L.to_csv(out / "labels.csv", index=False)
    md = report(S, C, L, SH)
    (out / "SUMMARY.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
