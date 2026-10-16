"""Per-seed comparison of PoD with the best static rule at every eps and budget.

    python experiments/analysis/perseed.py [--exclude REGEX] [--out DIR]

Writes perseed.csv.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

from pod.rag.io import RESULTS
from pod.rag.replay import STATIC
from pod.rag.results import load_results, main_eps

TAG = re.compile(r"^(?!.*(_d0|_ncal)).*_(self|large)$")
BUDGETS = [0.3, 0.5, 0.7, np.inf]
TIE = 1e-9
SHORT = {
    "always_judge": "aj",
    "cheap_stack": "nli",
    "stage1_only": "tok",
    "stage0_only": "s0",
    "semantic_entropy": "se",
    "se_stack": "se_stack",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exclude", default=None, help="regex of result tags to leave out")
    ap.add_argument("--out", default=None, help="output directory (default: results/)")
    args = ap.parse_args()
    exclude = re.compile(args.exclude) if args.exclude else None
    out = Path(args.out) if args.out else RESULTS
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    tags = sorted(
        p.name
        for p in RESULTS.iterdir()
        if (p / "seed_results.json").exists() and TAG.match(p.name) and not (exclude and exclude.search(p.name))
    )
    for tag in tags:
        r = load_results(tag)
        em = main_eps(r)
        for eps in sorted(r.eps.unique()):
            for B in BUDGETS:
                g = r[np.isclose(r.eps, eps) & (np.isclose(r.B_rel, B) if np.isfinite(B) else ~np.isfinite(r.B_rel))]
                piv = g.pivot_table(index="seed", columns="method", values="coverage")
                if "pod_menu" not in piv:
                    continue
                st = [m for m in STATIC if m in piv]
                env_ps = piv[st].max(axis=1)
                d = piv["pod_menu"] - env_ps
                pod_g = g[g.method == "pod_menu"]
                row = {
                    "tag": tag,
                    "eps": float(eps),
                    "B": float(B),
                    "eps_main": em,
                    "n_seeds": len(piv),
                    "pod": piv["pod_menu"].mean(),
                    "pod_abstain_all": float(pod_g.abstain_all.mean()),
                    "env_mean": piv[st].mean().max(),
                    "env_mean_rule": piv[st].mean().idxmax(),
                    "env_perseed": env_ps.mean(),
                    "win_vs_env": float((d > TIE).mean()),
                    "tie_vs_env": float((d.abs() <= TIE).mean()),
                    "loss_vs_env": float((d < -TIE).mean()),
                    "viol_pod": float(pod_g[pod_g.abstain_all == 0].violation_adj.mean())
                    if (pod_g.abstain_all == 0).any()
                    else 0.0,
                }
                for m, s in SHORT.items():
                    if m in piv:
                        row[s] = piv[m].mean()
                        row[s + "_abstain_all"] = float(g[g.method == m].abstain_all.mean())
                rows.append(row)
        print(f"[{tag}] eps_main={em}")
    F = pd.DataFrame(rows)
    F.to_csv(out / "perseed.csv", index=False)
    m = F[np.isclose(F.eps, F.eps_main)]
    print(
        m[np.isclose(m.B, 0.5)][["tag", "pod", "env_mean", "env_perseed", "win_vs_env", "tie_vs_env", "loss_vs_env"]]
        .round(2)
        .to_string(index=False)
    )
    print(f"-> {out / 'perseed.csv'} ({len(F)} rows, {len(tags)} tags)")


if __name__ == "__main__":
    main()
