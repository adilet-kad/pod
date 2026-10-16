"""Compare always-judge on the raw judge score with always-judge on the stacked stage-3 scorer.

Run certify.py --raw-judge --methods always_judge for each main setting first.
Writes results/rawjudge_compare.csv.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from pod.rag.io import RESULTS
from pod.rag.results import load_results


def main():
    S = pd.read_csv(RESULTS / "settings.csv")
    S["suffix"] = S.suffix.fillna("")
    M = S[(S.suffix == "") & (S.rr == "none")]
    rows = []
    for _, x in M.iterrows():
        if not (RESULTS / f"{x.tag}_rawjudge" / "seed_results.json").exists():
            continue
        ra, rb = load_results(x.tag), load_results(f"{x.tag}_rawjudge")

        def cov(r, m):
            return r[(r.method == m) & np.isclose(r.eps, x.eps) & np.isinf(r.B_rel)].coverage.mean()

        rows.append(
            {
                "tag": x.tag,
                "eps": x.eps,
                "judge": x.judge,
                "stacked_always_judge": cov(ra, "always_judge"),
                "raw_judge_threshold": cov(rb, "always_judge"),
                "pod_gold_tr": cov(ra, "pod_menu"),
            }
        )
    T = pd.DataFrame(rows)
    T["raw_minus_stacked"] = T.raw_judge_threshold - T.stacked_always_judge
    T.to_csv(RESULTS / "rawjudge_compare.csv", index=False)
    pd.set_option("display.width", 200)
    print(T.round(3).to_string(index=False))
    print(T.groupby("judge").raw_minus_stacked.agg(["mean", "min", "max", "count"]).round(3).to_string())


if __name__ == "__main__":
    main()
