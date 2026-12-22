"""Mean certified coverage of PoD and the cascade variants from results/posthoc/jung_cascade/cascade*.csv."""

from __future__ import annotations

import numpy as np
import pandas as pd

from pod.rag.io import RESULTS

OUT = RESULTS / "posthoc" / "jung_cascade"


def table(files, title):
    if not files:
        return
    R = pd.concat([pd.read_csv(f) for f in files])
    R["B"] = R.B_rel.replace(np.inf, 99.0)
    per = R.groupby(["tag", "method", "B"])[["coverage", "cost_rel", "risk"]].mean()
    print(f"\n== {title}: {R.tag.nunique()} settings, {R.seed.nunique()} splits (B = 99 means no budget)")
    print(per.groupby(["method", "B"]).mean().round(3).to_string())
    print("\nper setting, coverage")
    print(per.coverage.unstack(["method", "B"]).round(2).to_string())
    return R


def main():
    main_files = sorted(f for f in OUT.glob("cascade_*.csv") if not f.name.startswith("cascade_sa"))
    R = table(main_files, "replay on the logged judge scores")
    if R is not None:
        R.to_csv(OUT / "jung_cascade.csv", index=False)
        print(f"\nwrote {OUT / 'jung_cascade.csv'} (copy it to the paper folder as data/results/jung_cascade.csv)")
    S = table(sorted(OUT.glob("cascade_sa_*.csv")), "with simulated-annotator confidences (method names ending in _sa)")
    if S is not None:
        S.to_csv(OUT / "jung_cascade_sa.csv", index=False)


if __name__ == "__main__":
    main()
