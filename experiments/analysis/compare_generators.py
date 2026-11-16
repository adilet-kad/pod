"""Compare a generator view with the main generator on the same datasets, from results/posthoc/.

    python experiments/analysis/compare_generators.py --tag d --datasets nq_w18 popqa_w18

Writes results/posthoc/compare_<tag>.csv.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from pod.rag.io import RESULTS, WORK

COLS = [
    "eps",
    "acc",
    "judge_gap",
    "aj_inf",
    "pod@0.5",
    "env@0.5",
    "env_m@0.5",
    "gain@0.5",
    "gain_lo@0.5",
    "gain_hi@0.5",
    "pod@inf",
    "env@inf",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="d")
    ap.add_argument("--datasets", nargs="+", default=["nq_w18", "popqa_w18"])
    args = ap.parse_args()
    out = RESULTS / "posthoc"
    S = pd.read_csv(out / "settings.csv").set_index("tag")
    F = pd.read_csv(out / "perseed.csv")
    rows = []
    for ds in args.datasets:
        for judge in ("self", "large"):
            for gen, tag in (("main", f"{ds}_{judge}"), (args.tag, f"{ds}__{args.tag}_{judge}")):
                if tag not in S.index:
                    continue
                x = S.loc[tag]
                w = F[(F.tag == tag) & np.isclose(F.eps, x.eps) & np.isclose(F.B, 0.5)]
                rec = {"dataset": ds, "judge": judge, "generator": gen, "tag": tag}
                rec.update({c: x[c] for c in COLS if c in x})
                if len(w):
                    rec["win@0.5"] = float(w.win_vs_env.iloc[0])
                    rec["loss@0.5"] = float(w.loss_vs_env.iloc[0])
                view = tag.rsplit("_", 1)[0]
                gen_json = WORK / view / "gen.json"
                rec["model"] = json.load(open(gen_json))["model"] if gen_json.exists() else "config default"
                d = pd.DataFrame(json.load(open(RESULTS / tag / "diagnostics.json")))
                rec["c_gen_share"] = float(d.cost_c_gen.mean() / d.c_always_judge_ms.mean())
                rows.append(rec)
    T = pd.DataFrame(rows)
    T.to_csv(out / f"compare_{args.tag}.csv", index=False)
    pd.set_option("display.width", 250)
    show = [
        "dataset",
        "judge",
        "generator",
        "eps",
        "acc",
        "judge_gap",
        "aj_inf",
        "pod@0.5",
        "env@0.5",
        "env_m@0.5",
        "gain@0.5",
        "gain_lo@0.5",
        "gain_hi@0.5",
        "win@0.5",
        "loss@0.5",
        "pod@inf",
    ]
    print(T[[c for c in show if c in T]].round(3).to_string(index=False))
    print("\nenv_m: hindsight-best fixed rule at B=0.5. gain: PoD - env, paired 95% CI. win/loss: fraction of seeds.")


if __name__ == "__main__":
    main()
