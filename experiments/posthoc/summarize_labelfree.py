"""Summary of the label-free replay: Table 1 of the paper with gold and with label-free tuning."""

from __future__ import annotations

import numpy as np
import pandas as pd

from pod.rag.io import RESULTS

OUT = RESULTS / "posthoc" / "camera_ready"
SINGLE = ["retr", "token", "nli", "sem_ent"]


def main():
    files = sorted(OUT.glob("labelfree_*.csv"))
    if not files:
        print("no label-free replay yet")
        return
    R = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    R["B"] = R.B_rel.replace(np.inf, 99).round(1)
    R["judge"] = R.tag.str.rsplit("_", n=1).str[1]
    R.to_csv(OUT / "labelfree_table1.csv", index=False)
    S = (
        R.groupby(["tag", "judge", "tune", "method", "B"])[["coverage", "risk", "cost_rel", "violation"]]
        .mean()
        .reset_index()
    )
    pd.set_option("display.width", 220)
    print(f"== label-free replay: {R.tag.nunique()} settings, {R.seed.nunique()} splits (B = 99 means no budget)")
    print("\nmean certified coverage over settings")
    print(S.pivot_table(index=["tune", "method"], columns="B", values="coverage").round(3).to_string())
    print("\nmean certified coverage by judge block, B = 0.5")
    print(S[S.B == 0.5].pivot_table(index=["judge", "tune"], columns="method", values="coverage").round(3).to_string())
    print("\nshare of splits whose test risk or cost exceeds the target, worst setting (raw, with test sampling noise)")
    print(S.pivot_table(index=["tune", "method"], columns="B", values="violation", aggfunc="max").round(3).to_string())
    P = S[(S.method == "pod")].pivot_table(index=["tag", "B"], columns="tune", values="coverage").reset_index()
    P["loss"] = P["gold"] - P["labelfree"]
    print("\nPoD, gold minus label-free coverage per setting")
    print(P.pivot_table(index="tag", columns="B", values="loss").round(3).to_string())
    for B in (0.3, 0.5, 0.7):
        d = P[P.B == B].loss
        print(f"B={B}: mean {d.mean():+.3f}, worst {d.max():+.3f}, best {d.min():+.3f}")
    # best single-signal baseline in hindsight, per setting, under each tune mode
    for tm in ("gold", "labelfree"):
        s5 = S[(S.tune == tm) & (S.B == 0.5)].pivot_table(index="tag", columns="method", values="coverage")
        best = s5[SINGLE].max(axis=1)
        print(
            f"{tm:9s} B=0.5: PoD {s5.pod.mean():.3f}, best single per setting {best.mean():.3f}, "
            f"PoD best or within 0.01 in {(s5.pod >= best - 0.01).sum()} of {len(s5)}"
        )
    print(f"\nwrote {OUT / 'labelfree_table1.csv'}")


if __name__ == "__main__":
    main()
