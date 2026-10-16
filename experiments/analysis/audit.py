"""Label audit: export a stratified sample per dataset, then score agreement and Cohen's kappa.

python experiments/analysis/audit.py export
python experiments/analysis/audit.py score
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from pod.rag.io import RESULTS, load_config, work_path

N_PER_DS = 200


def stratum(r):
    if not r["answerable"]:
        return "unanswerable"
    if r["refusal"]:
        return "refusal"
    if r["label_ambiguous"]:
        return "f1_band"
    return "match" if r["y"] == 1 else "no_match"


def export(cfg, datasets):
    out = RESULTS / "audit"
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(cfg["seed"])
    for ds in datasets:
        p = work_path(ds, "signals.parquet")
        if not p.exists():
            continue
        df = pd.read_parquet(
            p,
            columns=["qid", "question", "golds", "answer", "y", "refusal", "answerable", "label_ambiguous", "best_f1"],
        )
        df["stratum"] = df.apply(stratum, axis=1)
        parts = []
        strata = df.stratum.value_counts()
        quota = {s: max(10, int(round(N_PER_DS * n / len(df)))) for s, n in strata.items()}
        for s, k in quota.items():
            g = df[df.stratum == s]
            parts.append(g.sample(n=min(k, len(g)), random_state=int(rng.integers(1 << 30))))
        a = pd.concat(parts).sample(frac=1, random_state=cfg["seed"]).head(N_PER_DS)
        a = a.assign(golds=a.golds.apply(lambda g: " | ".join(map(str, g))), y_auto=a.y, y_human="", note="")
        a[["qid", "stratum", "question", "golds", "answer", "y_auto", "y_human", "note"]].to_csv(
            out / f"{ds}_audit.csv", index=False
        )
        print(f"  [{ds}] {len(a)} items -> {out / f'{ds}_audit.csv'}   strata: {a.stratum.value_counts().to_dict()}")


def _kappa(h, m):
    po = float((h == m).mean())
    pe = float(((h == 1).mean() * (m == 1).mean()) + ((h == 0).mean() * (m == 0).mean()))
    return po, ((po - pe) / (1 - pe) if pe < 1 else float("nan"))


def score(datasets):
    """Agreement of the annotator label (y_human, plus any human_label overrides in
    audit_review.csv) with the automatic label, over all items and over answered items
    (match / no_match / f1_band), where the label can actually differ."""
    out = RESULTS / "audit"
    over = {}
    rv = out / "audit_review.csv"
    if rv.exists():
        r = pd.read_csv(rv, dtype={"qid": str})
        if "human_label" in r:
            r = r[r.human_label.notna() & (r.human_label.astype(str).str.strip() != "")]
            over = {(d, str(q)): int(float(h)) for d, q, h in zip(r.dataset, r.qid, r.human_label)}
    lines = [
        "# Label audit",
        "",
        f"Annotator = LLM (two passes) with human overrides from audit_review.csv ({len(over)} overrides applied).",
        "",
        "| dataset | n | agree | kappa | n answered | agree | kappa | auto FP | auto FN | per stratum (agreement) |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for ds in datasets:
        f = out / f"{ds}_audit.csv"
        if not f.exists():
            continue
        a = pd.read_csv(f, dtype={"qid": str})
        a = a[a.y_human.notna() & (a.y_human.astype(str).str.strip() != "")]
        if a.empty:
            lines.append(f"| {ds} | 0 | – | – | – | – | – | – | – | not yet annotated |")
            continue
        a["y_human"] = [over.get((ds, str(q)), int(float(h))) for q, h in zip(a.qid, a.y_human)]
        h, m = a.y_human.astype(int), a.y_auto.astype(int)
        po, k = _kappa(h, m)
        ans = a[a.stratum.isin(["match", "no_match", "f1_band"])]
        po2, k2 = _kappa(ans.y_human.astype(int), ans.y_auto.astype(int))
        fp = int(((ans.y_auto == 1) & (ans.y_human == 0)).sum())
        fn = int(((ans.y_auto == 0) & (ans.y_human == 1)).sum())
        per = ", ".join(
            f"{s}: {float((g.y_human.astype(int) == g.y_auto.astype(int)).mean()):.2f} (n={len(g)})"
            for s, g in a.groupby("stratum")
        )
        lines.append(
            f"| {ds} | {len(a)} | {po:.3f} | {k:.3f} | {len(ans)} | {po2:.3f} | {k2:.3f} | {fp} | {fn} | {per} |"
        )
    lines += [
        "",
        "auto FP: automatic label 1, annotator 0 (benchmark credits a wrong answer); "
        "auto FN: automatic 0, annotator 1 (benchmark misses a correct answer). "
        "Refusals and SQuAD2-unanswerable items are 0 by convention for both and are excluded from the "
        "answered columns.",
    ]
    (out / "AUDIT.md").write_text("\n".join(lines))
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["export", "score"])
    ap.add_argument("--config", default=None)
    ap.add_argument("--datasets", nargs="*", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    dss = args.datasets or [
        p.name for p in sorted((work_path("x", "y").parent.parent).iterdir()) if (p / "signals.parquet").exists()
    ]
    if args.mode == "export":
        export(cfg, dss)
    else:
        score(dss)


if __name__ == "__main__":
    main()
