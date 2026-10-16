"""Merge all stages into work/<ds>/signals.parquet, add correctness labels and write per-stage costs."""

from __future__ import annotations

import argparse

import pandas as pd

from pod.rag.answers import label_answer
from pod.rag.io import load_config, save_json, work_path


def failure_type(ds, answerable, gold_in_prompt, y, refusal):
    if ds.split("__")[0] == "squad2" and not answerable:
        return "missing_evidence"
    if not gold_in_prompt:
        return "retrieval_miss"
    if refusal:
        return "false_refusal"
    return "correct" if y == 1 else "generation_error"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--datasets", nargs="*", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    for ds in args.datasets or cfg["datasets"]:
        print(f"[{ds}]")
        q = pd.read_parquet(work_path(ds, "queries.parquet"))
        ret = pd.read_parquet(work_path(ds, "retrieval.parquet"))
        gen = pd.read_parquet(work_path(ds, "generation.parquet"))
        ver = pd.read_parquet(work_path(ds, "verify.parquet"))
        df = q.merge(ret, on="qid").merge(gen, on="qid").merge(ver, on="qid")
        rerankers = []
        rr_dirs = [work_path(ds, "x").parent] + ([work_path(ds.split("__")[0], "x").parent] if "__" in ds else [])
        seen = set()
        rr_files = [
            p for d in rr_dirs for p in sorted(d.glob("rerank_*.parquet")) if not (p.name in seen or seen.add(p.name))
        ]
        for p in rr_files:
            tag = p.stem.split("_", 1)[1]
            df = df.merge(pd.read_parquet(p), on="qid")
            rerankers.append(tag)
        se10 = work_path(ds, "se10.parquet")
        if se10.exists():
            df = df.merge(pd.read_parquet(se10).drop(columns=["se10_samples"], errors="ignore"), on="qid")
        judges = []
        for reg in ("self", "large"):
            p = work_path(ds, f"judge_{reg}.parquet")
            if p.exists():
                df = df.merge(pd.read_parquet(p), on="qid")
                judges.append(reg)
        ys, f1s, amb = [], [], []
        for a, g, ans in zip(df["answer"], df["golds"], df["answerable"]):
            if not ans:  # unanswerable: any committed answer is wrong
                ys.append(0)
                f1s.append(0.0)
                amb.append(0)
            else:
                y, f1, am = label_answer(a, list(g))
                ys.append(y)
                f1s.append(f1)
                amb.append(am)
        df["y"] = ys
        df["best_f1"] = f1s
        df["label_ambiguous"] = amb
        df["failure_type"] = [
            failure_type(ds, a, g, y, r)
            for a, g, y, r in zip(df["answerable"], df["gold_in_prompt"], df["y"], df["refusal"])
        ]
        # mean ms per query
        costs = {
            "c0": float(df["lat_s0_ms"].mean()),
            "c_gen": float(df["lat_gen_ms"].mean()),
            "c1": float(cfg["pod"]["stage1_cost_ms"]),
            "c2": float(df["lat_s2_ms"].mean()),
            "c_se": float(df["lat_se_ms"].mean() + df["lat_se_cluster_ms"].mean()),
        }
        if "lat_se10_ms" in df.columns:
            costs["c_se10"] = float(df["lat_se10_ms"].mean())
        for reg in judges:
            costs[f"c3_{reg}"] = float(df[f"lat_judge_{reg}_ms"].mean())
        for tag in rerankers:
            costs[f"c_rr_{tag}"] = float(df[f"lat_rr_{tag}_ms"].mean())
        df.to_parquet(work_path(ds, "signals.parquet"), index=False)
        save_json(costs, work_path(ds, "costs.json"))
        ans = df[df["answerable"] == 1]
        print(
            f"  n={len(df)}  accuracy(answerable)={ans['y'].mean():.3f}  overall y-rate={df['y'].mean():.3f}  "
            f"refusal={df['refusal'].mean():.3f}  ambiguous-label share={df['label_ambiguous'].mean():.3f}"
        )
        print("  failure mix:", df["failure_type"].value_counts(normalize=True).round(3).to_dict())
        print("  costs (ms):", {k: round(v, 2) for k, v in costs.items()})


if __name__ == "__main__":
    main()
