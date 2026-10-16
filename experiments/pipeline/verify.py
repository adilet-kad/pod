"""NLI features of the answer against each prompt passage (stage 2) and 5-sample semantic entropy.

Writes work/<ds>/verify.parquet.
"""

from __future__ import annotations

import argparse
import time
from collections import Counter

import numpy as np
import pandas as pd

from pod.rag.answers import normalize_answer
from pod.rag.io import load_config, save_json, work_path
from pod.rag.nli import NLI, semantic_entropy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--datasets", nargs="*", default=None)
    ap.add_argument("--mock", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    nc = cfg["nli"]
    nli = None
    if not args.mock:
        import torch

        device = "cuda" if torch.cuda.is_available() else "cpu"
        nli = NLI(nc["model"], device, nc["batch_size"])

    for ds in args.datasets or cfg["datasets"]:
        print(f"[{ds}]")
        q = pd.read_parquet(work_path(ds, "queries.parquet"))
        c = pd.read_parquet(work_path(ds, "corpus.parquet"))
        ret = pd.read_parquet(work_path(ds, "retrieval.parquet")).set_index("qid").loc[q["qid"]].reset_index()
        gen = pd.read_parquet(work_path(ds, "generation.parquet")).set_index("qid").loc[q["qid"]].reset_index()
        pid2text = dict(zip(c["pid"], c["text"]))
        timing, rows = {}, []

        # stage 2: NLI of the answer against each prompt passage
        prem, hyp, owner = [], [], []
        for i in range(len(q)):
            h = f'The answer to the question "{q["question"].iloc[i]}" is: {gen["answer"].iloc[i]}.'
            for p in ret["prompt_pids"].iloc[i]:
                prem.append(pid2text[p][:2000])
                hyp.append(h)
                owner.append(i)
        t0 = time.perf_counter()
        if args.mock:
            rng = np.random.default_rng(1)
            P = rng.dirichlet([1, 1, 1], size=len(prem))
            # make entailment correlate with grounding
            g = gen["s1_grounded"].to_numpy()[np.array(owner)]
            P[:, 1] = np.clip(P[:, 1] + 0.5 * g, 0, 1)
            P /= P.sum(1, keepdims=True)
            i_ent, i_con = 1, 0
        else:
            P = nli.probs(prem, hyp)
            i_ent, i_con = nli.i_ent, nli.i_con
        timing["nli_ms_per_q"] = 1000 * (time.perf_counter() - t0) / len(q)
        owner = np.array(owner)
        for i in range(len(q)):
            Pi = P[owner == i]
            rows.append(
                {
                    "qid": q["qid"].iloc[i],
                    "s2_max_ent": float(Pi[:, i_ent].max()),
                    "s2_mean_ent": float(Pi[:, i_ent].mean()),
                    "s2_top1_ent": float(Pi[0, i_ent]),
                    "s2_max_con": float(Pi[:, i_con].max()),
                    "s2_ent_minus_con": float((Pi[:, i_ent] - Pi[:, i_con]).max()),
                }
            )
        out = pd.DataFrame(rows)

        # semantic entropy over the sampled answers
        t0 = time.perf_counter()
        ses, ncl = [], []
        if args.mock:

            def entails(a, b):
                return a == b or (a in b) or (b in a)

            for s in gen["se_samples"]:
                H, k = semantic_entropy(list(s), entails)
                ses.append(H)
                ncl.append(k)
        else:
            # batch all candidate pairs per query through the NLI model
            for i, s in enumerate(gen["se_samples"]):
                s = list(s)
                qtext = q["question"].iloc[i]
                uniq = sorted({normalize_answer(x) for x in s})
                pairs = [(a, b) for a in uniq for b in uniq if a != b]
                cache = {}
                if pairs:
                    pr = nli.probs([f"{qtext} {a}" for a, _ in pairs], [f"{qtext} {b}" for _, b in pairs])
                    for (a, b), p in zip(pairs, pr):
                        cache[(a, b)] = p[nli.i_ent] > 0.5 or (a in b) or (b in a)

                def entails(a, b, cache=cache):
                    return a == b or cache.get((a, b), False)

                H, k = semantic_entropy(s, entails)
                ses.append(H)
                ncl.append(k)
        timing["se_cluster_ms_per_q"] = 1000 * (time.perf_counter() - t0) / len(q)
        out["se_entropy"] = ses
        out["se_n_clusters"] = ncl
        # agreement of greedy answer with sampled majority
        maj = []
        for i, s in enumerate(gen["se_samples"]):
            cnt = Counter(normalize_answer(x) for x in s)
            maj.append(cnt[normalize_answer(gen["answer"].iloc[i])] / max(1, len(s)))
        out["se_greedy_agreement"] = maj
        out["lat_s2_ms"] = timing["nli_ms_per_q"]
        out["lat_se_cluster_ms"] = timing["se_cluster_ms_per_q"]
        out.to_parquet(work_path(ds, "verify.parquet"), index=False)
        save_json(timing, work_path(ds, "verify_timing.json"))
        print(f"  {timing}")


if __name__ == "__main__":
    main()
