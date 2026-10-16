"""Semantic entropy with 10 samples per query (Farquhar et al. 2024).

Writes work/<ds>/se10.parquet.
"""

from __future__ import annotations

import argparse
import time
from collections import Counter

import numpy as np
import pandas as pd

from pod.rag.answers import normalize_answer
from pod.rag.io import generator_for, load_config, save_json, work_path
from pod.rag.llm import gen_messages
from pod.rag.nli import NLI, semantic_entropy


def cluster_features(questions, samples, greedy, nli, mock=False):
    """Returns (entropy, n_clusters, greedy agreement) per query; NLI pairs batched per query."""
    ses, ncl, agree = [], [], []
    for qtext, s, g in zip(questions, samples, greedy):
        s = list(s)
        if mock:

            def entails(a, b):
                return a == b or (a in b) or (b in a)
        else:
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
        cnt = Counter(normalize_answer(x) for x in s)
        agree.append(cnt[normalize_answer(g)] / max(1, len(s)))
    return ses, ncl, agree


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--datasets", nargs="*", required=True)
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--gpu-mem", type=float, default=None, help="override vLLM gpu_memory_utilization")
    args = ap.parse_args()
    cfg = load_config(args.config)
    gc, nc = cfg["generator"], cfg["nli"]
    todo = [d for d in args.datasets if not work_path(d, "se10.parquet").exists()]
    if not todo:
        print("se10 already computed for all requested datasets")
        return
    model = generator_for(todo, gc["model"])
    print(f"generator model: {model}; semantic entropy with n={args.n} at T={gc['se_temperature']}")
    engine = nli = None
    if not args.mock:
        from pod.rag.llm import VLLMEngine

        engine = VLLMEngine(model, args.gpu_mem or gc["gpu_memory_utilization"], gc["max_model_len"])
        import torch

        nli = NLI(nc["model"], "cuda" if torch.cuda.is_available() else "cpu", nc["batch_size"])
    for ds in todo:
        print(f"[{ds}]")
        q = pd.read_parquet(work_path(ds, "queries.parquet"))
        c = pd.read_parquet(work_path(ds, "corpus.parquet"))
        ret = pd.read_parquet(work_path(ds, "retrieval.parquet")).set_index("qid").loc[q["qid"]].reset_index()
        gen = pd.read_parquet(work_path(ds, "generation.parquet")).set_index("qid").loc[q["qid"]].reset_index()
        pid2text = dict(zip(c["pid"], c["text"]))
        timing = {}
        if args.mock:
            rng = np.random.default_rng(5)
            pool = ["Paris", "1923", "John Smith", "unanswerable"]
            samples = [[a if rng.random() < 0.7 else rng.choice(pool) for _ in range(args.n)] for a in gen["answer"]]
            timing["se10_sample_ms_per_q"] = 300.0
        else:
            prompts = [
                engine.render(gen_messages(qq, [pid2text[p] for p in pids]))
                for qq, pids in zip(q["question"], ret["prompt_pids"])
            ]
            out, t = engine.generate(
                prompts,
                max_tokens=gc["max_new_tokens"],
                logprobs=0,
                n=args.n,
                temperature=gc["se_temperature"],
                top_p=0.95,
                batch_size=gc["batch_size"],
            )
            samples = [[s["text"] for s in o] for o in out]
            timing["se10_sample_ms_per_q"] = 1000 * t / len(prompts)
        t0 = time.perf_counter()
        H, K, AG = cluster_features(q["question"].tolist(), samples, gen["answer"].tolist(), nli, mock=args.mock)
        timing["se10_cluster_ms_per_q"] = 1000 * (time.perf_counter() - t0) / len(q)
        res = pd.DataFrame(
            {
                "qid": q["qid"],
                "se10_samples": [list(s) for s in samples],
                "se10_entropy": H,
                "se10_n_clusters": K,
                "se10_greedy_agreement": AG,
                "lat_se10_ms": timing["se10_sample_ms_per_q"] + timing["se10_cluster_ms_per_q"],
            }
        )
        res.to_parquet(work_path(ds, "se10.parquet"), index=False)
        save_json({**timing, "model": model, "n": args.n}, work_path(ds, "se10_timing.json"))
        print(f"  mean clusters {np.mean(K):.2f}  {timing}")


if __name__ == "__main__":
    main()
