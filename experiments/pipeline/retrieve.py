"""BM25 + dense retrieval over a dataset's own corpus, RRF prompt passages and stage-0 features.

Writes work/<ds>/retrieval.parquet.
"""

from __future__ import annotations

import argparse
import math
import time

import numpy as np
import pandas as pd

from pod.rag.features import STOP, rbo, shape_features, tokenize
from pod.rag.io import load_config, save_json, work_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--datasets", nargs="*", default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument(
        "--dense",
        default="e5",
        choices=["e5", "tfidf"],
        help="tfidf = CPU fallback (hashed TF-IDF + SVD) for smoke tests without model downloads",
    )
    args = ap.parse_args()
    cfg = load_config(args.config)
    rc = cfg["retrieval"]
    top_k, n_prompt = rc["top_k"], rc["n_passages_prompt"]

    import bm25s

    if args.dense == "e5":
        import torch
        from sentence_transformers import SentenceTransformer

        device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
        model = SentenceTransformer(rc["dense_model"], device=device)

        def encode(texts, prefix):
            return model.encode(
                [f"{prefix}: {t}" for t in texts],
                batch_size=128,
                normalize_embeddings=True,
                show_progress_bar=False,
                convert_to_numpy=True,
            ).astype(np.float32)
    else:
        device = "cpu"
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import Normalizer

        def encode(texts, prefix):
            nonlocal_vec = encode.__dict__
            if "pipe" not in nonlocal_vec:
                nonlocal_vec["pipe"] = make_pipeline(
                    TfidfVectorizer(sublinear_tf=True, min_df=2, ngram_range=(1, 2)),
                    TruncatedSVD(256, random_state=0),
                    Normalizer(),
                ).fit(texts)
            return nonlocal_vec["pipe"].transform(texts).astype(np.float32)

    print(f"device={device} dense={args.dense}")

    for ds in args.datasets or cfg["datasets"]:
        print(f"[{ds}]")
        q = pd.read_parquet(work_path(ds, "queries.parquet"))
        c = pd.read_parquet(work_path(ds, "corpus.parquet"))
        pids = c["pid"].tolist()
        texts = c["text"].tolist()
        timing = {}

        # BM25
        t0 = time.perf_counter()
        corpus_tokens = [tokenize(t) for t in texts]
        retriever = bm25s.BM25()
        retriever.index(corpus_tokens, show_progress=False)
        timing["bm25_index_s"] = time.perf_counter() - t0
        # document frequencies for IDF features
        df = {}
        for toks in corpus_tokens:
            for w in set(toks):
                df[w] = df.get(w, 0) + 1
        N = len(texts)
        idf = {w: math.log((N - d + 0.5) / (d + 0.5) + 1.0) for w, d in df.items()}

        t0 = time.perf_counter()
        q_tokens = [tokenize(x) for x in q["question"]]
        bm_idx, bm_sc = retriever.retrieve(q_tokens, k=top_k, show_progress=False)
        timing["bm25_search_ms_per_q"] = 1000 * (time.perf_counter() - t0) / len(q)

        # dense
        emb_path = work_path(ds, "corpus_e5.npy")
        t0 = time.perf_counter()
        if emb_path.exists() and args.dense == "e5":
            P = np.load(emb_path)
        else:
            P = encode(texts, "passage")
            if args.dense == "e5":
                np.save(emb_path, P)
        timing["dense_index_s"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        Q = encode(q["question"].tolist(), "query")
        dn_sc, dn_idx = [], []
        for i in range(0, len(Q), 512):
            sims = Q[i : i + 512] @ P.T
            ix = np.argpartition(-sims, top_k - 1, axis=1)[:, :top_k]
            sc = np.take_along_axis(sims, ix, axis=1)
            o = np.argsort(-sc, axis=1)
            dn_sc.append(np.take_along_axis(sc, o, axis=1))
            dn_idx.append(np.take_along_axis(ix, o, axis=1))
        dn_sc, dn_idx = np.vstack(dn_sc), np.vstack(dn_idx)
        timing["dense_search_ms_per_q"] = 1000 * (time.perf_counter() - t0) / len(q)

        # fusion + stage-0 features
        rows = []
        t_feat = 0.0
        for i in range(len(q)):
            bm_list = [pids[j] for j in bm_idx[i]]
            dn_list = [pids[j] for j in dn_idx[i]]
            t0 = time.perf_counter()
            f = {}
            f.update(shape_features(bm_sc[i], "bm25"))
            f.update(shape_features(dn_sc[i], "dense"))
            f["overlap10"] = len(set(bm_list) & set(dn_list)) / top_k
            f["rbo"] = rbo(bm_list, dn_list)
            f["top1_agree"] = float(bm_list[0] == dn_list[0])
            qt = q_tokens[i]
            content = [w for w in qt if w not in STOP]
            idfs = [idf.get(w, math.log(N + 1)) for w in content] or [0.0]
            f["q_len"] = len(qt)
            f["q_idf_max"] = max(idfs)
            f["q_idf_mean"] = float(np.mean(idfs))
            top1_toks = set(corpus_tokens[dn_idx[i][0]]) | set(corpus_tokens[bm_idx[i][0]])
            f["q_cov_top1"] = (sum(w in top1_toks for w in content) / len(content)) if content else 0.0
            # RRF fusion for the prompt passages
            rr = {}
            for r, p in enumerate(bm_list):
                rr[p] = rr.get(p, 0) + 1 / (60 + r)
            for r, p in enumerate(dn_list):
                rr[p] = rr.get(p, 0) + 1 / (60 + r)
            fused = [p for p, _ in sorted(rr.items(), key=lambda kv: -kv[1])][:n_prompt]
            t_feat += time.perf_counter() - t0
            rows.append(
                {
                    "qid": q["qid"].iloc[i],
                    "bm25_pids": bm_list,
                    "bm25_scores": bm_sc[i].astype(float).tolist(),
                    "dense_pids": dn_list,
                    "dense_scores": dn_sc[i].astype(float).tolist(),
                    "prompt_pids": fused,
                    **{f"s0_{k}": v for k, v in f.items()},
                }
            )
        timing["stage0_feature_ms_per_q"] = 1000 * t_feat / len(q)
        out = pd.DataFrame(rows)
        out["lat_s0_ms"] = timing["stage0_feature_ms_per_q"]
        # retrieval diagnostics
        gold = q.set_index("qid")["gold_pids"]
        if "gold_any" in q.columns:
            # PopQA: retrieval hit = some answer alias appears in a passage shown to the generator
            from pod.rag.answers import normalize_answer

            pid2text = dict(zip(pids, texts))
            golds = q.set_index("qid")["golds"]
            hit_prompt = []
            for r in rows:
                txt = " " + " ".join(normalize_answer(pid2text[p]) for p in r["prompt_pids"]) + " "
                hit_prompt.append(
                    int(any(f" {normalize_answer(g)} " in txt for g in golds[r["qid"]] if normalize_answer(g)))
                )
        else:
            hit_prompt = [
                int(all(g in set(r["prompt_pids"]) for g in gold[r["qid"]])) if len(gold[r["qid"]]) else 0 for r in rows
            ]
        out["gold_in_prompt"] = hit_prompt
        out.to_parquet(work_path(ds, "retrieval.parquet"), index=False)
        timing["gold_in_prompt_rate"] = float(np.mean(hit_prompt))
        save_json(timing, work_path(ds, "retrieval_timing.json"))
        print(f"  {timing}")


if __name__ == "__main__":
    main()
