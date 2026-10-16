"""Retrieval and stage-0 features over wiki-18 for the *_w18 datasets.

Writes work/<ds>/retrieval.parquet and a corpus.parquet with the retrieved passages.
"""

from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np
import pandas as pd

from pod.rag.answers import normalize_answer
from pod.rag.features import STOP, MockEncoder, rbo, shape_features, tokenize
from pod.rag.io import WORK, load_config, save_json, work_path


def dense_search(E, Q, top_k, chunk=400_000):
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    Qt = torch.from_numpy(Q.astype(np.float16)).to(device)
    best_s = torch.full((Q.shape[0], top_k), -1e4, device=device, dtype=torch.float32)
    best_i = torch.zeros((Q.shape[0], top_k), device=device, dtype=torch.int64)
    N = E.shape[0]
    for s in range(0, N, chunk):
        P = torch.from_numpy(np.ascontiguousarray(E[s : s + chunk])).to(device)
        sims = (Qt @ P.T).float()
        sc, ix = sims.topk(top_k, dim=1)
        cat_s = torch.cat([best_s, sc], 1)
        cat_i = torch.cat([best_i, ix + s], 1)
        o = cat_s.argsort(dim=1, descending=True)[:, :top_k]
        best_s = torch.gather(cat_s, 1, o)
        best_i = torch.gather(cat_i, 1, o)
        del P, sims
        if (s // chunk) % 10 == 0:
            print(f"   dense search {min(s + chunk, N):,}/{N:,}", flush=True)
    return best_s.cpu().numpy(), best_i.cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--datasets", nargs="*", default=["nq_w18", "popqa_w18"])
    ap.add_argument("--mock", action="store_true", help="random query embeddings (smoke test)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    rc = cfg["retrieval"]
    top_k, n_prompt = rc["top_k"], rc["n_passages_prompt"]
    d = WORK / "_wiki18"
    import torch

    from pod.rag.bm25 import search as bm25_search

    E = np.load(d / "e5_fp16.npy", mmap_mode="r")
    idf_blob = json.load(open(d / "idf.json"))
    idf, N_idf = idf_blob["idf"], idf_blob["n_docs"]
    if args.mock:
        model = MockEncoder()
    else:
        from sentence_transformers import SentenceTransformer

        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = SentenceTransformer(rc["dense_model"], device=device)
    shard_files = sorted(d.glob("corpus_*.parquet"))
    shard_sizes = [pd.read_parquet(p, columns=["id"]).shape[0] for p in shard_files]
    offsets = np.cumsum([0] + shard_sizes)

    def fetch(rows):
        """rows: global row indices -> dict row -> (id, title, text)"""
        out = {}
        for k, sp in enumerate(shard_files):
            lo, hi = offsets[k], offsets[k + 1]
            sel = [r for r in rows if lo <= r < hi]
            if not sel:
                continue
            df = pd.read_parquet(sp)
            sub = df.iloc[[r - lo for r in sel]]
            for r, (i, t, x) in zip(sel, zip(sub["id"], sub["title"], sub["text"])):
                out[r] = (str(i), t, x)
        return out

    for ds in args.datasets:
        print(f"[{ds}]")
        q = pd.read_parquet(work_path(ds, "queries.parquet"))
        timing = {}
        q_tokens = [tokenize(x) for x in q["question"]]
        t0 = time.perf_counter()
        bm_sc, bm_idx = bm25_search(d, q["question"].tolist(), k=top_k)
        timing["bm25_search_ms_per_q"] = 1000 * (time.perf_counter() - t0) / len(q)
        Q = model.encode(
            [f"query: {x}" for x in q["question"]], batch_size=128, normalize_embeddings=True, convert_to_numpy=True
        )
        t0 = time.perf_counter()
        dn_sc, dn_idx = dense_search(E, Q, top_k)
        timing["dense_search_ms_per_q"] = 1000 * (time.perf_counter() - t0) / len(q)
        need = sorted(set(bm_idx.ravel().tolist()) | set(dn_idx.ravel().tolist()))
        rowmap = fetch(need)
        pid_of = {r: rowmap[r][0] for r in need}
        tok_cache = {r: set(tokenize(rowmap[r][1] + " " + rowmap[r][2])) for r in need}
        rows, t_feat = [], 0.0
        for i in range(len(q)):
            bm_list = [pid_of[int(j)] for j in bm_idx[i]]
            dn_list = [pid_of[int(j)] for j in dn_idx[i]]
            t0 = time.perf_counter()
            f = {}
            f.update(shape_features(bm_sc[i], "bm25"))
            f.update(shape_features(dn_sc[i], "dense"))
            f["overlap10"] = len(set(bm_list) & set(dn_list)) / top_k
            f["rbo"] = rbo(bm_list, dn_list)
            f["top1_agree"] = float(bm_list[0] == dn_list[0])
            qt = q_tokens[i]
            content = [w for w in qt if w not in STOP]
            idfs = [idf.get(w, math.log(N_idf + 1)) for w in content] or [0.0]
            f["q_len"] = len(qt)
            f["q_idf_max"] = max(idfs)
            f["q_idf_mean"] = float(np.mean(idfs))
            top1_toks = tok_cache[int(dn_idx[i][0])] | tok_cache[int(bm_idx[i][0])]
            f["q_cov_top1"] = (sum(w in top1_toks for w in content) / len(content)) if content else 0.0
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
        corpus = pd.DataFrame(
            [{"pid": pid_of[r], "title": rowmap[r][1], "text": rowmap[r][2], "source": "wiki18"} for r in need]
        ).drop_duplicates("pid")
        pid2text = dict(zip(corpus["pid"], corpus["text"]))
        golds = q.set_index("qid")["golds"]
        hit = []
        for r in rows:
            txt = " " + " ".join(normalize_answer(pid2text[p]) for p in r["prompt_pids"]) + " "
            hit.append(int(any(f" {normalize_answer(g)} " in txt for g in golds[r["qid"]] if normalize_answer(g))))
        out["gold_in_prompt"] = hit
        out.to_parquet(work_path(ds, "retrieval.parquet"), index=False)
        corpus.to_parquet(work_path(ds, "corpus.parquet"), index=False)
        timing["gold_in_prompt_rate"] = float(np.mean(hit))
        timing["corpus_passages_kept"] = int(len(corpus))
        save_json(timing, work_path(ds, "retrieval_timing.json"))
        print(f"  {timing}")


if __name__ == "__main__":
    main()
