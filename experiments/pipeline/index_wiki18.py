"""Build the wiki-18 dense (e5-base-v2, fp16 memmap) and sparse BM25 indexes.

python experiments/pipeline/index_wiki18.py [--only dense|bm25]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time

import numpy as np
import pandas as pd

from pod.rag.features import MockEncoder
from pod.rag.io import WORK, load_config

_tok = re.compile(r"[a-z0-9]+")


def shards(d):
    return sorted(d.glob("corpus_*.parquet"))


def build_dense(cfg, d, batch=256, mock=False):
    info = json.load(open(d / "corpus_done.json"))
    N = info["n_passages"]
    emb_path = d / "e5_fp16.npy"
    prog_path = d / "dense_progress.json"
    prog = json.load(open(prog_path)) if prog_path.exists() else {"done_shards": [], "offsets": {}}
    if emb_path.exists():
        E = np.load(emb_path, mmap_mode="r+")
    else:
        E = np.lib.format.open_memmap(emb_path, mode="w+", dtype=np.float16, shape=(N, 768))
    if mock:
        model = MockEncoder()
    else:
        import torch
        from sentence_transformers import SentenceTransformer

        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = SentenceTransformer(cfg["retrieval"]["dense_model"], device=device)
        if device == "cuda":
            model.half()
    off = 0
    t0 = time.time()
    for k, sp in enumerate(shards(d)):
        n_rows = pd.read_parquet(sp, columns=["id"]).shape[0]
        if k in prog["done_shards"]:
            off += n_rows
            continue
        df = pd.read_parquet(sp)
        texts = ("passage: " + df["title"] + ". " + df["text"]).tolist()
        for i in range(0, len(texts), 50_000):
            v = model.encode(
                texts[i : i + 50_000],
                batch_size=batch,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
            E[off + i : off + i + len(v)] = v.astype(np.float16)
        E.flush()
        off += n_rows
        prog["done_shards"].append(k)
        json.dump(prog, open(prog_path, "w"))
        rate = off / max(time.time() - t0, 1)
        print(
            f"   dense shard {k}: {off:,}/{N:,} passages ({rate:,.0f}/s, ETA {(N - off) / max(rate, 1) / 3600:.1f} h)",
            flush=True,
        )
    print("  dense index complete")


def build_bm25(cfg, d, n_jobs=None):
    """Streaming, shard-by-shard sparse BM25 (pod/sparse_bm25.py); bm25s ran out of memory at 21M passages."""
    import os

    from pod.rag.bm25 import build_index

    n_jobs = n_jobs or max(1, min(6, (os.cpu_count() or 2) // 3))
    build_index(d, n_jobs=n_jobs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--only", choices=["dense", "bm25"], default=None)
    ap.add_argument("--mock", action="store_true", help="random embeddings (smoke test)")
    ap.add_argument("--jobs", type=int, default=None, help="parallel workers for the BM25 build (each ~3-4 GB RAM)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    d = WORK / "_wiki18"
    if not (d / "corpus_done.json").exists():
        sys.exit("run prepare_wiki18.py first")
    if args.only in (None, "dense"):
        build_dense(cfg, d, mock=args.mock)
    if args.only in (None, "bm25"):
        build_bm25(cfg, d, args.jobs)


if __name__ == "__main__":
    main()
