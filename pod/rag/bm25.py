"""Memory-bounded BM25 over sharded corpora (hashed term counts, k1 = 0.9, b = 0.4).

Each shard is indexed to a sparse matrix on disk; search streams the shards and keeps a running top-k.
"""

from __future__ import annotations

import json
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import HashingVectorizer

N_FEATURES = 1 << 22
K1, B = 0.9, 0.4


def vectorizer():
    return HashingVectorizer(
        n_features=N_FEATURES,
        alternate_sign=False,
        norm=None,
        lowercase=True,
        token_pattern=r"(?u)\b[a-z0-9]+\b",
        stop_words="english",
        dtype=np.float32,
    )


def _build_shard(args):
    shard_path, out_dir = args
    out = Path(out_dir) / (Path(shard_path).stem + "_tf.npz")
    meta = Path(out_dir) / (Path(shard_path).stem + "_meta.npz")
    if out.exists() and meta.exists():
        m = np.load(meta)
        return str(shard_path), m["df"], m["dl"]
    df = pd.read_parquet(shard_path, columns=["title", "text"])
    X = vectorizer().transform((df["title"] + " " + df["text"]).tolist()).tocsr()
    X.sum_duplicates()
    dl = np.asarray(X.sum(1)).ravel().astype(np.float32)
    dfc = np.bincount(X.indices, minlength=N_FEATURES).astype(np.int32)
    sp.save_npz(out, X, compressed=False)
    np.savez(meta, df=dfc, dl=dl)
    return str(shard_path), dfc, dl


def build_index(corpus_dir: Path, n_jobs: int = 4):
    corpus_dir = Path(corpus_dir)
    out_dir = corpus_dir / "bm25_sparse"
    out_dir.mkdir(exist_ok=True)
    done = out_dir / "index.json"
    if done.exists():
        print("  sparse bm25 index already built")
        return
    shards = sorted(corpus_dir.glob("corpus_*.parquet"))
    t0 = time.time()
    df_total = np.zeros(N_FEATURES, dtype=np.int64)
    n_docs, len_sum = 0, 0.0
    jobs = [(str(s), str(out_dir)) for s in shards]
    if n_jobs <= 1:
        results = map(_build_shard, jobs)
        pool = None
    else:
        pool = get_context("spawn").Pool(n_jobs)
        results = pool.imap(_build_shard, jobs)
    try:
        for k, (_, dfc, dl) in enumerate(results):
            df_total += dfc
            n_docs += len(dl)
            len_sum += float(dl.sum())
            print(f"   bm25 shard {k + 1}/{len(shards)} ({n_docs:,} passages, {time.time() - t0:.0f}s)", flush=True)
    finally:
        if pool is not None:
            pool.close()
            pool.join()
    np.save(out_dir / "df.npy", df_total)
    json.dump(
        {
            "n_docs": n_docs,
            "avgdl": len_sum / n_docs,
            "n_features": N_FEATURES,
            "k1": K1,
            "b": B,
            "shards": [s.stem for s in shards],
        },
        open(done, "w"),
    )
    print(f"  sparse bm25 index built: {n_docs:,} passages, avgdl {len_sum / n_docs:.1f} ({time.time() - t0:.0f}s)")


def search(corpus_dir: Path, queries: list[str], k: int = 10, q_batch: int = 256, log_every: int = 5):
    """Returns (scores (nq, k) float32, global row indices (nq, k) int64), rows in corpus order."""
    out_dir = Path(corpus_dir) / "bm25_sparse"
    info = json.load(open(out_dir / "index.json"))
    df = np.load(out_dir / "df.npy")
    N, avgdl = info["n_docs"], info["avgdl"]
    idf = np.log1p((N - df + 0.5) / (df + 0.5)).astype(np.float32)
    Q = vectorizer().transform(queries).tocsr()
    Q.data[:] = 1.0  # query-term presence (Lucene default)
    Q = Q.multiply(idf[None, :]).tocsr().astype(np.float32)
    QT = Q.T.tocsc()
    nq = Q.shape[0]
    best_s = np.full((nq, k), -np.inf, dtype=np.float32)
    best_i = np.zeros((nq, k), dtype=np.int64)
    offset = 0
    t0 = time.time()
    for si, stem in enumerate(info["shards"]):
        X = sp.load_npz(out_dir / f"{stem}_tf.npz").tocsr()
        dl = np.load(out_dir / f"{stem}_meta.npz")["dl"]
        norm = (K1 * (1 - B + B * dl / avgdl)).astype(np.float32)
        rows = np.repeat(np.arange(X.shape[0]), np.diff(X.indptr))
        tf = X.data
        X.data = (tf * (K1 + 1) / (tf + norm[rows])).astype(np.float32)
        del rows, tf
        for qs in range(0, nq, q_batch):
            S = (X @ QT[:, qs : qs + q_batch]).tocsc()  # docs x batch, sparse
            for j in range(S.shape[1]):
                a, b_ = S.indptr[j], S.indptr[j + 1]
                if b_ == a:
                    continue
                vals, idx = S.data[a:b_], S.indices[a:b_]
                if len(vals) > k:
                    top = np.argpartition(-vals, k - 1)[:k]
                    vals, idx = vals[top], idx[top]
                qi = qs + j
                cs = np.concatenate([best_s[qi], vals])
                ci = np.concatenate([best_i[qi], idx.astype(np.int64) + offset])
                o = np.argsort(-cs, kind="stable")[:k]
                best_s[qi], best_i[qi] = cs[o], ci[o]
        offset += X.shape[0]
        del X
        if (si + 1) % log_every == 0 or si + 1 == len(info["shards"]):
            print(f"   bm25 search shard {si + 1}/{len(info['shards'])} ({time.time() - t0:.0f}s)", flush=True)
    best_s[~np.isfinite(best_s)] = 0.0
    return best_s, best_i
