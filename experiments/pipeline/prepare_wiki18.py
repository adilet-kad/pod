"""Prepare the FlashRAG wiki-18 corpus (21M passages, 1M per shard) and the NQ / PopQA test questions."""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import zipfile
from pathlib import Path

import pandas as pd

from pod.rag.io import DATA, WORK, load_config, save_json

REPO = "RUC-NLPIR/FlashRAG_datasets"
SHARD = 1_000_000
_tok = re.compile(r"[a-z0-9]+")
STOP = set(
    """a an the of in on at to for from by with and or is are was were be been being
what which who whom whose when where why how do does did can could would should
this that these those it its as into than then there their they them he she his her""".split()
)


def wiki_dir():
    d = WORK / "_wiki18"
    d.mkdir(parents=True, exist_ok=True)
    return d


def parse_line(line: str):
    o = json.loads(line)
    c = o["contents"]
    title, _, text = c.partition("\n")
    return str(o["id"]), title.strip().strip('"'), text.strip()


def build_corpus(force=False):
    from huggingface_hub import hf_hub_download

    d = wiki_dir()
    done = d / "corpus_done.json"
    if done.exists() and not force:
        info = json.load(open(done))
        print(f"  corpus already built: {info['n_passages']} passages in {info['n_shards']} shards")
        return info
    print("  downloading wiki18_100w.zip (~5 GB) ...")
    zp = hf_hub_download(REPO, "retrieval-corpus/wiki18_100w.zip", repo_type="dataset")
    jsonl = None
    with zipfile.ZipFile(zp) as z:
        names = [n for n in z.namelist() if n.endswith(".jsonl")]
        if not names:
            sys.exit(f"no jsonl inside {zp}: {z.namelist()[:5]}")
        target = DATA / Path(names[0]).name
        if not target.exists():
            print(f"  unzipping {names[0]} -> {target}")
            with z.open(names[0]) as src, open(target, "wb") as dst:
                while True:
                    buf = src.read(1 << 24)
                    if not buf:
                        break
                    dst.write(buf)
        jsonl = target
    print(f"  parsing {jsonl} into parquet shards of {SHARD:,} ...")
    ids, titles, texts, k, n = [], [], [], 0, 0
    df_counts, n_sample = {}, 0
    with open(jsonl, encoding="utf-8") as f:
        for line in f:
            i, t, x = parse_line(line)
            ids.append(i)
            titles.append(t)
            texts.append(x)
            n += 1
            if n % 10 == 0 and n_sample < 2_000_000:  # IDF sample: every 10th passage
                n_sample += 1
                for w in set(_tok.findall((t + " " + x).lower())):
                    df_counts[w] = df_counts.get(w, 0) + 1
            if len(ids) == SHARD:
                pd.DataFrame({"id": ids, "title": titles, "text": texts}).to_parquet(
                    d / f"corpus_{k:03d}.parquet", index=False
                )
                print(f"   shard {k} written ({n:,} passages)", flush=True)
                ids, titles, texts = [], [], []
                k += 1
    if ids:
        pd.DataFrame({"id": ids, "title": titles, "text": texts}).to_parquet(d / f"corpus_{k:03d}.parquet", index=False)
        k += 1
    idf = {w: math.log((n_sample - c + 0.5) / (c + 0.5) + 1.0) for w, c in df_counts.items() if c >= 2}
    json.dump({"n_docs": n_sample, "idf": idf}, open(d / "idf.json", "w"))
    info = {"n_passages": n, "n_shards": k, "jsonl": str(jsonl)}
    save_json(info, done)
    print(f"  corpus: {n:,} passages, {k} shards; IDF vocabulary {len(idf):,}")
    return info


def build_queries(cfg, name, path_in_repo, rng_seed):
    from huggingface_hub import hf_hub_download

    p = hf_hub_download(REPO, path_in_repo, repo_type="dataset")
    rows = [json.loads(l) for l in open(p, encoding="utf-8")]
    q = pd.DataFrame(
        {
            "qid": [str(r["id"]) for r in rows],
            "question": [str(r["question"]).strip() for r in rows],
            "golds": [sorted({str(g).strip() for g in r["golden_answers"] if str(g).strip()}) for r in rows],
        }
    )
    q = q[q.golds.str.len() > 0]
    q["gold_pids"] = [[] for _ in range(len(q))]
    q["answerable"] = 1
    q["gold_any"] = 1  # retrieval hit = an answer alias appears in the prompt passages
    meta = [r.get("metadata") or {} for r in rows]
    if any("s_pop" in m for m in meta):
        q["s_pop"] = [float(m.get("s_pop", float("nan"))) for m in meta][: len(q)]
    q = q.sample(n=min(cfg["n_queries"], len(q)), random_state=rng_seed).reset_index(drop=True)
    out = WORK / name
    out.mkdir(parents=True, exist_ok=True)
    q.to_parquet(out / "queries.parquet", index=False)
    json.dump({"corpus": "_wiki18"}, open(out / "corpus.json", "w"))
    print(f"  [{name}] {len(q)} questions from {path_in_repo}")


def mock_build(cfg, n_pass=6000, n_q=400):
    """Synthetic wiki-18 stand-in: passages mention entity names; questions ask for them."""
    import numpy as np

    global SHARD
    SHARD = 2500
    rng = np.random.default_rng(0)
    d = wiki_dir()
    for p in d.glob("*"):
        p.unlink() if p.is_file() else None
    ents = [f"entity{i}" for i in range(n_pass // 3)]
    ids, titles, texts, k = [], [], [], 0
    df_counts = {}
    for i in range(n_pass):
        e = ents[i % len(ents)]
        t = f"Article {e}"
        x = f"{e} was born in city{i % 97} in year{1900 + i % 120}. " + " ".join(
            f"w{rng.integers(0, 3000)}" for _ in range(40)
        )
        ids.append(str(i))
        titles.append(t)
        texts.append(x)
        for w in set(_tok.findall((t + " " + x).lower())):
            df_counts[w] = df_counts.get(w, 0) + 1
        if len(ids) == SHARD:
            pd.DataFrame({"id": ids, "title": titles, "text": texts}).to_parquet(
                d / f"corpus_{k:03d}.parquet", index=False
            )
            ids, titles, texts = [], [], []
            k += 1
    if ids:
        pd.DataFrame({"id": ids, "title": titles, "text": texts}).to_parquet(d / f"corpus_{k:03d}.parquet", index=False)
        k += 1
    idf = {w: math.log((n_pass - c + 0.5) / (c + 0.5) + 1.0) for w, c in df_counts.items()}
    json.dump({"n_docs": n_pass, "idf": idf}, open(d / "idf.json", "w"))
    save_json({"n_passages": n_pass, "n_shards": k, "jsonl": "mock"}, d / "corpus_done.json")
    for name in ("nq_w18", "popqa_w18"):
        qi = rng.choice(n_pass, size=n_q, replace=False)
        q = pd.DataFrame(
            {
                "qid": [f"{name}-{i}" for i in qi],
                "question": [
                    (
                        f"Who was born where {ents[i % len(ents)]} was born?"
                        if i % 3 == 0
                        else f"Where was {ents[i % len(ents)]} born?"
                    )
                    for i in qi
                ],
                "golds": [[f"city{i % 97}"] for i in qi],
            }
        )
        q["gold_pids"] = [[] for _ in range(len(q))]
        q["answerable"] = 1
        q["gold_any"] = 1
        q["s_pop"] = rng.lognormal(5, 2, len(q))
        out = WORK / name
        out.mkdir(parents=True, exist_ok=True)
        q.to_parquet(out / "queries.parquet", index=False)
        json.dump({"corpus": "_wiki18"}, open(out / "corpus.json", "w"))
    print(f"  mock wiki18: {n_pass} passages, {k} shards, {n_q} questions per dataset")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--mock", action="store_true", help="tiny synthetic corpus/questions (smoke test, no downloads)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.mock:
        mock_build(cfg)
        return
    build_corpus(args.force)
    build_queries(cfg, "nq_w18", "nq/test.jsonl", cfg["seed"])
    build_queries(cfg, "popqa_w18", "popqa/test.jsonl", cfg["seed"])


if __name__ == "__main__":
    main()
