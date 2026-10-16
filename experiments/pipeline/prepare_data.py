"""Download SQuAD 2.0, HotpotQA (distractor) and PopQA and write work/<ds>/{queries,corpus}.parquet.

PopQA gets a Wikipedia passage pool: subject articles, same-name articles and random distractors.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import urllib.request
from pathlib import Path

import pandas as pd

from pod.rag.io import DATA, load_config, work_path

SQUAD_URLS = {
    "dev": [
        "https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json",
        "https://raw.githubusercontent.com/rajpurkar/SQuAD-explorer/master/dataset/dev-v2.0.json",
    ],
    "train": [
        "https://rajpurkar.github.io/SQuAD-explorer/dataset/train-v2.0.json",
        "https://raw.githubusercontent.com/rajpurkar/SQuAD-explorer/master/dataset/train-v2.0.json",
    ],
}
HOTPOT_URLS = [
    "http://curtis.ml.cmu.edu/datasets/hotpot/hotpot_dev_distractor_v1.json",
    "https://huggingface.co/datasets/hotpotqa/hotpot_qa/resolve/main/data/hotpot_dev_distractor_v1.json",
]


def download(urls, dest: Path):
    if dest.exists() and dest.stat().st_size > 1000:
        print(f"  cached {dest.name}")
        return dest
    last = None
    for u in urls:
        try:
            print(f"  downloading {u}")
            urllib.request.urlretrieve(u, dest)
            return dest
        except Exception as e:  # noqa: BLE001
            last = e
            print(f"   failed: {e}")
    raise RuntimeError(f"could not download {dest.name}: {last}")


def pid(text: str) -> str:
    return hashlib.md5(text.encode("utf-8")).hexdigest()[:16]


def build_squad2(cfg, rng):
    dev = json.load(open(download(SQUAD_URLS["dev"], DATA / "squad_dev-v2.0.json")))
    corpus, queries = {}, []
    for art in dev["data"]:
        for para in art["paragraphs"]:
            ctx = para["context"].strip()
            p = pid(ctx)
            corpus[p] = {"pid": p, "title": art["title"], "text": ctx, "source": "dev"}
            for qa in para["qas"]:
                golds = sorted({a["text"].strip() for a in qa.get("answers", [])})
                unans = bool(qa.get("is_impossible", False)) or len(golds) == 0
                queries.append(
                    {
                        "qid": qa["id"],
                        "question": qa["question"].strip(),
                        "golds": golds,
                        "gold_pids": [p],
                        "answerable": int(not unans),
                    }
                )
    n_dev = len(corpus)
    # harder pool: add train paragraphs (retrieval must find the right one)
    pool = cfg["retrieval"]["squad_pool_size"]
    if pool > n_dev:
        try:
            train = json.load(open(download(SQUAD_URLS["train"], DATA / "squad_train-v2.0.json")))
            tp = []
            for art in train["data"]:
                for para in art["paragraphs"]:
                    tp.append((art["title"], para["context"].strip()))
            rng.shuffle(tp)
            for title, ctx in tp[: pool - n_dev]:
                p = pid(ctx)
                corpus.setdefault(p, {"pid": p, "title": title, "text": ctx, "source": "train"})
        except Exception as e:  # noqa: BLE001
            print(f"  WARNING: train paragraphs unavailable ({e}); pool = dev only ({n_dev})")
    q = pd.DataFrame(queries)
    # stratified sample by answerability
    n = min(cfg["n_queries"], len(q))
    parts = [
        q[q["answerable"] == a].sample(n=min((q["answerable"] == a).sum(), n // 2), random_state=cfg["seed"])
        for a in (0, 1)
    ]
    q = pd.concat(parts).sample(frac=1, random_state=cfg["seed"]).reset_index(drop=True)
    c = pd.DataFrame(list(corpus.values()))
    return q, c


def load_hotpot_dev():
    """Official JSON (two mirrors), else the Hugging Face copy converted to the same schema."""
    try:
        return json.load(open(download(HOTPOT_URLS, DATA / "hotpot_dev_distractor_v1.json")))
    except Exception as e:  # noqa: BLE001
        print(f"  official JSON unavailable ({e}); trying Hugging Face datasets")
        from datasets import load_dataset

        ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation")
        out = []
        for ex in ds:
            ctx = [[t, s] for t, s in zip(ex["context"]["title"], ex["context"]["sentences"])]
            sf = [[t, i] for t, i in zip(ex["supporting_facts"]["title"], ex["supporting_facts"]["sent_id"])]
            out.append(
                {
                    "_id": ex["id"],
                    "question": ex["question"],
                    "answer": ex["answer"],
                    "context": ctx,
                    "supporting_facts": sf,
                    "type": ex.get("type", ""),
                    "level": ex.get("level", ""),
                }
            )
        json.dump(out, open(DATA / "hotpot_dev_distractor_v1.json", "w"))
        return out


def build_hotpotqa(cfg, rng):
    dev = load_hotpot_dev()
    corpus, queries = {}, []
    for ex in dev:
        title2pid = {}
        for title, sents in ex["context"]:
            text = f"{title}. " + " ".join(s.strip() for s in sents)
            p = pid(text)
            corpus[p] = {"pid": p, "title": title, "text": text, "source": "dev"}
            title2pid[title] = p
        gold_titles = sorted({t for t, _ in ex["supporting_facts"]})
        queries.append(
            {
                "qid": ex["_id"],
                "question": ex["question"].strip(),
                "golds": [ex["answer"].strip()],
                "gold_pids": [title2pid[t] for t in gold_titles if t in title2pid],
                "answerable": 1,
                "qtype": ex.get("type", ""),
                "level": ex.get("level", ""),
            }
        )
    q = (
        pd.DataFrame(queries)
        .sample(n=min(cfg["n_queries"], len(queries)), random_state=cfg["seed"])
        .reset_index(drop=True)
    )
    c = pd.DataFrame(list(corpus.values()))
    return q, c


def load_popqa_rows():
    from datasets import load_dataset

    return load_dataset("akariasai/PopQA", split="test").to_pandas()


def iter_wiki_row_groups(pc):
    """Yield (title_list, read_text_fn) per parquet row group of the Wikipedia dump."""
    import pyarrow.parquet as papq
    from huggingface_hub import HfApi, hf_hub_download

    files = sorted(
        f
        for f in HfApi().list_repo_files("wikimedia/wikipedia", repo_type="dataset")
        if f.startswith(pc["wiki_config"] + "/") and f.endswith(".parquet")
    )
    if pc.get("max_shards"):
        files = files[: pc["max_shards"]]
    print(f"  wikipedia {pc['wiki_config']}: {len(files)} parquet shards (downloaded once into the HF cache)")
    for k, f in enumerate(files):
        path = hf_hub_download("wikimedia/wikipedia", f, repo_type="dataset")
        pf = papq.ParquetFile(path)
        for rg in range(pf.num_row_groups):
            titles = pf.read_row_group(rg, columns=["title"]).column(0).to_pylist()
            yield titles, (lambda idx, pf=pf, rg=rg: pf.read_row_group(rg, columns=["title", "text"]).take(idx))
        print(f"   shard {k + 1}/{len(files)} scanned", flush=True)


def chunk_article(title, text, words, cap):
    toks = text.split()
    out = []
    for i in range(0, len(toks), words):
        if len(out) >= cap:
            break
        out.append(f"{title}. " + " ".join(toks[i : i + words]))
    return out


def build_popqa(cfg, rng, rows=None, wiki=None):
    import re as _re

    import numpy as np

    from pod.rag.answers import normalize_answer

    pc = cfg["popqa"]
    pq = rows if rows is not None else load_popqa_rows()
    pq = pq.sample(n=min(cfg["n_queries"], len(pq)), random_state=cfg["seed"]).reset_index(drop=True)
    norm_t = lambda t: str(t).replace("_", " ").strip()  # noqa: E731
    gold_titles = set(norm_t(t) for t in pq["s_wiki_title"])
    names = set(str(n).strip() for n in pq["subj"])
    nrng = np.random.default_rng(cfg["seed"])
    p_rand = pc["n_random_articles"] / pc.get("approx_articles", 6_400_000)
    name_count = {}
    articles = {}  # title -> (kind, text)
    for titles, read in wiki if wiki is not None else iter_wiki_row_groups(pc):
        pick, kinds = [], []
        u = nrng.random(len(titles))
        for i, t in enumerate(titles):
            if t in articles:
                continue
            if t in gold_titles:
                pick.append(i)
                kinds.append("gold")
                continue
            base = t.split(" (")[0].strip()
            if base in names and name_count.get(base, 0) < pc["max_same_name"]:
                name_count[base] = name_count.get(base, 0) + 1
                pick.append(i)
                kinds.append("same_name")
            elif u[i] < p_rand:
                pick.append(i)
                kinds.append("random")
        if pick:
            tbl = read(pick)
            for t, x, kd in zip(tbl.column("title").to_pylist(), tbl.column("text").to_pylist(), kinds):
                articles[t] = (kd, x)
    corpus, title2pids = {}, {}
    for t, (kd, x) in articles.items():
        cap = pc["max_passages_gold"] if kd == "gold" else pc["max_passages_other"]
        for ps in chunk_article(t, x, pc["words_per_passage"], cap):
            p = pid(ps)
            corpus[p] = {"pid": p, "title": t, "text": ps, "source": kd}
            title2pids.setdefault(t, []).append(p)
    queries, found = [], 0
    for _, r in pq.iterrows():
        golds = r["possible_answers"]
        golds = json.loads(golds) if isinstance(golds, str) else list(golds)
        golds = sorted({str(g).strip() for g in golds if str(g).strip()})
        t = norm_t(r["s_wiki_title"])
        gp = []
        if t in title2pids:
            found += 1
            pats = [
                _re.compile(r"(^|\s)" + _re.escape(normalize_answer(g)) + r"(\s|$)")
                for g in golds
                if normalize_answer(g)
            ]
            gp = [p for p in title2pids[t] if any(pt.search(normalize_answer(corpus[p]["text"])) for pt in pats)]
        queries.append(
            {
                "qid": str(r["id"]),
                "question": str(r["question"]).strip(),
                "golds": golds,
                "gold_pids": gp,
                "answerable": 1,
                "gold_any": 1,
                "s_pop": float(r["s_pop"]),
                "prop": str(r["prop"]),
            }
        )
    q = pd.DataFrame(queries)
    c = pd.DataFrame(list(corpus.values()))
    kinds = pd.Series([v[0] for v in articles.values()]).value_counts().to_dict()
    print(
        f"  articles by kind {kinds}; subject article found for {found}/{len(q)} questions; "
        f"answer in subject article for {(q.gold_pids.str.len() > 0).mean():.2f}"
    )
    return q, c


BUILDERS = {"squad2": build_squad2, "hotpotqa": build_hotpotqa, "popqa": build_popqa}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--datasets", nargs="*", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    rng = random.Random(cfg["seed"])
    for ds in args.datasets or cfg["datasets"]:
        print(f"[{ds}]")
        q, c = BUILDERS[ds](cfg, rng)
        q.to_parquet(work_path(ds, "queries.parquet"), index=False)
        c.to_parquet(work_path(ds, "corpus.parquet"), index=False)
        print(f"  queries={len(q)}  corpus passages={len(c)}  answerable share={q['answerable'].mean():.2f}")


if __name__ == "__main__":
    main()
