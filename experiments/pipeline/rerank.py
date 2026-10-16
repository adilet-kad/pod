"""Cross-encoder reranker features (stage 0, before generation) and their latency.

Writes work/<ds>/rerank_<model>.parquet.
"""

from __future__ import annotations

import argparse
import gc
import time

import numpy as np
import pandas as pd

from pod.rag.io import load_config, save_json, work_path


def features(scores, cand, prompt_set, tag):
    s = np.asarray(scores, dtype=float)
    o = np.sort(s)[::-1]
    k = len(o)
    z = o - o.max()
    pr = np.exp(z) / np.exp(z).sum()
    in_prompt = np.array([c in prompt_set for c in cand])
    sp = s[in_prompt] if in_prompt.any() else np.array([o[-1]])
    f = {
        "max": o[0],
        "second": o[1] if k > 1 else o[0],
        "margin": o[0] - (o[1] if k > 1 else o[0]),
        "top2_mean": o[:2].mean(),
        "mean5": o[:5].mean(),
        "std": o.std(),
        "n_pos": float((o > 0).sum()),
        "entropy": float(-(pr * np.log(pr + 1e-12)).sum()),
        "prompt_max": sp.max(),
        "prompt_mean": sp.mean(),
        "prompt_second": np.sort(sp)[-2] if len(sp) > 1 else sp.max(),
        "best_in_prompt": float(cand[int(np.argmax(s))] in prompt_set),
    }
    return {f"s0_{tag}_{k_}": float(v) for k_, v in f.items()}


class Reranker:
    def __init__(self, name, device, max_length):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForSequenceClassification.from_pretrained(name).to(device).eval()
        if device == "cuda":
            self.model = self.model.half()
        self.device, self.max_length = device, max_length

    def score(self, queries, passages, batch_size):
        out = []
        with self.torch.no_grad():
            for i in range(0, len(queries), batch_size):
                enc = self.tok(
                    queries[i : i + batch_size],
                    passages[i : i + batch_size],
                    truncation="only_second",
                    max_length=self.max_length,
                    padding=True,
                    return_tensors="pt",
                ).to(self.device)
                logits = self.model(**enc).logits.float()
                out.append(
                    logits[:, 0].cpu().numpy() if logits.shape[1] == 1 else (logits[:, -1] - logits[:, 0]).cpu().numpy()
                )
        if self.device == "cuda":
            self.torch.cuda.synchronize()
        return np.concatenate(out) if out else np.zeros(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--datasets", nargs="*", default=None)
    ap.add_argument("--models", nargs="*", default=None, help="tags from config.rerank.models")
    ap.add_argument("--mock", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    rc = cfg["rerank"]
    tags = args.models or list(rc["models"])
    device = "cpu"
    if not args.mock:
        import torch

        device = "cuda" if torch.cuda.is_available() else "cpu"
    for tag in tags:
        model = None if args.mock else Reranker(rc["models"][tag], device, rc["max_length"])
        for ds in args.datasets or cfg["datasets"]:
            q = pd.read_parquet(work_path(ds, "queries.parquet"))
            c = pd.read_parquet(work_path(ds, "corpus.parquet"))
            ret = pd.read_parquet(work_path(ds, "retrieval.parquet")).set_index("qid").loc[q["qid"]].reset_index()
            pid2text = dict(zip(c["pid"], c["text"]))
            cands = [list(dict.fromkeys(list(b) + list(d))) for b, d in zip(ret["bm25_pids"], ret["dense_pids"])]
            qs, ps, owner = [], [], []
            for i, (qq, cl) in enumerate(zip(q["question"], cands)):
                for pid in cl:
                    qs.append(qq)
                    ps.append(pid2text[pid][:2000])
                    owner.append(i)
            owner = np.array(owner)
            if args.mock:
                rng = np.random.default_rng(3)
                gold = q.set_index("qid").loc[ret["qid"], "gold_pids"].tolist()
                sc = np.array(
                    [
                        rng.normal(2.0 if pid in set(gold[o]) else -1.0, 1.0)
                        for o, pid in zip(owner, [p for cl in cands for p in cl])
                    ]
                )
                t = 0.004 * len(qs)
            else:
                model.score(qs[:64], ps[:64], rc["batch_size"])  # untimed warm-up
                t0 = time.perf_counter()
                sc = model.score(qs, ps, rc["batch_size"])
                t = time.perf_counter() - t0
            rows = []
            for i in range(len(q)):
                m = owner == i
                rows.append(
                    {"qid": q["qid"].iloc[i], **features(sc[m], cands[i], set(ret["prompt_pids"].iloc[i]), tag)}
                )
            out = pd.DataFrame(rows)
            lat = 1000 * t / len(q)
            out[f"lat_rr_{tag}_ms"] = lat
            out.to_parquet(work_path(ds, f"rerank_{tag}.parquet"), index=False)
            save_json(
                {"model": rc["models"][tag], "pairs": len(qs), "ms_per_query": lat},
                work_path(ds, f"rerank_{tag}_timing.json"),
            )
            print(f"[{ds}] {tag}: {len(qs)} pairs, {lat:.1f} ms/query")
        del model
        gc.collect()
        if device == "cuda":
            import torch

            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
