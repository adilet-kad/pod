"""Greedy answers with token log-probs (stage 1) and sampled answers for semantic entropy.

Writes work/<ds>/generation.parquet. --mock replaces the LLM by a synthetic generator.
"""

from __future__ import annotations

import argparse
import re

import numpy as np
import pandas as pd

from pod.rag.answers import is_refusal, normalize_answer
from pod.rag.io import generator_for, load_config, save_json, work_path
from pod.rag.llm import gen_messages


def stage1_features(sample: dict, prompt_texts: list[str]) -> dict:
    lps = np.array(sample.get("logprobs") or [0.0])
    ents = np.array(sample.get("entropies") or [0.0])
    ans = sample["text"]
    na = normalize_answer(ans)
    grounded = int(
        bool(na) and any(re.search(r"(^|\s)" + re.escape(na) + r"(\s|$)", normalize_answer(p)) for p in prompt_texts)
    )
    return {
        "s1_mean_lp": float(lps.mean()),
        "s1_min_lp": float(lps.min()),
        "s1_sum_lp": float(lps.sum()),
        "s1_mean_ent": float(ents.mean()),
        "s1_max_ent": float(ents.max()),
        "s1_first_p": float(sample.get("first_p") or np.exp(lps[0])),
        "s1_len": int(sample.get("n_out", len(lps))),
        "s1_grounded": grounded,
        "refusal": int(is_refusal(ans)),
    }


def mock_generate(q: pd.DataFrame, ret: pd.DataFrame, pid2text: dict, rng: np.random.Generator, se_n: int):
    """Synthetic generator: correct more often when gold is retrieved; log-probs
    correlated with correctness. Only for a CPU smoke test."""
    rows = []
    for (_, r), (_, t) in zip(q.iterrows(), ret.iterrows()):
        golds = list(r["golds"]) or ["unanswerable"]
        p_ok = 0.75 if t["gold_in_prompt"] else 0.15
        if not r["answerable"]:
            p_ok = 0.0
        correct = rng.random() < p_ok
        if correct:
            text = golds[0]
        elif (not r["answerable"]) and rng.random() < 0.5:
            text = "unanswerable"
        else:
            text = rng.choice(["Paris", "1923", "John Smith", "the river Thames", "blue whale", "unanswerable"])
        n_tok = max(1, len(text.split()))
        base = rng.normal(-0.15 if correct else -0.9, 0.35)
        lps = (base + rng.normal(0, 0.2, n_tok)).clip(-6, 0).tolist()
        ents = (np.abs(rng.normal(0.3 if correct else 1.2, 0.3, n_tok))).tolist()
        greedy = {"text": text, "logprobs": lps, "entropies": ents, "first_p": float(np.exp(lps[0])), "n_out": n_tok}
        samples = [
            greedy["text"]
            if rng.random() < (0.85 if correct else 0.4)
            else rng.choice(["Paris", "1923", "John Smith", "unanswerable", golds[0]])
            for _ in range(se_n)
        ]
        rows.append((greedy, samples))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--datasets", nargs="*", default=None)
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--gpu-mem", type=float, default=None, help="override vLLM gpu_memory_utilization")
    args = ap.parse_args()
    cfg = load_config(args.config)
    gc = cfg["generator"]
    dss = args.datasets or cfg["datasets"]
    model = generator_for(dss, gc["model"])
    print(f"generator model: {model}")
    engine = None
    if not args.mock:
        from pod.rag.llm import VLLMEngine

        engine = VLLMEngine(model, args.gpu_mem or gc["gpu_memory_utilization"], gc["max_model_len"])

    for ds in dss:
        print(f"[{ds}]")
        q = pd.read_parquet(work_path(ds, "queries.parquet"))
        c = pd.read_parquet(work_path(ds, "corpus.parquet"))
        ret = pd.read_parquet(work_path(ds, "retrieval.parquet")).set_index("qid").loc[q["qid"]].reset_index()
        pid2text = dict(zip(c["pid"], c["text"]))
        prompt_texts = [[pid2text[p] for p in pids] for pids in ret["prompt_pids"]]
        timing = {}

        if args.mock:
            rng = np.random.default_rng(cfg["seed"])
            res = mock_generate(q, ret, pid2text, rng, gc["se_samples"])
            greedy = [g for g, _ in res]
            se_texts = [s for _, s in res]
            timing["gen_ms_per_q"] = 450.0
            timing["se_ms_per_q"] = 450.0 * gc["se_samples"] * 0.6
            n_in = [300] * len(q)
        else:
            prompts = [engine.render(gen_messages(qq, pt)) for qq, pt in zip(q["question"], prompt_texts)]
            n_in = [engine.n_tokens(p) for p in prompts]
            print(f"  greedy generation: {len(prompts)} prompts, mean prompt tokens {np.mean(n_in):.0f}")
            out, t = engine.generate(
                prompts, max_tokens=gc["max_new_tokens"], logprobs=20, n=1, temperature=0.0, batch_size=gc["batch_size"]
            )
            greedy = [o[0] for o in out]
            timing["gen_ms_per_q"] = 1000 * t / len(prompts)
            print(f"  semantic-entropy samples: n={gc['se_samples']} at T={gc['se_temperature']}")
            out_se, t_se = engine.generate(
                prompts,
                max_tokens=gc["max_new_tokens"],
                logprobs=0,
                n=gc["se_samples"],
                temperature=gc["se_temperature"],
                top_p=0.95,
                batch_size=gc["batch_size"],
            )
            se_texts = [[s["text"] for s in o] for o in out_se]
            timing["se_ms_per_q"] = 1000 * t_se / len(prompts)

        rows = []
        for i in range(len(q)):
            f = stage1_features(greedy[i], prompt_texts[i])
            rows.append(
                {
                    "qid": q["qid"].iloc[i],
                    "answer": greedy[i]["text"],
                    "n_in_tokens": n_in[i],
                    "se_samples": list(se_texts[i]),
                    **f,
                }
            )
        out = pd.DataFrame(rows)
        out["lat_gen_ms"] = timing["gen_ms_per_q"]
        out["lat_se_ms"] = timing["se_ms_per_q"]
        out.to_parquet(work_path(ds, "generation.parquet"), index=False)
        save_json({**timing, "model": model}, work_path(ds, "generation_timing.json"))
        print(f"  refusal rate={out['refusal'].mean():.3f}  grounded={out['s1_grounded'].mean():.3f}  {timing}")


if __name__ == "__main__":
    main()
