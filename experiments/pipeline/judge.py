"""LLM judge (stage 3): P(Yes) from the first output token.

    python experiments/pipeline/judge.py --judge large

Writes work/<ds>/judge_<regime>.parquet.
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from pod.rag.io import generator_for, load_config, save_json, work_path
from pod.rag.llm import judge_messages


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--datasets", nargs="*", default=None)
    ap.add_argument("--judge", choices=["self", "large"], required=True)
    ap.add_argument("--model", default=None, help="override judge model name")
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--gpu-mem", type=float, default=None, help="override vLLM gpu_memory_utilization")
    args = ap.parse_args()
    cfg = load_config(args.config)
    jc = cfg["judges"][args.judge]
    dss = args.datasets or cfg["datasets"]
    model = args.model or jc["model"]
    if args.judge == "self" and not args.model:
        model = generator_for(dss, cfg["generator"]["model"])
    engine = None
    if not args.mock:
        from pod.rag.llm import VLLMEngine

        engine = VLLMEngine(model, args.gpu_mem or jc["gpu_memory_utilization"], cfg["generator"]["max_model_len"])

    for ds in dss:
        print(f"[{ds}] judge={args.judge} model={model}")
        q = pd.read_parquet(work_path(ds, "queries.parquet"))
        c = pd.read_parquet(work_path(ds, "corpus.parquet"))
        ret = pd.read_parquet(work_path(ds, "retrieval.parquet")).set_index("qid").loc[q["qid"]].reset_index()
        gen = pd.read_parquet(work_path(ds, "generation.parquet")).set_index("qid").loc[q["qid"]].reset_index()
        pid2text = dict(zip(c["pid"], c["text"]))
        timing = {}
        if args.mock:
            rng = np.random.default_rng(7 if args.judge == "self" else 8)
            # synthetic judge: noisy view of correctness (large judge less noisy)
            lab = (
                pd.read_parquet(work_path(ds, "labels_tmp.parquet"))
                if work_path(ds, "labels_tmp.parquet").exists()
                else None
            )
            if lab is None:
                from pod.rag.answers import label_answer

                y = np.array([label_answer(a, list(g))[0] for a, g in zip(gen["answer"], q["golds"])])
            else:
                y = lab["y"].to_numpy()
            noise = 1.2 if args.judge == "self" else 0.7
            logit = (2 * y - 1) * 1.5 + rng.normal(0, noise, len(y))
            p_yes = 1 / (1 + np.exp(-logit))
            t = 0.35 * len(q) if args.judge == "self" else 1.6 * len(q)
        else:
            prompts = [
                engine.render(judge_messages(qq, [pid2text[p] for p in pids], a))
                for qq, pids, a in zip(q["question"], ret["prompt_pids"], gen["answer"])
            ]
            p_yes, t = engine.judge(prompts, batch_size=cfg["generator"]["batch_size"])
        timing["judge_ms_per_q"] = 1000 * t / len(q)
        out = pd.DataFrame(
            {"qid": q["qid"], f"p_yes_{args.judge}": p_yes, f"lat_judge_{args.judge}_ms": timing["judge_ms_per_q"]}
        )
        out.to_parquet(work_path(ds, f"judge_{args.judge}.parquet"), index=False)
        save_json({**timing, "model": model}, work_path(ds, f"judge_{args.judge}_timing.json"))
        print(f"  mean P(yes)={np.mean(p_yes):.3f}  {timing}")


if __name__ == "__main__":
    main()
