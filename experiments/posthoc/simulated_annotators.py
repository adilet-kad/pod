"""Simulated Annotators confidence (Jung et al., 2025) for the two judges of the cascade.

Each judge is prompted N times, each time with K in-context examples of graded answers from a different simulated
annotator, and its confidence is the mean P(Yes) over the N prompts. With one gold label per query this is their
"majority" variant. The N * K queries used as examples are flagged (sa_pool = 1) and left out of the replay.

    python experiments/posthoc/simulated_annotators.py --judge large --datasets hotpotqa squad2

Writes results/posthoc/jung_cascade/<ds>/judge_sa_<judge>.parquet after every pass, so an interrupted run is
still usable.
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

from pod.rag.io import RESULTS, generator_for, load_config, work_path
from pod.rag.llm import JUDGE_SYSTEM, format_passages

OUT = RESULTS / "posthoc" / "jung_cascade"


def user_turn(question, passages, answer, max_chars=1200):
    return (
        f"Passages:\n{format_passages(passages, max_chars)}\n\nQuestion: {question}\n"
        f"Proposed answer: {answer}\n\nIs the proposed answer correct and "
        f"supported by the passages? Answer Yes or No."
    )


def pick_examples(y, refusal, n_annotators, k, seed=13):
    """N disjoint sets of K non-refused queries, alternating correct and wrong answers."""
    rng = np.random.default_rng(seed)
    pos = rng.permutation(np.where((y == 1) & (refusal == 0))[0]).tolist()
    neg = rng.permutation(np.where((y == 0) & (refusal == 0))[0]).tolist()
    sets = []
    for j in range(n_annotators):
        ex = [(pos if (i + j) % 2 == 0 else neg).pop() for i in range(k)]
        sets.append([ex[i] for i in rng.permutation(k)])
    return sets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", choices=["self", "large"], required=True)
    ap.add_argument("--datasets", nargs="+", required=True)
    ap.add_argument("--annotators", type=int, default=2)
    ap.add_argument("--shots", type=int, default=3)
    ap.add_argument("--gpu-mem", type=float, default=None)
    ap.add_argument("--time-budget-min", type=float, default=170, help="no new pass is started that would end later")
    ap.add_argument("--mock", action="store_true", help="no GPU: random scores, to test the plumbing")
    args = ap.parse_args()
    t_start = time.time()
    cfg = load_config()
    jc = cfg["judges"][args.judge]
    model = generator_for(args.datasets, cfg["generator"]["model"]) if args.judge == "self" else jc["model"]
    engine = None
    if not args.mock:
        from pod.rag.llm import VLLMEngine

        engine = VLLMEngine(model, args.gpu_mem or jc["gpu_memory_utilization"], cfg["generator"]["max_model_len"])
    print(f"judge={args.judge} model={model} annotators={args.annotators} shots={args.shots}", flush=True)

    # passes are interleaved over datasets, so every dataset gets annotator 1 before any gets annotator 2
    state = {}
    for ds in args.datasets:
        q = pd.read_parquet(work_path(ds, "queries.parquet"))
        c = pd.read_parquet(work_path(ds, "corpus.parquet"))
        ret = pd.read_parquet(work_path(ds, "retrieval.parquet")).set_index("qid").loc[q["qid"]].reset_index()
        gen = pd.read_parquet(work_path(ds, "generation.parquet")).set_index("qid").loc[q["qid"]].reset_index()
        sig = pd.read_parquet(work_path(ds, "signals.parquet")).set_index("qid").loc[q["qid"]].reset_index()
        pid2text = dict(zip(c["pid"], c["text"]))
        passages = [[pid2text[p] for p in pids] for pids in ret["prompt_pids"]]
        y, refusal = sig["y"].to_numpy().astype(int), sig["refusal"].to_numpy().astype(int)
        sets = pick_examples(y, refusal, args.annotators, args.shots)
        pool = np.zeros(len(q), int)
        pool[[i for s in sets for i in s]] = 1
        scores = []
        f = OUT / ds / f"judge_sa_{args.judge}.parquet"
        if f.exists():  # resume: passes finished by an earlier run
            old = pd.read_parquet(f).set_index("qid").loc[q["qid"]]
            scores = [old[c].to_numpy(float) for c in sorted(c for c in old.columns if c.startswith("sa_pass"))]
            scores = scores[: args.annotators]
            print(f"[{ds}] resuming with {len(scores)} finished pass(es)", flush=True)
        state[ds] = dict(q=q, passages=passages, answers=list(gen["answer"]), y=y, sets=sets, pool=pool, scores=scores)

    last_pass_s = None
    for j in range(args.annotators):
        for ds in args.datasets:
            st = state[ds]
            if len(st["scores"]) > j:
                continue
            elapsed = time.time() - t_start
            if last_pass_s is not None and elapsed + 1.1 * last_pass_s > 60 * args.time_budget_min:
                print(f"[{ds}] annotator {j + 1}: skipped, the time budget would be exceeded", flush=True)
                continue
            shots = []
            for i in st["sets"][j]:
                # one truncated passage per example keeps the prompt short and the shared prefix cacheable
                shots.append(
                    {
                        "role": "user",
                        "content": user_turn(
                            st["q"]["question"].iloc[i], st["passages"][i][:1], st["answers"][i], max_chars=400
                        ),
                    }
                )
                shots.append({"role": "assistant", "content": "Yes" if st["y"][i] == 1 else "No"})
            msgs = [
                [{"role": "system", "content": JUDGE_SYSTEM}]
                + shots
                + [{"role": "user", "content": user_turn(qq, ps, a)}]
                for qq, ps, a in zip(st["q"]["question"], st["passages"], st["answers"])
            ]
            t0 = time.time()
            if args.mock:
                rng = np.random.default_rng(100 + j + (0 if args.judge == "self" else 50))
                noise = 1.2 if args.judge == "self" else 0.7
                p_yes = 1 / (1 + np.exp(-((2 * st["y"] - 1) * 1.5 + rng.normal(0, noise, len(st["y"])))))
                assert all(m[-1]["role"] == "user" for m in msgs)
            else:
                p_yes, _ = engine.judge([engine.render(m) for m in msgs], batch_size=cfg["generator"]["batch_size"])
            last_pass_s = time.time() - t0
            st["scores"].append(np.asarray(p_yes, float))
            out = pd.DataFrame(
                {
                    "qid": st["q"]["qid"],
                    f"sa_p_yes_{args.judge}": np.mean(st["scores"], axis=0),
                    f"sa_n_{args.judge}": len(st["scores"]),
                    "sa_pool": st["pool"],
                    **{f"sa_pass{i}_{args.judge}": v for i, v in enumerate(st["scores"])},
                }
            )
            (OUT / ds).mkdir(parents=True, exist_ok=True)
            out.to_parquet(OUT / ds / f"judge_sa_{args.judge}.parquet", index=False)
            print(
                f"[{ds}] annotator {j + 1}/{args.annotators} done in {last_pass_s / 60:.1f} min "
                f"(total {(time.time() - t_start) / 60:.0f} min)",
                flush=True,
            )


if __name__ == "__main__":
    main()
