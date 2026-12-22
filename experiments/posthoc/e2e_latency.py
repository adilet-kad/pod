"""Measured end-to-end latency of the certified cascade (post-hoc check requested in review).

The paper prices a policy with the mean latency of each stage, measured once on full batches of 256. Here the
policy that PoD certifies at B = 0.5 is executed on a stream of test queries: queries arrive in chunks of
`--arrival` and every stage runs only on the queries the policy sends to it, so the batches are as small and
uneven as they would be when serving. The same stream is timed for always-judge. Decisions are taken from the
logged signals (the replayed stages recompute the same outputs), so only time is measured.

One model is loaded per call:

    python experiments/posthoc/e2e_latency.py --stage gen    --datasets hotpotqa squad2
    python experiments/posthoc/e2e_latency.py --stage nli    --datasets hotpotqa squad2
    python experiments/posthoc/e2e_latency.py --stage judge  --datasets hotpotqa squad2
    python experiments/posthoc/e2e_latency.py --stage report --datasets hotpotqa squad2

Writes results/posthoc/camera_ready/e2e_<ds>_<regime>_<stage>.json and, in the report stage, e2e_latency.csv.
Prefix caching is switched off so that repeated passes over the same prompts are timed alike.
"""

from __future__ import annotations

import argparse
import json
import time
import warnings

import numpy as np
import pandas as pd

from pod.certify import fixed_sequence_certify
from pod.rag.io import RESULTS, generator_for, load_config, load_design, work_path
from pod.rag.replay import build_seed
from pod.rag.results import load_results, main_eps

warnings.filterwarnings("ignore")
OUT = RESULTS / "posthoc" / "camera_ready"
VARIANTS = ("pod", "always_judge", "always_judge_answered")


def plan(ds, regime, cfg, n_sub):
    """The policy PoD certifies at B = 0.5 on the first split, and the stage each test query reaches."""
    df = pd.read_parquet(work_path(ds, "signals.parquet"))
    costs = pd.read_json(work_path(ds, "costs.json"), typ="series").to_dict()
    pc = dict(cfg["pod"])
    tag = f"{ds}_{regime}"
    eps = main_eps(load_results(tag))
    b = build_seed(df, costs, regime, pc, cfg["seed"], methods=["pod_menu"])
    tr, tu, ca, te = b["parts"]
    y, c, c_aj = b["y"], b["c"], b["c_aj"]
    A, cost, judged, params = b["pols"]["pod_menu"]
    keys = [tuple(sorted((k, v) for k, v in q.items() if k != "u")) for q in params]
    groups = pd.factorize(pd.Series(keys).astype(str))[0]
    u_vals = np.array([q["u"] for q in params])
    res = fixed_sequence_certify(
        A[tu],
        y[tu],
        cost[tu],
        A[ca],
        y[ca],
        cost[ca],
        eps,
        0.5 * c_aj,
        float(cost.max()),
        pc["delta"],
        groups=groups,
        u=u_vals,
    )
    sel = res["selected"]
    if sel is None:
        return None
    sub = te[:n_sub]
    cq = cost[sub, sel]
    gen = cq > c["c0"] + 1e-9
    rem = cq - c["c0"] - c["c_gen"] * gen
    nli = gen & (rem >= c["c1"] + c["c2"] - 1e-6)
    jud = gen & (rem >= c["c1"] + c["c2"] + c["c3"] - 1e-6)
    ref = b["refusal"][sub].astype(bool)
    ones = np.ones(len(sub), dtype=bool)
    masks = {
        "pod": {"gen": gen, "nli": nli, "judge": jud},
        # always-judge as the cost model of the paper prices it: every stage on every query
        "always_judge": {"gen": ones, "nli": ones, "judge": ones},
        # a leaner always-judge that skips NLI and the judge when the generator declined
        "always_judge_answered": {"gen": ones, "nli": ~ref, "judge": ~ref},
    }
    info = {
        "tag": tag,
        "eps": eps,
        "n": int(len(sub)),
        "params": params[sel],
        "coverage": float(A[sub, sel].mean()),
        "model_ms_pod": float(cq.mean()),
        "model_ms_always_judge": float(c_aj),
        "model_ms_always_judge_answered": float(c["c0"] + c["c_gen"] + c["c1"] + (~ref).mean() * (c["c2"] + c["c3"])),
        "share_gen": float(gen.mean()),
        "share_nli": float(nli.mean()),
        "share_judge": float(jud.mean()),
    }
    return {"qids": df["qid"].to_numpy()[sub], "masks": masks, "info": info, "b": b, "sub": sub}


def texts(ds, qids):
    q = pd.read_parquet(work_path(ds, "queries.parquet")).set_index("qid").loc[qids].reset_index()
    cp = pd.read_parquet(work_path(ds, "corpus.parquet"))
    ret = pd.read_parquet(work_path(ds, "retrieval.parquet")).set_index("qid").loc[qids].reset_index()
    gen = pd.read_parquet(work_path(ds, "generation.parquet")).set_index("qid").loc[qids].reset_index()
    pid2text = dict(zip(cp["pid"], cp["text"]))
    passages = [[pid2text[p] for p in pids] for pids in ret["prompt_pids"]]
    return list(q["question"]), passages, list(gen["answer"])


def time_stream(n, mask, arrival, run_chunk):
    """Seconds spent when queries arrive in chunks of `arrival` and only those in `mask` are processed."""
    t, done = 0.0, 0
    for i in range(0, n, arrival):
        idx = np.arange(i, min(i + arrival, n))
        idx = idx[mask[idx]]
        if len(idx) == 0:
            continue
        t0 = time.perf_counter()
        run_chunk(idx)
        t += time.perf_counter() - t0
        done += len(idx)
    return t, done


def make_llm(model, gpu_mem, max_len):
    from transformers import AutoTokenizer
    from vllm import LLM

    tok = AutoTokenizer.from_pretrained(model)
    llm = LLM(
        model=model,
        dtype="bfloat16",
        gpu_memory_utilization=gpu_mem,
        max_model_len=max_len,
        enable_prefix_caching=False,
        seed=0,
        trust_remote_code=True,
    )
    render = lambda m: tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True, enable_thinking=False)  # noqa: E731
    return llm, render


def run_stage(args, cfg):
    gc, t_start = cfg["generator"], time.time()
    todo = [ds for ds in args.datasets if not (OUT / f"e2e_{ds}_{args.regime}_{args.stage}.json").exists()]
    if not todo:
        print(f"stage {args.stage}: nothing to do")
        return
    if args.stage == "gen":
        from vllm import SamplingParams

        model = generator_for(todo, gc["model"])
        llm, render = make_llm(model, args.gpu_mem or 0.30, gc["max_model_len"])
        sp = SamplingParams(n=1, temperature=0.0, max_tokens=gc["max_new_tokens"], logprobs=20)
    elif args.stage == "judge":
        from vllm import SamplingParams

        model = generator_for(todo, gc["model"]) if args.regime == "self" else cfg["judges"]["large"]["model"]
        llm, render = make_llm(model, args.gpu_mem or (0.30 if args.regime == "self" else 0.65), gc["max_model_len"])
        sp = SamplingParams(temperature=0.0, max_tokens=1, logprobs=20)
    else:
        from pod.rag.nli import NLI

        model = cfg["nli"]["model"]
        nli = NLI(model, "cuda", cfg["nli"]["batch_size"])
    for ds in todo:
        if (time.time() - t_start) / 60 > args.time_budget_min:
            print(f"[{ds}] skipped, the time budget of {args.time_budget_min} min is used up")
            continue
        pl = plan(ds, args.regime, cfg, args.n)
        if pl is None:
            print(f"[{ds}] PoD certifies nothing on this split; skipped")
            continue
        qs, passages, answers = texts(ds, pl["qids"])
        n = pl["info"]["n"]
        if args.stage == "gen":
            from pod.rag.llm import gen_messages

            prompts = [render(gen_messages(q, p)) for q, p in zip(qs, passages)]
            run = lambda idx: llm.generate([prompts[i] for i in idx], sp, use_tqdm=False)  # noqa: E731
        elif args.stage == "judge":
            from pod.rag.llm import judge_messages

            prompts = [render(judge_messages(q, p, a)) for q, p, a in zip(qs, passages, answers)]
            run = lambda idx: llm.generate([prompts[i] for i in idx], sp, use_tqdm=False)  # noqa: E731
        else:
            hyps = [f'The answer to the question "{q}" is: {a}.' for q, a in zip(qs, answers)]

            def run(idx):
                prem = [p[:2000] for i in idx for p in passages[i]]
                hyp = [hyps[i] for i in idx for _ in passages[i]]
                nli.probs(prem, hyp)

        run(np.arange(min(8, n)))  # untimed warm-up
        recs = []
        for rep in range(args.repeats):
            for arrival in args.arrival:
                for var in VARIANTS:
                    sec, done = time_stream(n, pl["masks"][var][args.stage], arrival, run)
                    recs.append({"variant": var, "arrival": arrival, "repeat": rep, "seconds": sec, "processed": done})
                    print(
                        f"[{ds}] {args.stage} {var:22s} arrival={arrival:<4d} rep={rep}: "
                        f"{done}/{n} queries in {sec:.1f}s",
                        flush=True,
                    )
        json.dump(
            {"info": pl["info"], "model": model, "records": recs},
            open(OUT / f"e2e_{ds}_{args.regime}_{args.stage}.json", "w"),
            indent=1,
        )


def controller_overhead(pl):
    """CPU time per query of the stage scorers and the forecast, the only work the controller adds."""
    from pod.forecast import BetaForecaster
    from pod.scorers import make_scorer

    b, sub = pl["b"], pl["sub"]
    tr, y, X, p, p_oof = b["parts"][0], b["y"], b["X"], b["p"], b["p_oof"]
    t = 0.0
    for k in range(4):
        m = make_scorer(0).fit(X[k][tr], y[tr])
        t0 = time.perf_counter()
        for _ in range(20):
            m.predict_proba(X[k][sub])
        t += (time.perf_counter() - t0) / 20
    for k, j in ((0, 1), (1, 2), (2, 3)):
        fc = BetaForecaster(0)
        fc.fit(X[k][tr], p_oof[k], p_oof[j])
        t0 = time.perf_counter()
        for _ in range(20):
            fc.nu(X[k][sub], p[k][sub])
        t += (time.perf_counter() - t0) / 20
    return 1000 * t / len(sub)


def report(args, cfg):
    rows = []
    for ds in args.datasets:
        files = {s: OUT / f"e2e_{ds}_{args.regime}_{s}.json" for s in ("gen", "nli", "judge")}
        if not all(f.exists() for f in files.values()):
            print(f"[{ds}] stages missing: {[s for s, f in files.items() if not f.exists()]}")
            continue
        J = {s: json.load(open(f)) for s, f in files.items()}
        info = J["gen"]["info"]
        T = {s: pd.DataFrame(J[s]["records"]).groupby(["variant", "arrival"]).seconds.median() for s in J}
        pl = plan(ds, args.regime, cfg, info["n"])
        over = controller_overhead(pl) if pl is not None else float("nan")
        for arrival in sorted({a for _, a in T["gen"].index}):
            ms = {v: 1000 * sum(T[s][(v, arrival)] for s in T) / info["n"] for v in VARIANTS}
            for v in VARIANTS:
                rows.append(
                    {
                        "tag": info["tag"],
                        "arrival": arrival,
                        "variant": v,
                        "n": info["n"],
                        "measured_ms": ms[v],
                        "model_ms": info[f"model_ms_{v}"],
                        "measured_rel": ms[v] / ms["always_judge"],
                        "model_rel": info[f"model_ms_{v}"] / info["model_ms_always_judge"],
                        "gen_s": T["gen"][(v, arrival)],
                        "nli_s": T["nli"][(v, arrival)],
                        "judge_s": T["judge"][(v, arrival)],
                        "controller_ms": over if v == "pod" else 0.0,
                        "coverage": info["coverage"],
                        "share_judge": info["share_judge"],
                        "eps": info["eps"],
                    }
                )
    if not rows:
        return
    R = pd.DataFrame(rows)
    R.to_csv(OUT / "e2e_latency.csv", index=False)
    pd.set_option("display.width", 200)
    print("\n== end-to-end latency per query (ms); rel = share of always-judge; model = cost model of the paper")
    print(
        R[["tag", "arrival", "variant", "measured_ms", "model_ms", "measured_rel", "model_rel", "controller_ms"]]
        .round(3)
        .to_string(index=False)
    )
    print(f"\nwrote {OUT / 'e2e_latency.csv'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["gen", "nli", "judge", "report"], required=True)
    ap.add_argument("--datasets", nargs="+", default=["hotpotqa", "squad2"])
    ap.add_argument("--regime", choices=["self", "large"], default="large")
    ap.add_argument("--n", type=int, default=512, help="test queries in the stream")
    ap.add_argument("--arrival", type=int, nargs="+", default=[256, 32], help="arrival chunk sizes")
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--gpu-mem", type=float, default=None)
    ap.add_argument("--time-budget-min", type=float, default=120, help="no new dataset is started after this")
    args = ap.parse_args()
    cfg = load_config()
    load_design()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.stage == "report":
        report(args, cfg)
    else:
        run_stage(args, cfg)


if __name__ == "__main__":
    main()
