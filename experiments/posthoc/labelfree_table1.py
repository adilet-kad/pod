"""Table 1 with the label-free tune stage (post-hoc check requested in review).

The main runs rank candidates on the tune split with gold labels for every method. Here the same replay is run
twice per split, once with gold tune labels (must reproduce results/<tag>) and once with the soft scores of the
judge-stacked scorer in their place, as in experiments/analysis/labels.py. The calibration test is unchanged, so
the guarantee is the same in both modes.

    python experiments/posthoc/labelfree_table1.py --datasets hotpotqa --regime large --seeds 100

Writes results/posthoc/camera_ready/labelfree_<ds>_<regime>.csv.
"""

from __future__ import annotations

import argparse
import time
import warnings

import numpy as np
import pandas as pd

from pod.certify import evaluate, fixed_sequence_certify
from pod.rag.io import RESULTS, load_config, load_design, work_path
from pod.rag.replay import build_seed
from pod.rag.results import load_results, main_eps

warnings.filterwarnings("ignore")
OUT = RESULTS / "posthoc" / "camera_ready"
# paper name -> policy family of pod/rag/replay.py
METHODS = {
    "pod": "pod_menu",
    "retr": "stage0_only",
    "token": "stage1_only",
    "nli": "cheap_stack",
    "sem_ent": "se_stack",
    "judge": "always_judge",
}
B_GRID = np.linspace(0.1, 1.0, 10)  # the grid of the main runs, so that B matches to the last bit
BUDGETS = [float(B_GRID[2]), float(B_GRID[4]), float(B_GRID[6]), np.inf]  # 0.3, 0.5, 0.7, unlimited


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", required=True)
    ap.add_argument("--regime", choices=["self", "large"], required=True)
    ap.add_argument("--seeds", type=int, default=100)
    args = ap.parse_args()
    cfg = load_config()
    load_design()
    pc = dict(cfg["pod"])
    delta = pc["delta"]
    OUT.mkdir(parents=True, exist_ok=True)
    for ds in args.datasets:
        tag = f"{ds}_{args.regime}"
        f_out = OUT / f"labelfree_{tag}.csv"
        if f_out.exists():
            print(f"[{tag}] done already")
            continue
        df = pd.read_parquet(work_path(ds, "signals.parquet"))
        costs = pd.read_json(work_path(ds, "costs.json"), typ="series").to_dict()
        if f"p_yes_{args.regime}" not in df or not (RESULTS / tag / "seed_results.json").exists():
            print(f"[{tag}] no logged judge or no main results; skipping")
            continue
        frozen = load_results(tag)
        eps = main_eps(frozen)
        rows, t0 = [], time.time()
        for k in range(args.seeds):
            seed = cfg["seed"] + k
            b = build_seed(df, costs, args.regime, pc, seed, methods=list(METHODS.values()))
            tr, tu, ca, te = b["parts"]
            y, c, c_aj = b["y"], b["c"], b["c_aj"]
            tune = {"gold": y[tu].astype(float), "labelfree": b["p"][3][tu]}
            for name, fam in METHODS.items():
                A, cost, judged, params = b["pols"][fam]
                c_max = float(cost.max())
                keys = [tuple(sorted((kk, v) for kk, v in q.items() if kk != "u")) for q in params]
                groups = pd.factorize(pd.Series(keys).astype(str))[0]
                u_vals = np.array([q["u"] for q in params])
                for tmode, y_tu in tune.items():
                    for br in BUDGETS:
                        B = br * c_aj
                        res = fixed_sequence_certify(
                            A[tu], y_tu, cost[tu], A[ca], y[ca], cost[ca], eps, B, c_max, delta, groups=groups, u=u_vals
                        )
                        sel = res["selected"]
                        ev = evaluate(A[te], y[te], cost[te], c["c0"], sel, c_abstain=c["c0"])
                        rows.append(
                            {
                                "tag": tag,
                                "seed": seed,
                                "method": name,
                                "tune": tmode,
                                "B_rel": br,
                                "eps": eps,
                                "coverage": ev["coverage"],
                                "risk": ev["risk"],
                                "cost_rel": ev["cost"] / c_aj,
                                "judge_rate": float(judged[te, sel].mean()) if sel is not None else 0.0,
                                "violation": int((ev["risk"] > eps) or (ev["cost"] > B)),
                            }
                        )
            if k == 0 or (k + 1) % 10 == 0:
                print(f"[{tag}] split {k + 1}/{args.seeds} ({time.time() - t0:.0f}s)", flush=True)
        R = pd.DataFrame(rows)
        # the gold mode must reproduce the main run of this setting
        fz = frozen[np.isclose(frozen.eps, eps) & frozen.method.isin(METHODS.values())]
        back = {v: k for k, v in METHODS.items()}
        fz = fz.assign(method=fz.method.map(back))[["seed", "method", "B_rel", "coverage"]]
        g = R[R.tune == "gold"].merge(fz, on=["seed", "method"], suffixes=("", "_main"))
        g = g[np.isclose(g.B_rel, g.B_rel_main) | (np.isinf(g.B_rel) & np.isinf(g.B_rel_main))]
        dev = float((g.coverage - g.coverage_main).abs().max()) if len(g) else float("nan")
        print(f"[{tag}] eps={eps}  gold mode against results/{tag}: max |difference| = {dev:.2e} on {len(g)} rows")
        R.to_csv(f_out, index=False)
        print(f"[{tag}] wrote {f_out} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
