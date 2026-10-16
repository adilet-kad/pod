"""Choose the path-construction design on the development datasets only.

    python experiments/analysis/design.py --datasets squad2 --judges large --seeds 20
    python experiments/analysis/design.py --choose

Writes results/design/<ds>_<judge>.csv and results/design_choice.json.
"""

from __future__ import annotations

import argparse
import sys
import time
import warnings

import numpy as np
import pandas as pd

import pod.certify as C
from pod.rag.io import RESULTS, WORK, load_config, save_json, work_path
from pod.rag.replay import build_seed

warnings.filterwarnings("ignore")
VARIANTS = {
    "best": {"SLICE_SELECT": "best", "SIM_LEVEL": 1.0, "N_PATHS": 1, "START_RULE": "safest"},
    "sim": {"SLICE_SELECT": "simulate", "SIM_LEVEL": 1.0, "N_PATHS": 1, "START_RULE": "safest"},
    "sim_cons": {"SLICE_SELECT": "simulate", "SIM_LEVEL": 0.3, "N_PATHS": 1, "START_RULE": "safest"},
    "sim_2": {"SLICE_SELECT": "simulate", "SIM_LEVEL": 1.0, "N_PATHS": 2, "START_RULE": "safest"},
    "sim_wide": {"SLICE_SELECT": "simulate", "SIM_LEVEL": 1.0, "N_PATHS": 1, "START_RULE": "margin"},
}
DEV = ["squad2", "hotpotqa", "popqa"]
METHODS = ["pod_menu", "fixed_bands"]


def run(ds, judge, pc, seeds, eps_list, budgets):
    df = pd.read_parquet(work_path(ds, "signals.parquet"))
    costs = pd.read_json(work_path(ds, "costs.json"), typ="series").to_dict()
    if f"c3_{judge}" not in costs:
        return pd.DataFrame()
    rows = []
    for s in seeds:
        b = build_seed(df, costs, judge, pc, s, methods=METHODS)
        tr, tu, ca, te = b["parts"]
        y, c_aj = b["y"], b["c_aj"]
        for name, (A, cost, judged, params) in b["pols"].items():
            keys = [tuple(sorted((k, v) for k, v in q.items() if k != "u")) for q in params]
            gid = pd.factorize(pd.Series(keys).astype(str))[0]
            uv = np.array([q["u"] for q in params])
            c_max = float(cost.max())
            for vn, design in VARIANTS.items():
                C.apply_design(design)
                for eps in eps_list:
                    for br in budgets:
                        B = br * c_aj
                        res = C.fixed_sequence_certify(
                            A[tu], y[tu], cost[tu], A[ca], y[ca], cost[ca], eps, B, c_max, pc["delta"], groups=gid, u=uv
                        )
                        ev = C.evaluate(A[te], y[te], cost[te], b["c"]["c0"], res["selected"], c_abstain=b["c"]["c0"])
                        band = 1.645 * np.sqrt(eps * (1 - eps) / max(ev["n_acc"], 1))
                        rows.append(
                            {
                                "ds": ds,
                                "judge": judge,
                                "seed": s,
                                "method": name,
                                "variant": vn,
                                "eps": eps,
                                "B_rel": float(br),
                                "coverage": ev["coverage"],
                                "violation_adj": int(
                                    ev["n_acc"] > 0 and (ev["risk"] > eps + band or ev["cost"] > 1.02 * B)
                                ),
                            }
                        )
    return pd.DataFrame(rows)


def choose(delta):
    files = sorted((RESULTS / "design").glob("*.csv"))
    if not files:
        sys.exit("no design runs found")
    r = pd.concat([pd.read_csv(f) for f in files])
    n = r.groupby("variant").size().min() / max(r.method.nunique(), 1)
    tol = 2 * np.sqrt(delta * (1 - delta) / max(r.seed.nunique(), 1))
    t = r.pivot_table(index="variant", columns="method", values="coverage", aggfunc="mean")
    v = r.groupby("variant").violation_adj.mean()
    cell_v = (
        r.groupby(["variant", "ds", "judge", "method", "eps", "B_rel"]).violation_adj.mean().groupby("variant").max()
    )
    t["viol"], t["worst_cell_viol"] = v, cell_v
    ok = t[t.viol <= delta + tol]
    best = ok.sort_values(["pod_menu", "fixed_bands"], ascending=False).index[0]
    print(t.round(4).to_string())
    print(f"chosen: {best} (settings {r.groupby(['ds', 'judge']).ngroups}, seeds {r.seed.nunique()}, rows {n:.0f})")
    save_json(
        {
            "chosen": best,
            "design": VARIANTS[best],
            "table": t.round(4).reset_index().to_dict(orient="records"),
            "datasets": sorted(r.ds.unique().tolist()),
            "seeds": sorted(r.seed.unique().tolist()),
        },
        RESULTS / "design_choice.json",
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--datasets", nargs="*", default=None)
    ap.add_argument("--judges", nargs="*", default=["large", "self"])
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--seed0", type=int, default=1013, help="design seeds start here (evaluation seeds start at 13)")
    ap.add_argument("--eps", type=float, nargs="+", default=[0.2, 0.25])
    ap.add_argument("--choose", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    pc = cfg["pod"]
    if args.choose:
        choose(pc["delta"])
        return
    dss = args.datasets or [d for base in DEV for d in (base, f"{base}__b") if (WORK / d / "signals.parquet").exists()]
    for ds in dss:
        if ds.split("__")[0] not in DEV:
            sys.exit(f"{ds} is not a development dataset; the wiki-18 datasets are held out from design choices")
        for j in args.judges:
            t0 = time.time()
            r = run(ds, j, pc, range(args.seed0, args.seed0 + args.seeds), args.eps, [0.3, 0.5, 0.7, np.inf])
            if r.empty:
                continue
            (RESULTS / "design").mkdir(parents=True, exist_ok=True)
            r.to_csv(RESULTS / "design" / f"{ds}_{j}.csv", index=False)
            print(
                f"[design {ds}_{j}] {time.time() - t0:.0f}s  "
                + r[r.method == "pod_menu"].groupby("variant").coverage.mean().round(3).to_string().replace("\n", "  ")
            )


if __name__ == "__main__":
    main()
