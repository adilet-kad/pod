"""Reading certification results."""

from __future__ import annotations

import numpy as np
import pandas as pd

from pod.rag.io import RESULTS


def load_results(tag: str) -> pd.DataFrame:
    r = pd.read_json(RESULTS / tag / "seed_results.json")
    r["B_rel"] = r["B_rel"].astype(float).fillna(np.inf)
    if "violation_adj" not in r.columns:
        r["violation_adj"] = r["violation"]
    return r


def main_eps(r: pd.DataFrame) -> float:
    """Smallest eps at which always-judge certifies >= 30% coverage with unlimited budget."""
    aj = r[(r.method == "always_judge") & ~np.isfinite(r.B_rel)].groupby("eps").coverage.mean()
    ok = aj[aj >= 0.3]
    return float(ok.index.min()) if len(ok) else float(aj.index.max())
