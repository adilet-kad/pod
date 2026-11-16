"""Paths, configuration and small I/O helpers."""

from __future__ import annotations

import json
import os
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import yaml


def _root() -> Path:
    if "POD_ROOT" in os.environ:
        return Path(os.environ["POD_ROOT"])
    repo = Path(__file__).resolve().parents[2]
    return repo if (repo / "configs").is_dir() else Path.cwd()


ROOT = _root()
DATA = ROOT / "data"
WORK = ROOT / "work"
RESULTS = ROOT / "results"
for _d in (DATA, WORK, RESULTS):
    _d.mkdir(parents=True, exist_ok=True)
CONFIGS = next(
    (d for d in (Path(__file__).resolve().parents[2] / "configs", ROOT / "configs") if d.is_dir()), ROOT / "configs"
)


def load_config(path: str | None = None) -> dict:
    path = path or os.environ.get("POD_CONFIG", str(CONFIGS / "default.yaml"))
    with open(path) as f:
        return yaml.safe_load(f)


def work_path(dataset: str, name: str) -> Path:
    d = WORK / dataset
    d.mkdir(parents=True, exist_ok=True)
    return d / name


def save_json(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=_json_default)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


@contextmanager
def timer(store: dict, key: str):
    t0 = time.perf_counter()
    yield
    store[key] = store.get(key, 0.0) + (time.perf_counter() - t0)


def generator_for(datasets, default):
    """Generator model of the dataset views (work/<ds>/gen.json), else the config default."""
    models = set()
    for ds in datasets:
        p = work_path(ds, "gen.json")
        models.add(json.load(open(p))["model"] if p.exists() else default)
    if len(models) > 1:
        sys.exit(f"datasets use different generators {models}; run them in separate calls")
    return models.pop()


def load_design() -> dict:
    """Apply the path design chosen by experiments/analysis/design.py, if it exists."""
    from pod.certify import apply_design

    f = RESULTS / "design_choice.json"
    return apply_design(json.load(open(f))["design"] if f.exists() else None)
