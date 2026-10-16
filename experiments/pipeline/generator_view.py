"""Create a view work/<ds>__<tag>/ that shares queries and retrieval with work/<ds>/ but uses another generator.

python experiments/pipeline/generator_view.py --tag b    # first accessible model in generator_b.candidates
python experiments/pipeline/generator_view.py --tag c    # generator_c.model
"""

from __future__ import annotations

import argparse
import json
import os
import sys

from pod.rag.io import WORK, load_config

SHARED = ["queries.parquet", "corpus.parquet", "retrieval.parquet", "retrieval_timing.json"]


def accessible(model: str) -> bool:
    try:
        from huggingface_hub import hf_hub_download

        hf_hub_download(model, "config.json")
        return True
    except Exception as e:  # noqa: BLE001
        print(f"  {model}: not accessible ({type(e).__name__})")
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--datasets", nargs="*", default=None)
    ap.add_argument("--tag", default="b", help="view tag; its model comes from config generator_<tag>")
    ap.add_argument("--model", default=None, help="override the model")
    args = ap.parse_args()
    cfg = load_config(args.config)
    tag = args.tag
    gcfg = cfg.get(f"generator_{tag}", {})
    model = args.model or gcfg.get("model")
    if model is None:
        model = next((m for m in gcfg.get("candidates", []) if accessible(m)), None)
    if model is None:
        sys.exit(f"no accessible model for generator_{tag}")
    print(f"generator {tag} = {model}")
    for ds in args.datasets or cfg["datasets"]:
        base, view = WORK / ds, WORK / f"{ds}__{tag}"
        if not (base / "retrieval.parquet").exists():
            print(f"  [{ds}] base retrieval missing; run retrieval first")
            continue
        view.mkdir(parents=True, exist_ok=True)
        files = SHARED + [p.name for p in base.glob("rerank_*")]
        for f in files:
            src, dst = base / f, view / f
            if src.exists() and not dst.exists():
                os.symlink(os.path.relpath(src, view), dst)
        prev = json.load(open(view / "gen.json")) if (view / "gen.json").exists() else None
        if prev and prev.get("model") != model:
            print(f"  [{ds}__{tag}] WARNING: view was built with {prev['model']}; keeping it")
            continue
        json.dump({"model": model, "tag": tag}, open(view / "gen.json", "w"))
        print(f"  [{ds}__{tag}] view ready ({len(files)} shared files)")


if __name__ == "__main__":
    main()
