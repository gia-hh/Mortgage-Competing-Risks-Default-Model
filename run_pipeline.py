"""End-to-end pipeline orchestrator.

Usage:
    python run_pipeline.py                # generate synthetic data + run everything
    python run_pipeline.py --no-regen     # reuse existing data/ files

Replace the files in data/ with the real Freddie Mac extracts (same columns) to
run on production data; no module code needs to change.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import yaml

from creditrisk import (evaluate, events, explain, features, ingest, models,
                        split, synth_data)
from creditrisk.config import Config


def load_config(root: Path) -> Config:
    cfg = Config()
    yaml_path = root / "config.yaml"
    if yaml_path.exists():
        overrides = yaml.safe_load(yaml_path.read_text()) or {}
        for k, v in overrides.items():
            if hasattr(cfg, k):
                setattr(cfg, k, v)
    return cfg.resolve(root)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=".", help="project root")
    parser.add_argument("--no-regen", action="store_true",
                        help="reuse existing data/ instead of regenerating")
    args = parser.parse_args()
    root = Path(args.root).resolve()

    cfg = load_config(root)
    rng = np.random.default_rng(cfg.seed)

    print("=" * 70)
    if not args.no_regen or not (cfg.data_dir / "origination.csv").exists():
        synth_data.main(cfg, root)

    data = ingest.run(cfg)
    ev = events.run(cfg, data)
    split_out = split.run(cfg, ev, rng)
    feat = features.run(cfg, data, split_out)
    model_out = models.run(cfg, data, split_out, feat)
    eval_out = evaluate.run(cfg, model_out, split_out["events"])
    explain.run(cfg, model_out, eval_out)
    print("=" * 70)
    print(f"Done. Artifacts written to: {cfg.out_dir}")


if __name__ == "__main__":
    main()
