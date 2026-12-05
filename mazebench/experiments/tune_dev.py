"""Run the hyper-parameter search on DEV mazes and save results/tuning/best_params.yaml."""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import yaml

from ..envs.generator import generate_maze
from ..eval.tuning import tune
from .common import RESULTS, load_config, out_dir, resolve, save_meta, write_csv


def dev_mazes(cfg: dict):
    return [generate_maze(**m) for m in cfg["dev_mazes"]]


def run(config_path: str | Path = "configs/tuning.yaml", results: Path | None = None, n_jobs: int | None = None,
        algos: list[str] | None = None, progress=print) -> dict:
    cfg = load_config(resolve(config_path))
    d = out_dir("tuning", results)
    mazes = dev_mazes(cfg)
    n_jobs = n_jobs or max(1, (os.cpu_count() or 2) - 1)
    best_path = d / "best_params.yaml"
    best_all = yaml.safe_load(best_path.read_text()) if best_path.exists() else {}
    trials_all = []
    for algo in algos or cfg["algos"]:
        n_trials = cfg.get("n_trials_per_algo", {}).get(algo, cfg["n_trials"])
        best, trials = tune(algo, mazes, cfg["tuning_seeds"], cfg["env_steps"], n_trials,
                            cfg["sampler_seed"], n_jobs,
                            progress=lambda msg, i, n: progress(msg) if progress else None)
        best_all[algo] = best
        trials_all.append(trials)
        best_path.write_text(yaml.safe_dump(best_all, sort_keys=True))
        progress(f"tuned {algo}: {best}")
    trials_path = d / "trials.csv"
    new = pd.concat(trials_all, ignore_index=True)
    if trials_path.exists():
        old = pd.read_csv(trials_path)
        new = pd.concat([old[~old.algo.isin(new.algo.unique())], new], ignore_index=True)
    write_csv(new, trials_path)
    save_meta(d, cfg, dev_maze_names=[m.name for m in mazes])
    return best_all


def load_best_params(results: Path | None = None) -> dict:
    """Tuned parameters if tuning has been run, else {} (agents fall back to their defaults)."""
    p = (results or RESULTS) / "tuning" / "best_params.yaml"
    return yaml.safe_load(p.read_text()) if p.exists() else {}


if __name__ == "__main__":
    run()
