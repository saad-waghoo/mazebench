"""E2: per-maze benchmark of all algorithms with ranked tables."""
from __future__ import annotations

import os
from pathlib import Path

from ..agents import Budget, resolve_algos
from ..envs.generator import generate_maze
from ..eval.bench_io import save_benchmark
from ..eval.runner import run_benchmark
from ..parsers import load_maze
from .common import load_config, out_dir, resolve, save_meta
from .tune_dev import load_best_params


def maze_from_entry(entry: dict):
    if "file" in entry:
        return load_maze(resolve(entry["file"]))
    return generate_maze(**entry["generate"])


def algo_params(algos, use_tuned: bool, results: Path | None = None) -> dict:
    tuned = load_best_params(results) if use_tuned else {}
    return {a: tuned.get(a, {}) for a in algos}


def run(config_path: str | Path = "configs/e2.yaml", results: Path | None = None, n_jobs: int | None = None,
        algos: list[str] | None = None, progress=print) -> dict:
    cfg = load_config(resolve(config_path))
    algos = resolve_algos(algos or cfg["algos"])
    d = out_dir("e2", results)
    params = algo_params(algos, cfg.get("use_tuned_params", True), results)
    n_jobs = n_jobs or max(1, (os.cpu_count() or 2) - 1)
    sections = []
    for entry in cfg["mazes"]:
        spec = maze_from_entry(entry)
        budget = Budget(env_steps=int(entry["env_steps"]))
        progress(f"E2 maze {spec.name}: {len(algos)} algos x {len(cfg['seeds'])} seeds, {budget.env_steps} env steps")
        res = run_benchmark(spec, algos, cfg["seeds"], budget, params=params,
                            eval_every_steps=max(100, budget.env_steps // cfg.get("eval_points", 50)), n_jobs=n_jobs,
                            progress=lambda msg, i, n: progress(f"  [{i}/{n}] {msg}") if progress else None)
        info = save_benchmark(res, d / spec.name, title=f"E2 — {spec.name}")
        sections.append((spec.name, info["markdown"]))
    md = "\n\n".join(m.replace("](fig_", f"](e2/{name}/fig_") for name, m in sections)
    (d / "section.md").write_text(md)
    save_meta(d, cfg, params=params)
    return {"sections": sections}


if __name__ == "__main__":
    run()
