"""Shared helpers for experiment scripts."""
from __future__ import annotations

import json
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from ..baselines import evaluate_policy, shortest_path, value_iteration
from ..envs.model import MazeModel
from ..spec import MazeSpec

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"


def load_best_params(results: Path | None = None) -> dict:
    """Tuned parameters if tuning has been run, else {} (agents fall back to their defaults)."""
    p = (results or RESULTS) / "tuning" / "best_params.yaml"
    return yaml.safe_load(p.read_text()) if p.exists() else {}


def load_config(path: str | Path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def resolve(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def out_dir(name: str, base: Path | None = None) -> Path:
    d = (base or RESULTS) / name
    d.mkdir(parents=True, exist_ok=True)
    return d


def optimal_reference(spec: MazeSpec, model: MazeModel | None = None) -> dict:
    """Exact ground truth: shortest path (BFS/A*) and the VI optimum under the time limit."""
    model = model or MazeModel(spec)
    sp = shortest_path(spec)
    vi = value_iteration(model)
    ev = evaluate_policy(model, vi.policy)
    return {"steps": sp.steps, "cost": sp.cost(spec), "path": sp.path, "path_method": sp.method,
            "return": ev.expected_return, "success_prob": ev.success_prob, "trap_prob": ev.trap_prob,
            "expected_steps": ev.expected_steps, "vi": vi, "V_start": float(vi.V[model.start])}


def write_csv(df: pd.DataFrame, path: Path) -> Path:
    df.to_csv(path, index=False, float_format="%.6g")
    return path


def run_metadata(config: dict | None = None) -> dict:
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                                text=True, timeout=5).stdout.strip() or None
        dirty = bool(subprocess.run(["git", "status", "--porcelain", "--", "mazebench"], cwd=ROOT,
                                    capture_output=True, text=True, timeout=5).stdout.strip())
    except Exception:
        commit, dirty = None, None
    import torch  # noqa: F401  (version only, imported lazily)
    return {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "git_commit": commit, "code_dirty": dirty,
            "python": platform.python_version(), "numpy": np.__version__, "platform": platform.platform(),
            "torch": __import__("torch").__version__, "config": config}


def save_meta(d: Path, config: dict | None = None, **extra) -> None:
    meta = run_metadata(config)
    meta.update(extra)
    (d / "meta.json").write_text(json.dumps(meta, indent=2, default=str))
