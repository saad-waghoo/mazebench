"""What the web app does, without the web server: used by server.py (FastAPI) and by browser.py
(the static build, which runs this same Python in the visitor's browser with Pyodide).

No metric is computed here: everything comes from the parsers, the exact baselines and the benchmark
runner, exactly as in the CLI and the experiments.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Optional

import numpy as np

from ..agents import ALL_AGENTS, DEEP_AGENTS, TABULAR_AGENTS
from ..baselines import greedy_rollout
from ..envs import GridMazeEnv, MazeModel
from ..envs.generator import generate_maze
from ..eval.bench_io import save_benchmark
from ..eval.runner import BenchmarkResult, curve_band
from ..experiments.common import ROOT, optimal_reference
from ..parsers import MazeError, parse_maze, validate
from ..viz.plots import pretty
from .jobs import check_request

AGENT_TEXT = {   # one plain-language line per learner, shown next to its switch
    "q_learning": "Learns from the best move it could make next. Bold.",
    "sarsa": "Learns from the move it actually makes. More careful near traps.",
    "expected_sarsa": "Averages over its possible next moves. Steady.",
    "double_q": "Keeps two opinions per move, so it is less over-confident.",
    "q_lambda": "Spreads each reward back along the recent path.",
    "sarsa_lambda": "A careful learner with a memory of the recent path.",
    "dyna_q": "Replays memories to practise in its head. Learns fast.",
    "dqn": "A small neural network instead of a table. Slower.",
    "double_dqn": "DQN with two opinions per move.",
}
EXAMPLE_TEXT = {
    "original.txt": ("Original lab maze", "from the lab project"),
    "original_slippery.json": ("Icy original", "same maze, slippery"),
    "cliff.json": ("Cliff walk", "traps along one edge"),
    "multi_goal.json": ("Two exits", "different rewards"),
    "mud_costs.json": ("Mud field", "some squares cost more"),
    "small.csv": ("Tiny maze", "CSV format"),
}



class RequestError(Exception):
    """A request the app refuses; .errors are shown to the user, .status is the HTTP status."""
    def __init__(self, errors: list[str], status: int = 400):
        super().__init__(errors[0] if errors else "bad request")
        self.errors, self.status = errors, status


# ----------------------------------------------------------------------------- helpers
def clean(x):
    """JSON-safe: numpy -> python, NaN/inf -> None, tuples -> lists."""
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, np.ndarray):
        return clean(x.tolist())
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        x = float(x)
        return None if math.isnan(x) or math.isinf(x) else x
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def is_json(text: str) -> bool:
    return text.lstrip().startswith("{")


def preview_grid(text: str) -> Optional[list[str]]:
    """Best-effort grid of a (possibly invalid) text maze, so the board can show work in progress."""
    if is_json(text):
        try:
            return parse_maze(text, "json").grid
        except MazeError:
            return None
    rows = [r.rstrip() for r in text.splitlines() if r.strip() and not r.lstrip().startswith(";")][:60]
    if not rows:
        return None
    w = min(max(len(r) for r in rows), 60)
    return ["".join(ch if ch in "SGT#." else "." for ch in r[:w].ljust(w, ".")) for r in rows]


def episode(spec, policy) -> list:
    """One sampled episode of a fixed policy (slip is random; env seed 0), as a list of cells."""
    env = GridMazeEnv(spec)
    env.reset(seed=0)
    model = env.model
    s, cells = model.start, [model.cells[model.start]]
    for _ in range(min(spec.max_steps, 400)):
        s, _, term, trunc, _ = env.step(int(policy[s]))
        cells.append(model.cells[s])
        if term or trunc:
            break
    return cells


def maze_payload(spec) -> dict:
    model = MazeModel(spec)
    opt = optimal_reference(spec, model)
    vi = opt["vi"]
    return {
        "grid": spec.grid, "rows": spec.rows, "cols": spec.cols, "slip": spec.slip_prob, "name": spec.name,
        "n_goals": len(spec.goals), "n_traps": len(spec.traps), "max_steps": spec.max_steps, "gamma": spec.gamma,
        "cells": model.cells, "terminal": model.terminal,
        "optimal": {"steps": opt["steps"], "cost": opt["cost"], "path": opt["path"], "method": opt["path_method"],
                    "success_prob": opt["success_prob"], "trap_prob": opt["trap_prob"], "return": opt["return"],
                    "V": vi.V, "policy": vi.policy, "episode": episode(spec, vi.policy)},
    }


def parse_request(text: str, slip: float, filename: Optional[str] = None):
    """(spec or None, normalised text, errors, warnings, shortest-path steps)."""
    fmt = "csv" if filename and filename.lower().endswith(".csv") else None
    try:
        spec = parse_maze(text, fmt)
    except MazeError as e:
        return None, text, e.errors, [], None
    if fmt == "csv":
        text = spec.text()
    if not is_json(text):
        spec.slip_prob = float(slip)
    rep = validate(spec)
    if not rep.ok:
        return None, text, rep.errors, rep.warnings, None
    return spec, text, [], rep.warnings, rep.info.get("shortest_path_steps")


# ----------------------------------------------------------------------------- the app's answers
def config_payload(lim: dict, tuned_params: dict, timing: dict) -> dict:
    allowed = [a for a in ALL_AGENTS if lim["allow_deep"] or a not in DEEP_AGENTS]
    presets = {"Recommended": ["q_learning", "sarsa", "expected_sarsa", "dyna_q"],
               "Classic pair": ["q_learning", "sarsa"], "All tabular": list(TABULAR_AGENTS)}
    if lim["allow_deep"]:
        presets["Everything"] = allowed
    examples = []
    for p in sorted((ROOT / "examples").glob("*.*")):
        text = p.read_text(encoding="utf-8-sig")
        spec = parse_maze(text, "csv" if p.suffix == ".csv" else None)
        label, blurb = EXAMPLE_TEXT.get(p.name, (p.stem, ""))
        examples.append({"file": p.name, "name": p.stem, "label": label, "blurb": blurb,
                         "text": spec.text() if p.suffix == ".csv" else text, "grid": spec.grid,
                         "rows": spec.rows, "cols": spec.cols, "slip": spec.slip_prob})
    examples.sort(key=lambda e: list(EXAMPLE_TEXT).index(e["file"]) if e["file"] in EXAMPLE_TEXT else 99)
    return clean({
        "limits": {k: lim[k] for k in ("max_rows", "max_cols", "max_seeds", "max_env_steps", "max_total_env_steps",
                                       "deep_max_env_steps", "deep_max_seeds", "allow_deep", "local",
                                       "workers_per_job")},
        "agents": [{"key": a, "name": pretty(a), "desc": AGENT_TEXT.get(a, ""), "deep": a in DEEP_AGENTS}
                   for a in allowed],
        "presets": presets, "tuned_available": bool(tuned_params), "examples": examples, "timing": timing,
        "browser": bool(lim.get("browser")),
    })


def maze_response(text: str, slip: float = 0.0, filename: Optional[str] = None) -> dict:
    spec, text, errors, warnings, steps = parse_request(text, slip, filename)
    out = {"ok": spec is not None, "errors": errors, "warnings": warnings, "text": text, "json": is_json(text),
           "preview": preview_grid(text)}
    if spec is not None:
        out["maze"] = maze_payload(spec)
        out["shortest_steps"] = steps
    return clean(out)


def generate_response(size: int = 12, traps: int = 2, seed: int = 0, density: float = 0.35,
                      algorithm: str = "backtracker") -> dict:
    try:
        spec = generate_maze(int(size), seed=int(seed), n_traps=int(traps), wall_density=float(density),
                             algorithm=algorithm)
    except (ValueError, RuntimeError) as e:
        raise RequestError([str(e)])
    return {"text": spec.text(), "name": f"generated_{size}x{size}_s{seed}"}


def prepare_run(text: str, slip: float, algos: list[str], n_seeds: int, env_steps: int, tuned: bool, name: str,
                lim: dict, tuned_params: dict):
    """(spec, params) for a run the caps allow, else RequestError."""
    spec, _, errors, _, _ = parse_request(text, slip)
    if spec is None:
        raise RequestError(["The maze isn't valid yet."] + errors)
    spec.name = (name or "maze").strip().replace(" ", "_")[:60] or "maze"
    errs = check_request(spec, algos, int(n_seeds), int(env_steps), lim)
    if errs:
        raise RequestError(errs)
    return spec, {a: (tuned_params.get(a, {}) if tuned else {}) for a in algos}


def result_payload(res: BenchmarkResult, env_steps: int, n_seeds: int, seconds: float, parallel: int,
                   timing: dict) -> dict:
    """Everything the results section shows. Also records measured speed in timing (for runtime estimates)."""
    spec = res.spec
    model = MazeModel(spec)
    for _, r in res.per_seed.groupby("algo"):
        timing["rates"][r.algo.iloc[0]] = float(r.wall_time.mean()) / max(1, env_steps)
    timing["overhead"] = max(0.0, seconds - float(res.per_seed.wall_time.sum()) / max(1, parallel))
    runs = []
    for (algo, seed), run in res.runs.items():
        row = res.per_seed[(res.per_seed.algo == algo) & (res.per_seed.seed == seed)].iloc[0]
        states = greedy_rollout(model, run["policy"])
        runs.append({"algo": algo, "seed": seed, "policy": run["policy"],
                     "values": None if run["Q"] is None else np.asarray(run["Q"]).max(axis=1),
                     "path": [model.cells[s] for s in states], "reached": bool(model.is_goal[states[-1]]),
                     "episode": episode(spec, run["policy"]),
                     **{k: row[k] for k in ("success_prob", "regret", "path_gap", "trap_prob", "steps_to_95",
                                            "wall_time")}})
    curves = {a: {m: curve_band(res.curves, a, m).to_dict(orient="list") for m in ("success_prob", "regret")}
              for a in res.summary.algo}
    best_algo, best_seed = res.best()
    return clean({"maze": maze_payload(spec), "summary": res.summary.to_dict(orient="records"), "runs": runs,
                  "curves": curves, "best": {"algo": best_algo, "seed": best_seed},
                  "names": {a: pretty(a) for a in res.summary.algo}, "seconds": seconds,
                  "n_seeds": n_seeds, "env_steps": env_steps, "timing": timing})


def write_report(res: BenchmarkResult, d: Path) -> Path:
    """The downloadable report folder (section.md, CSVs, figures, best policy)."""
    save_benchmark(res, d, title=f"MazeBench — {res.spec.name}")
    (d / "README.txt").write_text("MazeBench run. section.md is the report; summary.csv the ranked table; "
                                  "best_policy.json / .npz the best greedy policy.\n")
    return d
