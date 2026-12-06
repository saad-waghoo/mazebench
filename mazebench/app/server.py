"""MazeBench web app: a small JSON API over the benchmark code, plus one static page.

    mazebench app                      # http://127.0.0.1:7860
    MAZEBENCH_LOCAL=1 mazebench app    # lift the public-demo limits

The page (static/) draws the maze, charts and results in the browser from the JSON below.
No metric is computed here: everything comes from the parsers, the exact baselines and
run_benchmark, exactly as in the CLI and the experiments.
"""
from __future__ import annotations

import math
import shutil
import tempfile
import time
from pathlib import Path
from typing import Optional

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from ..agents import ALL_AGENTS, DEEP_AGENTS, TABULAR_AGENTS
from ..baselines import greedy_rollout
from ..envs import GridMazeEnv, MazeModel
from ..envs.generator import generate_maze
from ..eval.bench_io import save_benchmark
from ..eval.runner import curve_band
from ..experiments.common import ROOT, optimal_reference
from ..experiments.tune_dev import load_best_params
from ..parsers import MazeError, parse_maze, validate
from ..viz.plots import pretty
from .jobs import JobManager, check_request, load_limits

STATIC = Path(__file__).parent / "static"
TMP = Path(tempfile.gettempdir()) / "mazebench_app"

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


# ----------------------------------------------------------------------------- request bodies
class MazeIn(BaseModel):
    text: str
    slip: float = 0.0
    filename: Optional[str] = None


class GenerateIn(BaseModel):
    size: int = 12
    traps: int = 2
    seed: int = 0
    density: float = 0.35
    algorithm: str = "backtracker"


class RunIn(BaseModel):
    text: str
    slip: float = 0.0
    algos: list[str]
    n_seeds: int = 3
    env_steps: int = 30000
    tuned: bool = True
    name: str = "maze"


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


# ----------------------------------------------------------------------------- app
def create_app(local: Optional[bool] = None, limits: Optional[dict] = None) -> FastAPI:
    lim = limits or load_limits(local)
    TMP.mkdir(exist_ok=True)
    jobs = JobManager(lim)
    tuned_params = load_best_params()
    rates: dict[str, float] = {}       # algo -> measured wall seconds per env step, from finished jobs
    timing = {"rates": rates, "overhead": None}   # overhead: job time not spent training (workers, scoring)
    app = FastAPI(title="MazeBench", docs_url=None, redoc_url=None, openapi_url=None)

    def get_job(job_id: str):
        job = jobs.jobs.get(job_id)
        if job is None:
            raise HTTPException(404, "unknown job")
        return job

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-cache"})

    @app.get("/api/config")
    def config():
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
        })

    @app.post("/api/maze")
    def maze(body: MazeIn):
        spec, text, errors, warnings, steps = parse_request(body.text, body.slip, body.filename)
        out = {"ok": spec is not None, "errors": errors, "warnings": warnings, "text": text, "json": is_json(text),
               "preview": preview_grid(text)}
        if spec is not None:
            out["maze"] = maze_payload(spec)
            out["shortest_steps"] = steps
        return clean(out)

    @app.post("/api/generate")
    def generate(body: GenerateIn):
        try:
            spec = generate_maze(int(body.size), seed=int(body.seed), n_traps=int(body.traps),
                                 wall_density=float(body.density), algorithm=body.algorithm)
        except (ValueError, RuntimeError) as e:
            raise HTTPException(400, str(e))
        return {"text": spec.text(), "name": f"generated_{body.size}x{body.size}_s{body.seed}"}

    @app.post("/api/run")
    def run(body: RunIn):
        spec, _, errors, _, _ = parse_request(body.text, body.slip)
        if spec is None:
            raise HTTPException(400, {"errors": ["The maze isn't valid yet."] + errors})
        spec.name = (body.name or "maze").strip().replace(" ", "_")[:60] or "maze"
        errs = check_request(spec, body.algos, int(body.n_seeds), int(body.env_steps), lim)
        if errs:
            raise HTTPException(400, {"errors": errs})
        params = {a: (tuned_params.get(a, {}) if body.tuned else {}) for a in body.algos}
        try:
            job = jobs.submit(spec, list(body.algos), list(range(int(body.n_seeds))), int(body.env_steps), params)
        except RuntimeError as e:
            raise HTTPException(503, {"errors": [str(e)]})
        return {"job_id": job.id, "total": job.total_runs}

    @app.get("/api/jobs/{job_id}")
    def status(job_id: str):
        job = get_job(job_id)
        per_algo = {a: 0 for a in job.algos}
        for _, msg in job.log:
            a = msg.rsplit(" seed ", 1)[0]
            per_algo[a] = per_algo.get(a, 0) + 1
        t0 = job.started or time.time()
        return clean({"status": job.status, "done": job.done_runs, "total": job.total_runs,
                      "position": jobs.position(job) if job.status == "queued" else 0,
                      "elapsed": (job.finished or time.time()) - t0 if job.started else 0.0,
                      "per_algo": per_algo, "n_seeds": len(job.seeds), "error": job.error,
                      "log": [[round(t - t0, 1), m] for t, m in job.log]})

    @app.get("/api/jobs/{job_id}/result")
    def result(job_id: str):
        job = get_job(job_id)
        if job.status != "done":
            raise HTTPException(409, f"job is {job.status}")
        res = job.result
        spec = res.spec
        model = MazeModel(spec)
        for _, r in res.per_seed.groupby("algo"):   # remember measured speed for runtime estimates
            rates[r.algo.iloc[0]] = float(r.wall_time.mean()) / max(1, job.env_steps)
        parallel = max(1, min(int(lim["workers_per_job"]), job.total_runs))
        timing["overhead"] = max(0.0, (job.finished - job.started) - float(res.per_seed.wall_time.sum()) / parallel)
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
                      "names": {a: pretty(a) for a in res.summary.algo}, "seconds": job.finished - job.started,
                      "n_seeds": len(job.seeds), "env_steps": job.env_steps, "timing": timing})

    def report_dir(job):
        if job.status != "done":
            raise HTTPException(409, f"job is {job.status}")
        d = TMP / f"run_{job.id}"
        if not (d / "best_policy.json").exists():
            if d.exists():
                shutil.rmtree(d)
            save_benchmark(job.result, d, title=f"MazeBench — {job.spec.name}")
            (d / "README.txt").write_text("MazeBench run. section.md is the report; summary.csv the ranked table; "
                                          "best_policy.json / .npz the best greedy policy.\n")
        return d

    @app.get("/api/jobs/{job_id}/report.zip")
    def report_zip(job_id: str):
        job = get_job(job_id)
        d = report_dir(job)
        z = TMP / f"mazebench_{job.spec.name}_{job.id}.zip"
        if not z.exists():
            shutil.make_archive(str(z.with_suffix("")), "zip", d)
        return FileResponse(z, filename=z.name, media_type="application/zip")

    @app.get("/api/jobs/{job_id}/best_policy.json")
    def best_policy(job_id: str):
        job = get_job(job_id)
        return FileResponse(report_dir(job) / "best_policy.json", filename=f"best_policy_{job.spec.name}.json",
                            media_type="application/json")

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app


def launch(port: int = 7860, host: str = "127.0.0.1", local: Optional[bool] = None):
    import uvicorn
    TMP.mkdir(exist_ok=True)
    print(f"MazeBench running on http://{host}:{port}", flush=True)
    uvicorn.run(create_app(local), host=host, port=port, log_level="warning")
