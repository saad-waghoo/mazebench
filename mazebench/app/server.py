"""MazeBench web app: a small JSON API over the benchmark code, plus one static page.

    mazebench app                      # http://127.0.0.1:7860
    MAZEBENCH_LOCAL=1 mazebench app    # lift the public-demo limits

The page (static/) draws the maze, charts and results in the browser from the JSON below. The answers
themselves come from core.py, which the static build (browser.py) also runs, in the visitor's browser.
"""
from __future__ import annotations

import shutil
import tempfile
import time
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from ..experiments.common import load_best_params
from .core import (RequestError, clean, config_payload, episode, generate_response, maze_response,  # noqa: F401
                   prepare_run, preview_grid, result_payload, write_report)
from .jobs import JobManager, load_limits

STATIC = Path(__file__).parent / "static"
TMP = Path(tempfile.gettempdir()) / "mazebench_app"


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


def create_app(local: Optional[bool] = None, limits: Optional[dict] = None) -> FastAPI:
    lim = limits or load_limits(local)
    TMP.mkdir(exist_ok=True)
    jobs = JobManager(lim)
    tuned_params = load_best_params()
    # algo -> measured wall seconds per env step, from finished jobs; overhead: job time not spent training
    timing = {"rates": {}, "overhead": None}
    app = FastAPI(title="MazeBench", docs_url=None, redoc_url=None, openapi_url=None)

    def get_job(job_id: str):
        job = jobs.jobs.get(job_id)
        if job is None:
            raise HTTPException(404, "unknown job")
        return job

    def done_job(job_id: str):
        job = get_job(job_id)
        if job.status != "done":
            raise HTTPException(409, f"job is {job.status}")
        return job

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-cache"})   # the landing page

    @app.get("/app")
    def app_page():
        return FileResponse(STATIC / "app.html", headers={"Cache-Control": "no-cache"})

    @app.get("/api/config")
    def config():
        return config_payload(lim, tuned_params, timing)

    @app.post("/api/maze")
    def maze(body: MazeIn):
        return maze_response(body.text, body.slip, body.filename)

    @app.post("/api/generate")
    def generate(body: GenerateIn):
        try:
            return generate_response(body.size, body.traps, body.seed, body.density, body.algorithm)
        except RequestError as e:
            raise HTTPException(e.status, e.errors[0])

    @app.post("/api/run")
    def run(body: RunIn):
        try:
            spec, params = prepare_run(body.text, body.slip, list(body.algos), body.n_seeds, body.env_steps,
                                       body.tuned, body.name, lim, tuned_params)
            job = jobs.submit(spec, list(body.algos), list(range(int(body.n_seeds))), int(body.env_steps), params)
        except RequestError as e:
            raise HTTPException(e.status, {"errors": e.errors})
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
        job = done_job(job_id)
        parallel = max(1, min(int(lim["workers_per_job"]), job.total_runs))
        return result_payload(job.result, job.env_steps, len(job.seeds), job.finished - job.started, parallel, timing)

    def report_dir(job):
        d = TMP / f"run_{job.id}"
        if not (d / "best_policy.json").exists():
            if d.exists():
                shutil.rmtree(d)
            write_report(job.result, d)
        return d

    @app.get("/api/jobs/{job_id}/report.zip")
    def report_zip(job_id: str):
        job = done_job(job_id)
        d = report_dir(job)
        z = TMP / f"mazebench_{job.spec.name}_{job.id}.zip"
        if not z.exists():
            shutil.make_archive(str(z.with_suffix("")), "zip", d)
        return FileResponse(z, filename=z.name, media_type="application/zip")

    @app.get("/api/jobs/{job_id}/best_policy.json")
    def best_policy(job_id: str):
        job = done_job(job_id)
        return FileResponse(report_dir(job) / "best_policy.json", filename=f"best_policy_{job.spec.name}.json",
                            media_type="application/json")

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app


def launch(port: int = 7860, host: str = "127.0.0.1", local: Optional[bool] = None):
    import uvicorn
    TMP.mkdir(exist_ok=True)
    print(f"MazeBench running on http://{host}:{port}", flush=True)
    uvicorn.run(create_app(local), host=host, port=port, log_level="warning")
