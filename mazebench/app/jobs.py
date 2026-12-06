"""Background benchmark jobs for the web app: a bounded queue, a capped budget, progress."""
from __future__ import annotations

import os
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import yaml

from ..agents import DEEP_AGENTS, Budget
from ..eval.runner import BenchmarkResult, run_benchmark
from ..experiments.common import ROOT
from ..spec import MazeSpec

LIMITS_FILE = ROOT / "configs" / "demo_limits.yaml"


def load_limits(local: Optional[bool] = None) -> dict:
    lim = yaml.safe_load(LIMITS_FILE.read_text())
    local = os.environ.get("MAZEBENCH_LOCAL") == "1" if local is None else local
    lim["local"] = local
    if local:
        lim.update(max_seeds=20, max_env_steps=2_000_000, max_total_env_steps=10 ** 9, deep_max_env_steps=1_000_000,
                   deep_max_seeds=20, workers_per_job=max(1, (os.cpu_count() or 2) - 1))
    return lim


def check_request(spec: MazeSpec, algos: list[str], n_seeds: int, env_steps: int, lim: dict) -> list[str]:
    """Return a list of reasons the job exceeds the demo caps (empty = OK)."""
    errs = []
    if spec.rows > lim["max_rows"] or spec.cols > lim["max_cols"]:
        errs.append(f"maze is {spec.rows}x{spec.cols}; the demo allows up to {lim['max_rows']}x{lim['max_cols']}")
    if not algos:
        errs.append("choose at least one algorithm")
    if n_seeds > lim["max_seeds"]:
        errs.append(f"at most {lim['max_seeds']} seeds in the demo")
    if env_steps > lim["max_env_steps"]:
        errs.append(f"at most {lim['max_env_steps']:,} env steps per run in the demo")
    deep = [a for a in algos if a in DEEP_AGENTS]
    if deep and not lim["allow_deep"]:
        errs.append("deep agents are disabled in the demo")
    if deep and env_steps > lim["deep_max_env_steps"]:
        errs.append(f"DQN runs are capped at {lim['deep_max_env_steps']:,} env steps in the demo")
    if deep and n_seeds > lim["deep_max_seeds"]:
        errs.append(f"DQN runs are capped at {lim['deep_max_seeds']} seeds in the demo")
    total = len(algos) * n_seeds * env_steps
    if total > lim["max_total_env_steps"]:
        errs.append(f"job would use {total:,} env steps; the demo cap is {lim['max_total_env_steps']:,}")
    return errs


@dataclass
class Job:
    id: str
    spec: MazeSpec
    algos: list
    seeds: list
    env_steps: int
    params: dict
    status: str = "queued"          # queued | running | done | failed
    done_runs: int = 0
    total_runs: int = 0
    message: str = ""
    started: float = 0.0
    finished: float = 0.0
    result: Optional[BenchmarkResult] = None
    out_dir: Optional[Path] = None
    error: str = ""
    log: list = field(default_factory=list)


class JobManager:
    def __init__(self, limits: dict):
        self.lim = limits
        self.pool = ThreadPoolExecutor(max_workers=int(limits["concurrency"]))
        self.jobs: dict[str, Job] = {}
        self.lock = threading.Lock()

    def pending(self) -> int:
        with self.lock:
            return sum(j.status in ("queued", "running") for j in self.jobs.values())

    def submit(self, spec, algos, seeds, env_steps, params) -> Job:
        if self.pending() >= int(self.lim["max_queue"]):
            raise RuntimeError("the demo is busy (job queue full); please try again in a minute")
        job = Job(uuid.uuid4().hex[:10], spec, algos, seeds, env_steps, params, total_runs=len(algos) * len(seeds))
        with self.lock:
            self.jobs[job.id] = job
        self.pool.submit(self._run, job)
        return job

    def position(self, job: Job) -> int:
        with self.lock:
            queued = [j for j in self.jobs.values() if j.status == "queued"]
        return [j.id for j in queued].index(job.id) + 1 if job in queued else 0

    def _run(self, job: Job):
        job.status, job.started = "running", time.time()

        def progress(msg, i, n):
            job.done_runs, job.message = i, msg
            job.log.append((time.time(), msg))   # msg is "<algo> seed <n>", one line per finished run

        try:
            job.result = run_benchmark(job.spec, job.algos, job.seeds, Budget(env_steps=job.env_steps),
                                       params=job.params, n_jobs=int(self.lim["workers_per_job"]), progress=progress)
            job.status = "done"
        except Exception as e:  # surfaced to the user
            job.status, job.error = "failed", f"{type(e).__name__}: {e}"
        finally:
            job.finished = time.time()
