"""The web app's answers inside the visitor's browser (Pyodide), for the static build (`mazebench site`).

static/local.js loads this module in web workers and calls it in place of the HTTP API in server.py:

* one "main" worker answers config / maze / generate / run planning / results / downloads, and keeps
  finished results so the downloads can be built from them;
* a few "training" workers each run whole (algorithm, seed) runs with run_one, the same function the
  CLI, the experiments and the server use. Runs travel between workers pickled.

Everything returns JSON text (or bytes for downloads); a refused request returns {"__errors__": [...]}.
"""
from __future__ import annotations

import io
import json
import pickle
import sys
import tempfile
import types
import zipfile
from pathlib import Path


def _no_processes_shim() -> None:
    """Pyodide leaves out _multiprocessing, but gymnasium imports multiprocessing (for vector envs, unused
    here). A stand-in that refuses to make locks lets the import succeed; nothing here starts processes."""
    if sys.platform != "emscripten" or "_multiprocessing" in sys.modules:
        return
    m = types.ModuleType("_multiprocessing")

    class SemLock:
        SEM_VALUE_MAX = 2 ** 31 - 1

        def __init__(self, *a, **k):
            raise OSError("no processes in the browser")
    m.SemLock, m.sem_unlink, m.flags = SemLock, (lambda name: None), {}
    sys.modules["_multiprocessing"] = m


_no_processes_shim()
from ..eval.runner import run_one  # noqa: E402

# Training workers only need run_one; the main worker's state and the rest of the app (core, which pulls in
# matplotlib for the report figures) load on first use, so training workers start faster and use less memory.
_MAIN: dict = {}
PENDING: dict[str, dict] = {}    # job id -> spec, optimal, run order and pickled tasks, while its runs train
RESULTS: dict[str, object] = {}  # job id -> BenchmarkResult (this tab only)


def _b(x) -> bytes:
    """Bytes from Python bytes or a JS Uint8Array."""
    return x.to_bytes() if hasattr(x, "to_bytes") else bytes(x)


def _main() -> dict:
    if not _MAIN:
        from ..experiments.common import load_best_params
        from .jobs import load_limits
        _MAIN.update(lim=dict(load_limits(local=False), allow_deep=False, browser=True),   # no PyTorch here
                     tuned=load_best_params(), timing={"rates": {}, "overhead": None})
    return _MAIN


def _answer(fn):
    from .core import RequestError
    try:
        return json.dumps(fn())
    except RequestError as e:
        return json.dumps({"__errors__": e.errors})


def set_workers(n: int) -> None:
    _main()["lim"]["workers_per_job"] = int(n)


def config() -> str:
    from .core import config_payload
    m = _main()
    return _answer(lambda: config_payload(m["lim"], m["tuned"], m["timing"]))


def maze(body: str) -> str:
    from .core import maze_response
    b = json.loads(body)
    return _answer(lambda: maze_response(b["text"], float(b.get("slip") or 0), b.get("filename")))


def generate(body: str) -> str:
    from .core import generate_response
    b = json.loads(body)
    return _answer(lambda: generate_response(b.get("size", 12), b.get("traps", 2), b.get("seed", 0),
                                             b.get("density", 0.35), b.get("algorithm", "backtracker")))


def plan(job_id: str, body: str) -> str:
    """Check a run request and split it into (algorithm, seed) runs: JSON with the run labels, or errors.
    The pickled runs are then fetched one at a time with task()."""
    from ..agents import Budget
    from ..eval.runner import benchmark_tasks
    from .core import prepare_run
    m, b = _main(), json.loads(body)

    def go():
        n_seeds, env_steps = int(b.get("n_seeds", 3)), int(b.get("env_steps", 30000))
        spec, params = prepare_run(b["text"], float(b.get("slip") or 0), list(b["algos"]), n_seeds, env_steps,
                                   bool(b.get("tuned", True)), b.get("name", "maze"), m["lim"], m["tuned"])
        optimal, tasks = benchmark_tasks(spec, list(b["algos"]), list(range(n_seeds)), Budget(env_steps=env_steps),
                                         params)
        keys = [(t[1], t[3]) for t in tasks]
        PENDING[job_id] = {"spec": spec, "optimal": optimal, "keys": keys, "tasks": [pickle.dumps(t) for t in tasks],
                           "env_steps": env_steps, "n_seeds": n_seeds}
        return {"runs": [f"{algo} seed {seed}" for algo, seed in keys]}
    return _answer(go)


def task(job_id: str, i: int) -> bytes:
    return PENDING[job_id]["tasks"][int(i)]


def train(task: bytes) -> bytes:
    """Training worker: one whole (algorithm, seed) run."""
    return pickle.dumps(run_one(*pickle.loads(_b(task))))


def finish(job_id: str, outs, seconds: float, parallel: int) -> str:
    """Main worker: assemble the pickled run outputs (in plan order) into the results payload."""
    from ..eval.runner import collect_benchmark
    from .core import result_payload
    job, m = PENDING.pop(job_id), _main()
    res = collect_benchmark(job["spec"], job["optimal"], {k: pickle.loads(_b(o)) for k, o in zip(job["keys"], outs)})
    RESULTS.clear()   # keep only the latest result: memory in a browser tab is precious
    RESULTS[job_id] = res
    return _answer(lambda: result_payload(res, job["env_steps"], job["n_seeds"], float(seconds), int(parallel),
                                          m["timing"]))


def drop(job_id: str) -> None:
    PENDING.pop(job_id, None)


def _report(job_id: str) -> Path:
    from .core import write_report
    d = Path(tempfile.gettempdir()) / f"run_{job_id}"
    if not (d / "best_policy.json").exists():
        write_report(RESULTS[job_id], d)
    return d


def report_zip(job_id: str) -> bytes:
    d = _report(job_id)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(d.rglob("*")):
            if p.is_file():
                z.write(p, p.relative_to(d).as_posix())
    return buf.getvalue()


def best_policy(job_id: str) -> bytes:
    return (_report(job_id) / "best_policy.json").read_bytes()


def file_name(job_id: str, kind: str) -> str:
    name = RESULTS[job_id].spec.name
    return f"mazebench_{name}_{job_id}.zip" if kind == "zip" else f"best_policy_{name}.json"
