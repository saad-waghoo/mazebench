"""Run every experiment in order and rebuild results/REPORT.md.

    python -m mazebench.experiments.run_all                # everything
    python -m mazebench.experiments.run_all e2 e3          # selected steps
    python -m mazebench.experiments.run_all tuning --algos dqn,double_dqn
"""
from __future__ import annotations

import os

# One BLAS/OpenMP thread per process: experiments parallelise over worker processes, and
# per-process thread pools can oversubscribe the CPU (DQN steps were ~5x slower with 9 workers).
for _v in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import time

from ..eval.report import build_report

STEPS = ("e1", "tuning", "e2", "e3", "e4", "e5")


def run(steps=STEPS, n_jobs=None, algos=None, progress=print):
    for step in steps:
        t0 = time.time()
        progress(f"===== {step} =====")
        if algos and step in ("e2", "e4"):
            progress(f"warning: --algos rewrites results/{step} with only {algos}; run without --algos for the full table")
        if step == "e1":
            from . import e1_reproduce
            e1_reproduce.run(progress=progress)
        elif step == "tuning":
            from . import tune_dev
            tune_dev.run(n_jobs=n_jobs, algos=algos, progress=progress)
        elif step == "e2":
            from . import e2_benchmark
            e2_benchmark.run(n_jobs=n_jobs, algos=algos, progress=progress)
        elif step == "e3":
            from . import e3_stochastic
            e3_stochastic.run(n_jobs=n_jobs, progress=progress)
        elif step == "e4":
            from . import e4_scaling
            e4_scaling.run(n_jobs=n_jobs, algos=algos, progress=progress)
        elif step == "e5":
            from . import e5_generalise
            e5_generalise.run(n_jobs=n_jobs, progress=progress)
        else:
            raise ValueError(f"unknown step {step!r}; choose from {STEPS}")
        build_report()
        progress(f"===== {step} done in {time.time() - t0:.0f}s =====")
    return build_report()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("steps", nargs="*", default=list(STEPS), help=f"subset of {STEPS}")
    ap.add_argument("--jobs", type=int, default=None, help="worker processes (default: CPUs - 1)")
    ap.add_argument("--algos", default=None, help="comma-separated algorithm subset (tuning/e2/e4)")
    a = ap.parse_args(argv)
    algos = a.algos.split(",") if a.algos else None
    out = run(a.steps, a.jobs, algos, progress=lambda m: print(m, flush=True))
    print(f"report: {out}")


if __name__ == "__main__":
    main()
