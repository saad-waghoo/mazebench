"""mazebench command-line interface.

    mazebench validate my_maze.txt
    mazebench solve my_maze.json                 # exact baselines only (A*/BFS + value iteration)
    mazebench run --env my_maze.txt --algos all --seeds 10
    mazebench generate --size 15 --seed 3 [--out maze.txt]
    mazebench reproduce [e1 tuning e2 e3 e4 e5]
    mazebench report
    mazebench app
    mazebench site
"""
from __future__ import annotations

import os

# One BLAS/OpenMP thread per process: experiments parallelise over worker processes, and
# per-process thread pools can oversubscribe the CPU (DQN steps were ~5x slower with 9 workers).
for _v in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import sys
from pathlib import Path


def _budget_for(spec) -> int:
    free = sum(ch != "#" for row in spec.grid for ch in row)
    return int(min(1_000_000, max(20_000, 1_000 * free)))


def cmd_validate(a):
    from .parsers import MazeError, read_maze_file, validate
    try:
        spec = read_maze_file(a.file)
    except MazeError as e:
        print(e, file=sys.stderr)
        return 1
    rep = validate(spec)
    for w in rep.warnings:
        print(f"warning: {w}")
    if not rep.ok:
        print("INVALID:\n" + "\n".join(f"  - {e}" for e in rep.errors), file=sys.stderr)
        return 1
    print(f"OK: {spec.name} {spec.rows}x{spec.cols}, slip={spec.slip_prob}, {len(spec.goals)} goal(s), "
          f"{len(spec.traps)} trap(s), shortest safe path {rep.info['shortest_path_steps']} steps")
    return 0


def cmd_solve(a):
    from .experiments.common import optimal_reference
    from .parsers import load_maze
    spec = load_maze(a.file)
    opt = optimal_reference(spec)
    print(f"{spec.name}: {spec.rows}x{spec.cols}, slip={spec.slip_prob}")
    print(f"  shortest safe path ({opt['path_method']}): {opt['steps']} steps"
          + (f", cost {opt['cost']:g}" if not spec.has_unit_costs else ""))
    print("  route: " + " -> ".join(str(c) for c in opt["path"]))
    print(f"  value iteration: expected return {opt['return']:.4f}, success prob {opt['success_prob']:.4f}, "
          f"trap prob {opt['trap_prob']:.4f}, expected steps {opt['expected_steps']:.2f}")
    return 0


def cmd_run(a):
    from .agents import Budget, resolve_algos
    from .eval.bench_io import save_benchmark
    from .eval.runner import run_benchmark
    from .experiments.common import RESULTS
    from .experiments.tune_dev import load_best_params
    from .parsers import MazeError, load_maze
    try:
        spec = load_maze(a.env)
    except MazeError as e:
        print(e, file=sys.stderr)
        return 1
    algos = resolve_algos(a.algos)
    seeds = list(range(a.seed0, a.seed0 + a.seeds))
    steps = a.env_steps or _budget_for(spec)
    tuned = {} if a.no_tuned else load_best_params()
    params = {k: tuned.get(k, {}) for k in algos}
    out = Path(a.out) if a.out else RESULTS / "runs" / spec.name
    print(f"{spec.name}: {len(algos)} algorithms x {len(seeds)} seeds, {steps:,} env steps each "
          f"({'tuned' if tuned else 'default'} hyper-parameters)")
    res = run_benchmark(spec, algos, seeds, Budget(env_steps=steps), params=params, n_jobs=a.jobs,
                        progress=lambda msg, i, n: print(f"  [{i}/{n}] {msg}", flush=True))
    info = save_benchmark(res, out, title=f"MazeBench — {spec.name}")
    print()
    print(info["markdown"])
    print(f"\nSaved to {out}/ (summary.csv, per_seed.csv, curves.csv, best_policy.npz/json, fig_*.png, section.md)")
    return 0


def cmd_generate(a):
    from .envs.generator import generate_maze
    spec = generate_maze(a.size, a.cols, seed=a.seed, algorithm=a.algorithm, wall_density=a.wall_density,
                         n_traps=a.traps, slip_prob=a.slip, goal=a.goal)
    if a.out:
        p = Path(a.out)
        if p.suffix.lower() == ".json":
            p.write_text(json.dumps(spec.to_dict(), indent=1))
        else:
            p.write_text(f"; {spec.name}\n" + spec.text() + "\n")
        print(f"wrote {p}")
    else:
        print(spec.text())
    return 0


def cmd_reproduce(a):
    from .experiments.run_all import STEPS, run
    out = run(a.steps or list(STEPS), a.jobs, a.algos.split(",") if a.algos else None,
              progress=lambda m: print(m, flush=True))
    print(f"report: {out}")
    return 0


def cmd_report(a):
    from .eval.report import build_report
    print(build_report())
    return 0


def cmd_app(a):
    from .app.server import launch
    launch(port=a.port, host=a.host)
    return 0


def cmd_site(a):
    from .app.site import build
    build(Path(a.out))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="mazebench", description="Benchmark RL agents on mazes against exact optima.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("validate", help="check a maze file")
    p.add_argument("file")
    p.set_defaults(func=cmd_validate)

    p = sub.add_parser("solve", help="exact baselines: A*/BFS and value iteration")
    p.add_argument("file")
    p.set_defaults(func=cmd_solve)

    p = sub.add_parser("run", help="train and rank algorithms on one maze")
    p.add_argument("--env", required=True, help="maze file (.txt, .json, .csv)")
    p.add_argument("--algos", default="tabular", help="'all', 'tabular', 'deep' or a comma list (default: tabular)")
    p.add_argument("--seeds", type=int, default=10, help="number of seeds (default 10)")
    p.add_argument("--seed0", type=int, default=0, help="first seed")
    p.add_argument("--env-steps", type=int, default=None, help="training budget per run (default: 1000 x free cells)")
    p.add_argument("--jobs", type=int, default=1, help="parallel worker processes")
    p.add_argument("--no-tuned", action="store_true", help="ignore results/tuning/best_params.yaml")
    p.add_argument("--out", default=None, help="output directory (default results/runs/<maze>)")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("generate", help="generate a random solvable maze")
    p.add_argument("--size", type=int, default=10)
    p.add_argument("--cols", type=int, default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--algorithm", choices=["backtracker", "prim"], default="backtracker")
    p.add_argument("--wall-density", type=float, default=0.35)
    p.add_argument("--traps", type=int, default=1)
    p.add_argument("--slip", type=float, default=0.0)
    p.add_argument("--goal", choices=["far", "corner"], default="far")
    p.add_argument("--out", default=None, help="write to .txt or .json instead of printing")
    p.set_defaults(func=cmd_generate)

    p = sub.add_parser("reproduce", help="run experiments (default: all) and rebuild results/REPORT.md")
    p.add_argument("steps", nargs="*")
    p.add_argument("--jobs", type=int, default=None)
    p.add_argument("--algos", default=None)
    p.set_defaults(func=cmd_reproduce)

    p = sub.add_parser("report", help="rebuild results/REPORT.md from existing results")
    p.set_defaults(func=cmd_report)

    p = sub.add_parser("app", help="launch the web app")
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--host", default="127.0.0.1", help="use 0.0.0.0 to serve other machines on your network")
    p.set_defaults(func=cmd_app)

    p = sub.add_parser("site", help="build the static web app (Python runs in the browser; no server needed)")
    p.add_argument("--out", default="site", help="output folder (default: site)")
    p.set_defaults(func=cmd_site)

    a = ap.parse_args(argv)
    return a.func(a)


if __name__ == "__main__":
    sys.exit(main())
