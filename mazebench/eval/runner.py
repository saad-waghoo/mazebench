"""Benchmark harness: train algorithms x seeds on one maze, score every greedy policy
exactly against the ground truth, and rank the algorithms.

Scoring (all exact, from the known model, never sampled):
    success_prob    P(reach a goal within max_steps) under the greedy policy
    trap_prob       P(hit a trap within max_steps)
    regret          J(value-iteration policy) - J(greedy policy), discounted, same time limit
    path_gap        greedy path length - A*/BFS shortest path (intended moves; deterministic mazes)
    steps_to_95     env steps until the greedy success_prob is >= 0.95 at every later checkpoint
"""
from __future__ import annotations

import os
import warnings
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np
import pandas as pd

from ..agents import Budget, agent_class
from ..baselines import evaluate_policy
from ..envs import GridMazeEnv, MazeModel
from ..spec import MazeSpec
from .metrics import policy_metrics, steps_to_threshold
from .stats import summarize

RANK_METRICS = ("success_prob", "regret", "steps_to_95")


def make_env(spec: MazeSpec, algo: str, obs_shape=None) -> GridMazeEnv:
    mode = getattr(agent_class(algo), "obs_mode", "index")
    return GridMazeEnv(spec, obs_mode=mode, obs_shape=obs_shape)


def checkpoint_eval(model: MazeModel, opt_return: float) -> Callable:
    def f(policy):
        ev = evaluate_policy(model, policy)
        return {"success_prob": ev.success_prob, "trap_prob": ev.trap_prob,
                "expected_return": ev.expected_return, "regret": opt_return - ev.expected_return}
    return f


def run_one(spec: MazeSpec, algo: str, params: dict, seed: int, budget: Budget, eval_every_steps: int,
            optimal: dict) -> dict:
    """Train one (algorithm, seed) and score it. Top-level so it can run in a worker process."""
    env = make_env(spec, algo)
    model = env.model
    agent = agent_class(algo)(**params)
    res = agent.train(env, budget, seed, eval_fn=checkpoint_eval(model, optimal["return"]),
                      eval_every_steps=eval_every_steps)
    final = policy_metrics(model, np.asarray(res.policy), optimal)
    reach = steps_to_threshold(res.evals)
    lg = res.logs
    row = {"algo": algo, "seed": seed, **final,
           "steps_to_95": reach["env_steps"], "episodes_to_95": reach["episode"],
           "train_episodes": len(lg["reward"]), "train_env_steps": int(lg["env_steps"][-1]),
           "train_success_rate": float(lg["success"].mean()), "train_trap_rate": float(lg["trap"].mean()),
           "wall_time": res.wall_time}
    curve = pd.DataFrame(res.evals)
    curve.insert(0, "seed", seed)
    curve.insert(0, "algo", algo)
    return {"row": row, "curve": curve, "policy": np.asarray(res.policy), "Q": res.Q,
            "params": res.params, "train_curve": {k: lg[k] for k in ("reward", "steps", "success", "env_steps")}}


@dataclass
class BenchmarkResult:
    spec: MazeSpec
    optimal: dict
    per_seed: pd.DataFrame
    curves: pd.DataFrame
    summary: pd.DataFrame          # one row per algorithm, ranked
    runs: dict = field(default_factory=dict)   # (algo, seed) -> run_one output

    def best(self) -> tuple[str, int]:
        """Top-ranked algorithm and its seed with the lowest regret (ties: lowest seed)."""
        algo = self.summary.iloc[0]["algo"]
        sub = self.per_seed[self.per_seed.algo == algo].sort_values(["regret", "seed"])
        return algo, int(sub.iloc[0]["seed"])


def summarize_runs(per_seed: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for algo, g in per_seed.groupby("algo", sort=False):
        row = {"algo": algo, "n_seeds": len(g)}
        for m in ("success_prob", "regret", "path_gap", "trap_prob", "steps_to_95", "episodes_to_95",
                  "wall_time", "train_trap_rate", "mean_trap_distance", "trap_adjacent_visits"):
            vals = [None if (v is None or (isinstance(v, float) and np.isnan(v))) else float(v) for v in g[m]]
            s = summarize(vals)
            for k in ("mean", "std", "ci_low", "ci_high"):
                row[f"{m}_{k}"] = s[k]
            row[f"{m}_n"] = s["n"]
        row["seeds_reaching_goal"] = int(g.greedy_reaches_goal.sum())
        row["seeds_optimal_path"] = int((g.path_gap == 0).sum())
        row["seeds_reaching_95"] = int(g.steps_to_95.notna().sum())
        rows.append(row)
    df = pd.DataFrame(rows)
    key_steps = df["steps_to_95_mean"].fillna(np.inf)
    df = df.assign(_k1=-df["success_prob_mean"].round(6), _k2=df["regret_mean"].round(6), _k3=key_steps,
                   _k4=-df["seeds_reaching_95"])
    df = df.sort_values(["_k1", "_k2", "_k4", "_k3"]).drop(columns=["_k1", "_k2", "_k3", "_k4"])
    df.insert(0, "rank", range(1, len(df) + 1))
    return df.reset_index(drop=True)


def benchmark_tasks(spec: MazeSpec, algos: list[str], seeds: list[int], budget: Budget,
                    params: Optional[dict] = None, eval_every_steps: Optional[int] = None,
                    optimal: Optional[dict] = None) -> tuple[dict, list[tuple]]:
    """The exact optimum and one run_one argument tuple per (algorithm, seed), in benchmark order.
    run_benchmark runs these here or in worker processes; the browser build runs them in web workers."""
    from ..experiments.common import optimal_reference
    params = params or {}
    optimal = optimal or optimal_reference(spec)
    opt_small = {k: optimal[k] for k in ("return", "steps", "cost")}
    if eval_every_steps is None:
        total = budget.env_steps or budget.episodes * spec.max_steps // 4
        eval_every_steps = max(100, total // 50)
    return optimal, [(spec, algo, params.get(algo, {}), seed, budget, eval_every_steps, opt_small)
                     for algo in algos for seed in seeds]


def collect_benchmark(spec: MazeSpec, optimal: dict, outs: dict) -> BenchmarkResult:
    """Assemble run_one outputs, keyed (algo, seed) in benchmark order, into a ranked BenchmarkResult."""
    ordered = list(outs.values())
    per_seed = pd.DataFrame([o["row"] for o in ordered])
    curves = pd.concat([o["curve"] for o in ordered], ignore_index=True)
    return BenchmarkResult(spec, optimal, per_seed, curves, summarize_runs(per_seed), outs)


def run_benchmark(spec: MazeSpec, algos: list[str], seeds: list[int], budget: Budget,
                  params: Optional[dict] = None, eval_every_steps: Optional[int] = None,
                  n_jobs: int = 1, optimal: Optional[dict] = None,
                  progress: Optional[Callable[[str, int, int], None]] = None) -> BenchmarkResult:
    optimal, tasks = benchmark_tasks(spec, algos, seeds, budget, params, eval_every_steps, optimal)
    jobs = [(t[1], t[3]) for t in tasks]
    outs = {}
    n_jobs = max(1, min(n_jobs, len(jobs), os.cpu_count() or 1))
    if n_jobs == 1:
        for i, task in enumerate(tasks):
            outs[jobs[i]] = run_one(*task)
            if progress:
                progress(f"{task[1]} seed {task[3]}", i + 1, len(jobs))
    else:
        from concurrent.futures import ProcessPoolExecutor, as_completed   # not at import: no processes in Pyodide
        with ProcessPoolExecutor(max_workers=n_jobs) as ex:
            futs = {ex.submit(run_one, *task): (task[1], task[3]) for task in tasks}
            for i, fut in enumerate(as_completed(futs)):
                outs[futs[fut]] = fut.result()
                if progress:
                    progress(f"{futs[fut][0]} seed {futs[fut][1]}", i + 1, len(jobs))
    return collect_benchmark(spec, optimal, {j: outs[j] for j in jobs})


def curve_band(curves: pd.DataFrame, algo: str, metric: str = "success_prob", grid: Optional[np.ndarray] = None,
               n_boot: int = 2000) -> pd.DataFrame:
    """Mean and 95% bootstrap band of a checkpoint metric across seeds on a common env-step grid.
    Each seed's curve is a step function (value of the most recent checkpoint)."""
    sub = curves[curves.algo == algo]
    if grid is None:
        grid = np.unique(sub.env_steps.values)
    mat = []
    for _, g in sub.groupby("seed"):
        g = g.sort_values("env_steps")
        idx = np.searchsorted(g.env_steps.values, grid, side="right") - 1
        vals = np.where(idx >= 0, g[metric].values[np.clip(idx, 0, None)], np.nan)
        mat.append(vals)
    mat = np.array(mat)
    rng = np.random.default_rng(0)
    with warnings.catch_warnings():   # grid points before a seed's first checkpoint are NaN
        warnings.simplefilter("ignore", RuntimeWarning)
        boots = np.nanmean(mat[rng.integers(0, len(mat), size=(n_boot, len(mat)))], axis=1)
        return pd.DataFrame({"env_steps": grid, "mean": np.nanmean(mat, axis=0),
                             "lo": np.nanquantile(boots, 0.025, axis=0), "hi": np.nanquantile(boots, 0.975, axis=0)})
