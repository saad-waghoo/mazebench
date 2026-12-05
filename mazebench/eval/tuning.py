"""Hyper-parameter search per algorithm on a DEV set of generated mazes.

The DEV mazes come from generator seeds that no test set uses (see configs/seeds.yaml),
so test mazes are never seen during tuning.

Objective (maximised), averaged over DEV mazes x tuning seeds:
    mean over checkpoints of the greedy policy's exact success probability   (sample efficiency, 0..1)
  - final regret / (|J*| + 1)                                                 (final quality)
"""
from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from typing import Callable, Optional

import numpy as np
import optuna
import pandas as pd

from ..agents import Budget, agent_class
from ..spec import MazeSpec

optuna.logging.set_verbosity(optuna.logging.WARNING)


def search_space(algo: str, trial: optuna.Trial) -> dict:
    if algo in ("dqn", "double_dqn"):
        return {"lr": trial.suggest_float("lr", 1e-4, 3e-3, log=True),
                "target_update": trial.suggest_categorical("target_update", [250, 500, 1000, 2000]),
                "eps_frac": trial.suggest_float("eps_frac", 0.2, 0.7),
                "batch_size": trial.suggest_categorical("batch_size", [32, 64, 128])}
    p = {"alpha": trial.suggest_float("alpha", 0.02, 1.0, log=True)}
    sched = trial.suggest_categorical("eps_schedule", ["exp", "linear_steps"])
    p["eps_schedule"] = sched
    if sched == "exp":
        p["eps_decay"] = trial.suggest_float("eps_decay", 0.95, 0.999)
    else:
        p["eps_frac"] = trial.suggest_float("eps_frac", 0.1, 0.8)
    if algo in ("q_lambda", "sarsa_lambda"):
        p["lam"] = trial.suggest_float("lam", 0.3, 0.95)
    if algo == "dyna_q":
        p["planning_steps"] = trial.suggest_categorical("planning_steps", [5, 10, 20, 50])
    return p


def _score_one(spec: MazeSpec, algo: str, params: dict, seed: int, env_steps: int) -> float:
    from ..experiments.common import optimal_reference
    from .runner import run_one
    opt = optimal_reference(spec)
    opt_small = {k: opt[k] for k in ("return", "steps", "cost")}
    out = run_one(spec, algo, params, seed, Budget(env_steps=env_steps), max(100, env_steps // 40), opt_small)
    auc = float(out["curve"]["success_prob"].mean())
    return auc - out["row"]["regret"] / (abs(opt["return"]) + 1.0)


def tune(algo: str, dev_mazes: list[MazeSpec], seeds: list[int], env_steps: int, n_trials: int = 25,
         sampler_seed: int = 0, n_jobs: int = 1, progress: Optional[Callable] = None) -> tuple[dict, pd.DataFrame]:
    sampler = optuna.samplers.TPESampler(seed=sampler_seed, n_startup_trials=min(8, n_trials))
    study = optuna.create_study(direction="maximize", sampler=sampler)
    defaults = {k: v for k, v in agent_class(algo).defaults.items()}
    jobs = [(spec, seed) for spec in dev_mazes for seed in seeds]
    n_jobs = max(1, min(n_jobs, len(jobs), os.cpu_count() or 1))
    ex = ProcessPoolExecutor(max_workers=n_jobs) if n_jobs > 1 else None

    def objective(trial):
        params = search_space(algo, trial)
        if ex is None:
            scores = [_score_one(spec, algo, params, seed, env_steps) for spec, seed in jobs]
        else:
            scores = list(ex.map(_score_one, *zip(*[(spec, algo, params, seed, env_steps) for spec, seed in jobs])))
        return float(np.mean(scores))

    # always evaluate the defaults (= original lab hyper-parameters) as trial 0
    first = {"alpha": defaults.get("alpha", 0.1), "eps_schedule": "exp", "eps_decay": defaults.get("eps_decay", 0.995)}
    if algo in ("q_lambda", "sarsa_lambda"):
        first["lam"] = defaults["lam"]
    if algo == "dyna_q":
        first["planning_steps"] = defaults["planning_steps"]
    if algo in ("dqn", "double_dqn"):
        first = {"lr": defaults["lr"], "target_update": defaults["target_update"], "eps_frac": defaults["eps_frac"],
                 "batch_size": defaults["batch_size"]}
    study.enqueue_trial(first)
    try:
        def cb(study, trial):
            if progress:
                progress(f"tune {algo}: trial {trial.number + 1}/{n_trials} score {trial.value:.4f} "
                         f"(best {study.best_value:.4f})", trial.number + 1, n_trials)
        study.optimize(objective, n_trials=n_trials, callbacks=[cb])
    finally:
        if ex is not None:
            ex.shutdown()
    best = dict(study.best_trial.params)
    trials = study.trials_dataframe(attrs=("number", "value", "params"))
    trials.insert(0, "algo", algo)
    return best, trials
