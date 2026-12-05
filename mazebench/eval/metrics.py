"""Metric definitions.

Two notions of "converged" are kept apart on purpose:

  convergence_episode_original  the original lab script's definition, used only in E1:
        first episode i (counting the 50-episode window) where the TRAINING success
        rate over the last 50 episodes is >= 95% and every later window stays >= 90%.
  steps_to_threshold            the MazeBench definition used everywhere else:
        first evaluation checkpoint after which the GREEDY policy's exact success
        probability is >= 95% at every later checkpoint (env steps and episodes).
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from ..baselines import evaluate_policy, greedy_rollout
from ..envs.model import MazeModel


def moving_average(values, window: int) -> np.ndarray:
    v = np.asarray(values, dtype=float)
    if len(v) < window:
        return np.array([])
    c = np.cumsum(np.insert(v, 0, 0.0))
    return (c[window:] - c[:-window]) / window


def convergence_episode_original(success_log, window: int = 50) -> Optional[int]:
    avg = moving_average(success_log, window)
    for i in range(len(avg)):
        if avg[i] >= 0.95 and np.all(avg[i:] >= 0.90):
            return i + window
    return None


def steps_to_threshold(evals: list[dict], key: str = "success_prob", threshold: float = 0.95) -> dict:
    """First checkpoint from which `key` stays >= threshold. Returns episode/env_steps or None."""
    ok = [e.get(key, 0.0) >= threshold for e in evals]
    for i in range(len(evals)):
        if all(ok[i:]):
            return {"episode": evals[i]["episode"], "env_steps": evals[i]["env_steps"]}
    return {"episode": None, "env_steps": None}


def trap_distance_grid(model: MazeModel) -> np.ndarray:
    """Manhattan distance from each state to the nearest trap (inf if there are no traps)."""
    traps = [model.cells[s] for s in np.where(model.is_trap)[0]]
    if not traps:
        return np.full(model.n_states, np.inf)
    return np.array([min(abs(r - tr) + abs(c - tc) for tr, tc in traps) for r, c in model.cells], dtype=float)


def visitation(model: MazeModel, policy: np.ndarray, horizon: Optional[int] = None) -> np.ndarray:
    """Expected number of visits to each non-terminal state per episode under `policy`."""
    H = model.spec.max_steps if horizon is None else horizon
    pi = policy.astype(int)
    d = np.zeros(model.n_states)
    d[model.start] = 1.0
    visits = np.zeros(model.n_states)
    for _ in range(H):
        if d.sum() < 1e-12:
            break
        visits += d
        nd = np.zeros(model.n_states)
        for k in range(3):
            nxt = model.next[np.arange(model.n_states), pi, k]
            fin = model.done[np.arange(model.n_states), pi, k]
            w = d * model.prob[np.arange(model.n_states), pi, k]
            np.add.at(nd, nxt[~fin], w[~fin])
        d = nd
    return visits


def policy_metrics(model: MazeModel, policy: np.ndarray, optimal: dict) -> dict:
    """Exact metrics of a deterministic tabular greedy policy against the exact optimum.

    `optimal` holds: return (J of the VI policy), steps (A*/BFS shortest path length),
    cost (A* path cost).
    """
    ev = evaluate_policy(model, policy)
    out = {"success_prob": ev.success_prob, "trap_prob": ev.trap_prob, "timeout_prob": ev.timeout_prob,
           "expected_return": ev.expected_return, "expected_steps": ev.expected_steps,
           "regret": optimal["return"] - ev.expected_return}
    path = greedy_rollout(model, policy)
    reached = bool(model.is_goal[path[-1]])
    out["greedy_reaches_goal"] = reached
    out["greedy_steps"] = len(path) - 1 if reached else None
    if reached and optimal.get("steps"):
        out["path_gap"] = (len(path) - 1) - optimal["steps"]
        out["path_ratio"] = (len(path) - 1) / optimal["steps"]
    else:
        out["path_gap"] = out["path_ratio"] = None
    visits = visitation(model, policy)
    dist = trap_distance_grid(model)
    total = visits.sum()
    if np.isfinite(dist).any() and total > 0:
        out["trap_adjacent_visits"] = float(visits[dist == 1].sum())
        out["mean_trap_distance"] = float((visits * dist).sum() / total)
    else:
        out["trap_adjacent_visits"] = out["mean_trap_distance"] = None
    return out
