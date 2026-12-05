"""Exact dynamic programming on the maze MDP (works with slip).

    value_iteration     V*, Q*, an optimal greedy policy
    policy_iteration    same optimum via exact policy evaluation (linear solve)
    evaluate_policy     exact expected discounted return, success / trap / timeout
                        probabilities and expected episode length of ANY policy
                        under the episode time limit, by propagating the state
                        distribution forward for max_steps steps (no sampling).

Note on the time limit: value iteration solves the infinite-horizon discounted MDP.
Its policy is then evaluated under the same max_steps truncation as learned
policies, so regret = J(pi*) - J(pi) compares like with like. With gamma=0.95 and
max_steps=200, gamma**200 ~ 3.5e-5, so truncation barely matters for the optimum.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from ..envs.model import MazeModel


@dataclass
class DPResult:
    V: np.ndarray
    Q: np.ndarray
    policy: np.ndarray       # (S,) greedy action, ties -> lowest index
    iterations: int
    method: str


def q_from_v(model: MazeModel, V: np.ndarray, gamma: float) -> np.ndarray:
    cont = (~model.done) * V[model.next]                  # (S, A, K)
    Q = (model.prob * (model.reward + gamma * cont)).sum(axis=2)
    Q[model.terminal] = 0.0
    return Q


def value_iteration(model: MazeModel, gamma: Optional[float] = None, tol: float = 1e-10,
                    max_iter: int = 100_000) -> DPResult:
    gamma = model.spec.gamma if gamma is None else gamma
    V = np.zeros(model.n_states)
    for it in range(1, max_iter + 1):
        Q = q_from_v(model, V, gamma)
        V_new = Q.max(axis=1)
        V_new[model.terminal] = 0.0
        delta = np.max(np.abs(V_new - V))
        V = V_new
        if delta < tol:
            break
    Q = q_from_v(model, V, gamma)
    return DPResult(V, Q, Q.argmax(axis=1), it, "value_iteration")


def _policy_matrix(model: MazeModel, policy: np.ndarray) -> np.ndarray:
    """(S, A) action probabilities from a deterministic (S,) or stochastic (S, A) policy."""
    if policy.ndim == 1:
        pi = np.zeros((model.n_states, 4))
        pi[np.arange(model.n_states), policy.astype(int)] = 1.0
        return pi
    return policy


def evaluate_policy_infinite(model: MazeModel, policy: np.ndarray, gamma: float) -> np.ndarray:
    """V^pi of the infinite-horizon discounted MDP, by a linear solve."""
    pi = _policy_matrix(model, policy)
    S = model.n_states
    P = np.zeros((S, S))
    r = np.zeros(S)
    for a in range(4):
        for k in range(3):
            w = pi[:, a] * model.prob[:, a, k]
            r += w * model.reward[:, a, k]
            np.add.at(P, (np.arange(S), model.next[:, a, k]), w * (~model.done[:, a, k]))
    nt = ~model.terminal
    V = np.zeros(S)
    A = np.eye(nt.sum()) - gamma * P[np.ix_(nt, nt)]
    V[nt] = np.linalg.solve(A, r[nt])
    return V


def policy_iteration(model: MazeModel, gamma: Optional[float] = None, max_iter: int = 1000) -> DPResult:
    gamma = model.spec.gamma if gamma is None else gamma
    policy = np.zeros(model.n_states, dtype=int)
    for it in range(1, max_iter + 1):
        V = evaluate_policy_infinite(model, policy, gamma)
        Q = q_from_v(model, V, gamma)
        # keep the current action unless another is strictly better (avoids tie cycling)
        best = Q.max(axis=1)
        current = Q[np.arange(model.n_states), policy]
        new = np.where(current >= best - 1e-9, policy, Q.argmax(axis=1))
        if np.array_equal(new, policy):
            break
        policy = new
    return DPResult(V, Q, policy, it, "policy_iteration")


@dataclass
class PolicyEval:
    expected_return: float     # discounted, truncated at max_steps, from the start state
    success_prob: float        # reach a goal within max_steps
    trap_prob: float           # hit a trap within max_steps
    timeout_prob: float
    expected_steps: float      # expected episode length (capped at max_steps)

    def as_dict(self) -> dict:
        return dict(vars(self))


def evaluate_policy(model: MazeModel, policy: np.ndarray, gamma: Optional[float] = None,
                    horizon: Optional[int] = None, start: Optional[int] = None) -> PolicyEval:
    gamma = model.spec.gamma if gamma is None else gamma
    H = model.spec.max_steps if horizon is None else horizon
    pi = _policy_matrix(model, policy)
    S = model.n_states
    d = np.zeros(S)
    d[model.start if start is None else start] = 1.0
    ret = success = trap = steps = 0.0
    disc = 1.0
    for _ in range(H):
        alive = d.sum()
        if alive < 1e-15:
            break
        steps += alive
        nd = np.zeros(S)
        for a in range(4):
            wa = d * pi[:, a]
            if not wa.any():
                continue
            for k in range(3):
                w = wa * model.prob[:, a, k]
                ret += disc * float(w @ model.reward[:, a, k])
                nxt = model.next[:, a, k]
                fin = model.done[:, a, k]
                success += float(w[fin & model.is_goal[nxt]].sum())
                trap += float(w[fin & model.is_trap[nxt]].sum())
                np.add.at(nd, nxt[~fin], w[~fin])
        d = nd
        disc *= gamma
    timeout = float(d.sum())
    return PolicyEval(ret, success, trap, timeout, steps)


def greedy_rollout(model: MazeModel, policy: np.ndarray, max_steps: Optional[int] = None) -> list[int]:
    """Deterministic greedy path (intended moves only) as state indices, start first.
    Stops at a terminal state, after max_steps, or when the policy bumps a wall."""
    H = model.spec.max_steps if max_steps is None else max_steps
    s = model.start
    path = [s]
    for _ in range(H):
        a = int(policy[s])
        ns = int(model.det_next[s, a])
        if model.det_bump[s, a]:
            break
        path.append(ns)
        s = ns
        if model.terminal[s]:
            break
    return path


def solve(spec_or_model, gamma: Optional[float] = None) -> tuple[DPResult, PolicyEval]:
    model = spec_or_model if isinstance(spec_or_model, MazeModel) else MazeModel(spec_or_model)
    vi = value_iteration(model, gamma)
    return vi, evaluate_policy(model, vi.policy, gamma)
