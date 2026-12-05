"""Tabular TD agents: Q-learning, SARSA, Expected SARSA, Double Q-learning,
Watkins' Q(lambda), SARSA(lambda), and Dyna-Q.

All of them share one epsilon-greedy loop that follows the original lab script
step for step, including the order in which random numbers are drawn:

    a = choose(s)                                   # at episode start
    repeat until terminal or max_steps:
        s', r, done = env.step(a)
        a' = choose(s')                             # always, even if done
        update(s, a, r, s', a', done)
        s, a = s', a'
    epsilon = max(eps_min, epsilon * eps_decay)     # after each episode

choose(): with prob. epsilon a uniformly random action, otherwise a random
choice among the actions with the highest value. With the original
hyper-parameters, `QLearning` and `SARSA` therefore reproduce the original
script's Q-tables exactly (see tests/test_reproduce.py).
"""
from __future__ import annotations

from typing import Callable, Optional

import numpy as np

from .base import Agent, Budget, EpisodeLog, Timer, TrainResult, env_seed_for

# eps_schedule:
#   "exp"           original: eps <- max(eps_min, eps * eps_decay) after every episode
#   "linear_steps"  eps falls linearly from eps_start to eps_min over the first
#                   eps_frac of the env-step budget (size-independent; needs Budget.env_steps)
TABULAR_DEFAULTS = dict(alpha=0.1, gamma=None, eps_start=1.0, eps_min=0.01, eps_decay=0.995,
                        eps_schedule="exp", eps_frac=0.5, q_init=0.0)


class TabularAgent(Agent):
    defaults = dict(TABULAR_DEFAULTS)

    # -- hooks -------------------------------------------------------------
    def init_tables(self, S: int, A: int):
        self.Q = np.full((S, A), float(self.params["q_init"]))

    def behaviour_values(self, s: int) -> np.ndarray:
        return self.Q[s]

    def start_episode(self):
        pass

    def update(self, s, a, r, ns, na, done, eps):
        raise NotImplementedError

    def after_step(self, s, a, r, ns, done):
        pass

    def table(self) -> np.ndarray:
        return self.Q

    # -- shared loop -------------------------------------------------------
    def choose(self, s: int, eps: float) -> int:
        rng = self.rng
        if rng.random() < eps:
            return int(rng.integers(4))
        q = self.behaviour_values(s)
        best = q.max()
        best_actions = [a for a in range(4) if q[a] == best]
        return int(rng.choice(best_actions))

    def greedy_policy(self) -> np.ndarray:
        return self.table().argmax(axis=1)

    def train(self, env, budget: Budget, seed: int, eval_fn: Optional[Callable] = None,
              eval_every: Optional[int] = None, progress: Optional[Callable] = None,
              eval_every_steps: Optional[int] = None) -> TrainResult:
        """eval_every: evaluate the greedy policy every N episodes; eval_every_steps: at the end of
        the first episode after each multiple of N env steps (plus once at the end)."""
        p = self.params
        self.gamma = float(env.spec_maze.gamma if p["gamma"] is None else p["gamma"])
        self.alpha = float(p["alpha"])
        self.rng = np.random.default_rng(seed)
        S, A = env.observation_space.n, env.action_space.n
        self.init_tables(S, A)
        eps_start, eps_min = float(p["eps_start"]), float(p["eps_min"])
        linear = p["eps_schedule"] == "linear_steps"
        if p["eps_schedule"] not in ("exp", "linear_steps"):
            raise ValueError("eps_schedule must be 'exp' or 'linear_steps'")
        if linear and budget.env_steps is None:
            raise ValueError("eps_schedule='linear_steps' needs Budget(env_steps=...)")
        horizon = float(p["eps_frac"]) * budget.env_steps if linear else 1.0
        eps = eps_start
        log = EpisodeLog()
        evals = []
        total = 0
        episode = 0
        next_eval = eval_every_steps or 0
        env.reset(seed=env_seed_for(seed))
        with Timer() as timer:
            while not budget.done(episode, total):
                s, _ = env.reset()
                self.start_episode()
                ep_eps = eps
                a = self.choose(s, eps)
                ep_reward, steps, done, info = 0.0, 0, False, {}
                while True:
                    ns, r, term, trunc, info = env.step(a)
                    steps += 1
                    total += 1
                    ep_reward += r
                    done = term
                    if linear:
                        eps = max(eps_min, eps_start - (eps_start - eps_min) * total / horizon)
                    na = self.choose(ns, eps)
                    self.update(s, a, r, ns, na, done, eps)
                    self.after_step(s, a, r, ns, done)
                    s, a = ns, na
                    if term or trunc or (budget.env_steps is not None and total >= budget.env_steps):
                        break
                log.add(ep_reward, steps, done and info.get("goal", False), done and info.get("trap", False),
                        ep_eps, total)
                episode += 1
                if not linear:
                    eps = max(eps_min, eps * float(p["eps_decay"]))
                if eval_fn is not None and ((eval_every and episode % eval_every == 0)
                                            or (eval_every_steps and total >= next_eval)):
                    evals.append({"episode": episode, "env_steps": total, **eval_fn(self.greedy_policy())})
                    if eval_every_steps:
                        while next_eval <= total:
                            next_eval += eval_every_steps
                if progress is not None:
                    progress(episode, total)
        if eval_fn is not None and (not evals or evals[-1]["episode"] != episode):
            evals.append({"episode": episode, "env_steps": total, **eval_fn(self.greedy_policy())})
        return TrainResult(self.name, dict(p, gamma=self.gamma), seed, self.greedy_policy(), self.table().copy(),
                           log.as_arrays(), evals, timer.elapsed)


class QLearning(TabularAgent):
    name = "q_learning"

    def update(self, s, a, r, ns, na, done, eps):
        target = r if done else r + self.gamma * self.Q[ns].max()
        self.Q[s, a] += self.alpha * (target - self.Q[s, a])


class SARSA(TabularAgent):
    name = "sarsa"

    def update(self, s, a, r, ns, na, done, eps):
        target = r if done else r + self.gamma * self.Q[ns, na]
        self.Q[s, a] += self.alpha * (target - self.Q[s, a])


class ExpectedSARSA(TabularAgent):
    name = "expected_sarsa"

    def update(self, s, a, r, ns, na, done, eps):
        if done:
            target = r
        else:
            q = self.Q[ns]
            # epsilon-greedy expectation; ties share the greedy mass but all equal max(q)
            target = r + self.gamma * (eps * q.mean() + (1.0 - eps) * q.max())
        self.Q[s, a] += self.alpha * (target - self.Q[s, a])


class DoubleQLearning(TabularAgent):
    name = "double_q"

    def init_tables(self, S, A):
        q0 = float(self.params["q_init"])
        self.QA = np.full((S, A), q0)
        self.QB = np.full((S, A), q0)

    def behaviour_values(self, s):
        return self.QA[s] + self.QB[s]

    def table(self):
        return (self.QA + self.QB) / 2.0

    def update(self, s, a, r, ns, na, done, eps):
        if self.rng.random() < 0.5:
            X, Y = self.QA, self.QB
        else:
            X, Y = self.QB, self.QA
        target = r if done else r + self.gamma * Y[ns, int(X[ns].argmax())]
        X[s, a] += self.alpha * (target - X[s, a])


class _TraceAgent(TabularAgent):
    defaults = dict(TABULAR_DEFAULTS, lam=0.8)

    def init_tables(self, S, A):
        super().init_tables(S, A)
        self.E = np.zeros((S, A))
        self.lam = float(self.params["lam"])

    def start_episode(self):
        self.E[:] = 0.0


class WatkinsQLambda(_TraceAgent):
    """Watkins' Q(lambda), replacing traces, cut after exploratory actions."""
    name = "q_lambda"

    def update(self, s, a, r, ns, na, done, eps):
        target = r if done else r + self.gamma * self.Q[ns].max()
        delta = target - self.Q[s, a]
        self.E[s, a] = 1.0
        self.Q += self.alpha * delta * self.E
        if done:
            return
        if self.Q[ns, na] == self.Q[ns].max():
            self.E *= self.gamma * self.lam
        else:
            self.E[:] = 0.0


class SARSALambda(_TraceAgent):
    """SARSA(lambda) with replacing traces."""
    name = "sarsa_lambda"

    def update(self, s, a, r, ns, na, done, eps):
        target = r if done else r + self.gamma * self.Q[ns, na]
        delta = target - self.Q[s, a]
        self.E[s, a] = 1.0
        self.Q += self.alpha * delta * self.E
        self.E *= self.gamma * self.lam


class DynaQ(TabularAgent):
    """Dyna-Q: Q-learning plus `planning_steps` simulated updates per real step from a
    learned model. The model keeps up to `model_cap` observed outcomes per (s, a) and
    samples among them, so it also approximates slip probabilities."""
    name = "dyna_q"
    defaults = dict(TABULAR_DEFAULTS, planning_steps=10, model_cap=32)

    def init_tables(self, S, A):
        super().init_tables(S, A)
        self.model: dict[tuple[int, int], list] = {}
        self.seen: list[tuple[int, int]] = []
        self.n_plan = int(self.params["planning_steps"])
        self.cap = int(self.params["model_cap"])

    def _q_update(self, s, a, r, ns, done):
        target = r if done else r + self.gamma * self.Q[ns].max()
        self.Q[s, a] += self.alpha * (target - self.Q[s, a])

    def update(self, s, a, r, ns, na, done, eps):
        self._q_update(s, a, r, ns, done)

    def after_step(self, s, a, r, ns, done):
        key = (s, a)
        outs = self.model.get(key)
        if outs is None:
            outs = self.model[key] = []
            self.seen.append(key)
        if len(outs) < self.cap:
            outs.append((r, ns, done))
        else:
            outs[int(self.rng.integers(self.cap))] = (r, ns, done)
        rng = self.rng
        for _ in range(self.n_plan):
            ps, pa = self.seen[int(rng.integers(len(self.seen)))]
            o = self.model[(ps, pa)]
            pr, pns, pdone = o[int(rng.integers(len(o)))] if len(o) > 1 else o[0]
            self._q_update(ps, pa, pr, pns, pdone)


TABULAR_AGENTS = {cls.name: cls for cls in
                  (QLearning, SARSA, ExpectedSARSA, DoubleQLearning, WatkinsQLambda, SARSALambda, DynaQ)}
