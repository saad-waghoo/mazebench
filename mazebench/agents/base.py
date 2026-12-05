"""Common agent interface.

    agent = make_agent("q_learning", alpha=0.1)
    result = agent.train(env, Budget(episodes=1000), seed=0, eval_fn=..., eval_every=10)
    result.policy          # greedy action per state (tabular) or a callable (deep)
    result.logs            # per-episode arrays
    result.evals           # periodic evaluations of the greedy policy
"""
from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import numpy as np


@dataclass
class Budget:
    episodes: Optional[int] = None
    env_steps: Optional[int] = None

    def __post_init__(self):
        if self.episodes is None and self.env_steps is None:
            raise ValueError("Budget needs episodes and/or env_steps")

    def done(self, episodes: int, steps: int) -> bool:
        return ((self.episodes is not None and episodes >= self.episodes)
                or (self.env_steps is not None and steps >= self.env_steps))


@dataclass
class TrainResult:
    algo: str
    params: dict
    seed: int
    policy: Any                      # np.ndarray (S,) for tabular; callable obs->action for deep
    Q: Optional[np.ndarray] = None   # (S, A) for tabular
    logs: dict = field(default_factory=dict)
    evals: list = field(default_factory=list)   # dicts: episode, env_steps, + eval_fn output
    wall_time: float = 0.0
    extra: dict = field(default_factory=dict)


class EpisodeLog:
    def __init__(self):
        self.reward, self.steps, self.success, self.trap, self.epsilon, self.env_steps = [], [], [], [], [], []

    def add(self, reward, steps, success, trap, eps, total_steps):
        self.reward.append(reward)
        self.steps.append(steps)
        self.success.append(int(success))
        self.trap.append(int(trap))
        self.epsilon.append(eps)
        self.env_steps.append(total_steps)

    def as_arrays(self) -> dict:
        return {k: np.asarray(v) for k, v in vars(self).items()}


def env_seed_for(seed: int) -> int:
    """Seed for the environment's slip RNG, decorrelated from the agent's RNG."""
    return int(np.random.SeedSequence([seed, 7919]).generate_state(1)[0])


class Agent(ABC):
    name = "agent"
    defaults: dict = {}

    def __init__(self, **params):
        unknown = set(params) - set(self.defaults)
        if unknown:
            raise ValueError(f"{self.name}: unknown parameter(s) {sorted(unknown)}; "
                             f"known: {sorted(self.defaults)}")
        self.params = {**self.defaults, **params}

    @abstractmethod
    def train(self, env, budget: Budget, seed: int, eval_fn: Optional[Callable] = None,
              eval_every: Optional[int] = None, progress: Optional[Callable] = None) -> TrainResult:
        ...


class Timer:
    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.elapsed = time.perf_counter() - self.t0
