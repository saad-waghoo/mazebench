"""DQN and Double DQN (PyTorch) with experience replay and a target network.

Observation: GridMazeEnv obs_mode="grid" (4 one-hot planes: wall, agent, goal, trap,
padded with walls to a fixed obs_shape) or "window" (egocentric crop). Because the
whole maze is in the observation, one network can be trained on many mazes and
applied to unseen ones (E5).

For a known maze, the greedy policy is read off the network for every state, which
gives a (S,) action table that is scored exactly, like the tabular agents.

Rewards are multiplied by `reward_scale` for training only (a positive scaling does
not change the optimal policy); reported Q values are scaled back.
"""
from __future__ import annotations

import math
from typing import Callable, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import Agent, Budget, EpisodeLog, Timer, TrainResult, env_seed_for

# arch: "mlp" (default) = 2 hidden layers on the flattened one-hot planes;
#       "cnn" = 3 conv layers + 1 hidden layer. On this CPU build of PyTorch (Apple Silicon,
#       no oneDNN) a conv-net gradient step was ~100x slower than the MLP (17 ms vs 0.15 ms
#       for batch 64 on 10x10), so the CNN is meant for GPU runs (device="cuda"/"mps", Colab).
DQN_DEFAULTS = dict(gamma=None, lr=5e-4, batch_size=64, buffer_size=50_000, learning_starts=1_000,
                    train_freq=1, target_update=1_000, eps_start=1.0, eps_min=0.05, eps_frac=0.5,
                    reward_scale=0.01, arch="mlp", hidden=256, channels=32, grad_clip=10.0, double=False,
                    device="cpu", torch_threads=1)


class QNet(nn.Module):
    def __init__(self, in_ch: int, h: int, w: int, channels: int = 32, hidden: int = 256, n_actions: int = 4,
                 arch: str = "mlp"):
        super().__init__()
        self.arch = arch
        if arch == "cnn":
            self.body = nn.Sequential(
                nn.Conv2d(in_ch, channels, 3, padding=1), nn.ReLU(),
                nn.Conv2d(channels, 2 * channels, 3, padding=1), nn.ReLU(),
                nn.Conv2d(2 * channels, 2 * channels, 3, padding=1), nn.ReLU(), nn.Flatten(),
                nn.Linear(2 * channels * h * w, hidden), nn.ReLU())
        elif arch == "mlp":
            self.body = nn.Sequential(nn.Flatten(), nn.Linear(in_ch * h * w, hidden), nn.ReLU(),
                                      nn.Linear(hidden, hidden), nn.ReLU())
        else:
            raise ValueError("arch must be 'mlp' or 'cnn'")
        self.out = nn.Linear(hidden, n_actions)

    def forward(self, x):
        return self.out(self.body(x))


class Replay:
    def __init__(self, cap: int, obs_shape, rng: np.random.Generator):
        self.cap, self.rng, self.n, self.i = cap, rng, 0, 0
        self.obs = np.zeros((cap, *obs_shape), np.uint8)
        self.nobs = np.zeros((cap, *obs_shape), np.uint8)
        self.a = np.zeros(cap, np.int64)
        self.r = np.zeros(cap, np.float32)
        self.d = np.zeros(cap, np.float32)

    def add(self, o, a, r, no, d):
        self.obs[self.i], self.a[self.i], self.r[self.i], self.nobs[self.i], self.d[self.i] = o, a, r, no, d
        self.i = (self.i + 1) % self.cap
        self.n = min(self.n + 1, self.cap)

    def sample(self, k):
        idx = self.rng.integers(0, self.n, k)
        return self.obs[idx], self.a[idx], self.r[idx], self.nobs[idx], self.d[idx]


class DQNAgent(Agent):
    name = "dqn"
    obs_mode = "grid"
    defaults = dict(DQN_DEFAULTS)

    def _setup(self, obs_shape, seed):
        p = self.params
        torch.manual_seed(seed)
        torch.set_num_threads(int(p["torch_threads"]))
        self.device = torch.device(p["device"])
        c, h, w = obs_shape
        self.net = QNet(c, h, w, int(p["channels"]), int(p["hidden"]), arch=p["arch"]).to(self.device)
        self.target = QNet(c, h, w, int(p["channels"]), int(p["hidden"]), arch=p["arch"]).to(self.device)
        self.target.load_state_dict(self.net.state_dict())
        self.opt = torch.optim.Adam(self.net.parameters(), lr=float(p["lr"]))

    @torch.no_grad()
    def q_values(self, obs_batch: np.ndarray) -> np.ndarray:
        x = torch.as_tensor(np.asarray(obs_batch, np.float32), device=self.device)
        return self.net(x).cpu().numpy() / float(self.params["reward_scale"])

    def policy_table(self, env) -> tuple[np.ndarray, np.ndarray]:
        """Greedy action and Q for every state of `env`'s maze (S,), (S, 4)."""
        obs = all_state_obs(env)
        Q = self.q_values(obs)
        Q[env.model.terminal] = 0.0
        return Q.argmax(axis=1), Q

    def act(self, obs) -> int:
        return int(self.q_values(obs[None])[0].argmax())

    def _learn(self, batch, gamma):
        o, a, r, no, d = (torch.as_tensor(x, device=self.device) for x in batch)
        o, no = o.float(), no.float()
        q = self.net(o).gather(1, a[:, None]).squeeze(1)
        with torch.no_grad():
            if self.params["double"]:
                na = self.net(no).argmax(1, keepdim=True)
                nq = self.target(no).gather(1, na).squeeze(1)
            else:
                nq = self.target(no).max(1).values
            target = r + gamma * (1.0 - d) * nq
        loss = F.smooth_l1_loss(q, target)
        self.opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.net.parameters(), float(self.params["grad_clip"]))
        self.opt.step()
        return float(loss.detach())

    def train(self, env, budget: Budget, seed: int, eval_fn: Optional[Callable] = None,
              eval_every: Optional[int] = None, progress: Optional[Callable] = None,
              eval_every_steps: Optional[int] = None) -> TrainResult:
        """`env` may be one GridMazeEnv or a list of them (multi-maze training: a random maze per episode).
        eval_fn receives the (S,) greedy table of the first env."""
        envs: Sequence = env if isinstance(env, (list, tuple)) else [env]
        if budget.env_steps is None:
            raise ValueError("DQN needs Budget(env_steps=...)")
        p = self.params
        gamma = float(envs[0].spec_maze.gamma if p["gamma"] is None else p["gamma"])
        rng = np.random.default_rng(seed)
        self._setup(envs[0].observation_space.shape, seed)
        buf = Replay(int(p["buffer_size"]), envs[0].observation_space.shape, rng)
        for i, e in enumerate(envs):
            e.reset(seed=env_seed_for(seed + 7_919 * i))
        eps_start, eps_min = float(p["eps_start"]), float(p["eps_min"])
        horizon = max(1.0, float(p["eps_frac"]) * budget.env_steps)
        scale = float(p["reward_scale"])
        log, evals, losses = EpisodeLog(), [], []
        total, episode = 0, 0
        next_eval = eval_every_steps or 0
        with Timer() as timer:
            while not budget.done(episode, total):
                e = envs[int(rng.integers(len(envs)))] if len(envs) > 1 else envs[0]
                o, _ = e.reset()
                ep_r, steps, info, done = 0.0, 0, {}, False
                eps = max(eps_min, eps_start - (eps_start - eps_min) * total / horizon)
                ep_eps = eps
                while True:
                    eps = max(eps_min, eps_start - (eps_start - eps_min) * total / horizon)
                    a = int(rng.integers(4)) if rng.random() < eps else self.act(o)
                    no, r, term, trunc, info = e.step(a)
                    buf.add(o, a, r * scale, no, float(term))
                    o = no
                    total += 1
                    steps += 1
                    ep_r += r
                    done = term
                    if total >= p["learning_starts"] and total % int(p["train_freq"]) == 0:
                        losses.append(self._learn(buf.sample(int(p["batch_size"])), gamma))
                    if total % int(p["target_update"]) == 0:
                        self.target.load_state_dict(self.net.state_dict())
                    if term or trunc or total >= budget.env_steps:
                        break
                log.add(ep_r, steps, done and info.get("goal", False), done and info.get("trap", False), ep_eps, total)
                episode += 1
                if eval_fn is not None and eval_every_steps and total >= next_eval:
                    evals.append({"episode": episode, "env_steps": total, **eval_fn(self.policy_table(envs[0])[0])})
                    while next_eval <= total:
                        next_eval += eval_every_steps
                if progress is not None:
                    progress(episode, total)
        policy, Q = self.policy_table(envs[0])
        if eval_fn is not None and (not evals or evals[-1]["env_steps"] != total):
            evals.append({"episode": episode, "env_steps": total, **eval_fn(policy)})
        params = dict(p, gamma=gamma)
        return TrainResult(self.name, params, seed, policy, Q, log.as_arrays(), evals, timer.elapsed,
                           extra={"state_dict": {k: v.cpu() for k, v in self.net.state_dict().items()},
                                  "loss_tail": float(np.mean(losses[-500:])) if losses else math.nan})


class DoubleDQNAgent(DQNAgent):
    name = "double_dqn"
    defaults = dict(DQN_DEFAULTS, double=True)

    def __init__(self, **params):
        params.setdefault("double", True)
        super().__init__(**params)


def all_state_obs(env) -> np.ndarray:
    """Observation for every state of the env's maze (agent placed in each cell)."""
    saved = env.state
    out = []
    for s in range(env.model.n_states):
        env.state = s
        out.append(env._obs())
    env.state = saved
    return np.stack(out)


def load_policy_net(state_dict: dict, obs_shape, channels=32, hidden=256, arch="mlp") -> QNet:
    c, h, w = obs_shape
    net = QNet(c, h, w, channels, hidden, arch=arch)
    net.load_state_dict(state_dict)
    net.eval()
    return net


DEEP_AGENT_CLASSES = {"dqn": DQNAgent, "double_dqn": DoubleDQNAgent}
