"""Exact tabular model of a maze MDP, built once from a MazeSpec.

States are the non-wall cells, numbered in row-major order. Every (state, action)
has up to three outcomes k = 0, 1, 2:

    k = 0  the intended action            probability 1 - slip_prob
    k = 1  first perpendicular action     probability slip_prob / 2
    k = 2  second perpendicular action    probability slip_prob / 2

Each outcome stores the next state, the reward and whether the episode ends.
Moving into a wall or off the grid leaves the agent in place with `rewards.wall`
(as in the original lab script). Goal and trap cells are terminal.

The same arrays drive the Gymnasium environment (sampling) and the exact
dynamic-programming baselines (expectations), so the two cannot disagree.
"""
from __future__ import annotations

import numpy as np

from ..spec import GOAL, PERPENDICULAR, TRAP, WALL, MazeSpec


class MazeModel:
    def __init__(self, spec: MazeSpec):
        self.spec = spec
        R, C = spec.shape
        self.index = -np.ones((R, C), dtype=np.int64)
        cells = [(r, c) for r in range(R) for c in range(C) if spec.grid[r][c] != WALL]
        for i, cell in enumerate(cells):
            self.index[cell] = i
        self.cells = cells
        self.n_states = len(cells)
        self.n_actions = 4
        self.start = int(self.index[spec.start])
        sym = np.array([spec.grid[r][c] for r, c in cells])
        self.is_goal = sym == GOAL
        self.is_trap = sym == TRAP
        self.terminal = self.is_goal | self.is_trap

        S, A, K = self.n_states, 4, 3
        self.next = np.zeros((S, A, K), dtype=np.int64)
        self.reward = np.zeros((S, A, K))
        self.done = np.zeros((S, A, K), dtype=bool)
        self.bump = np.zeros((S, A, K), dtype=bool)
        p = float(spec.slip_prob)
        self.prob = np.zeros((S, A, K))
        self.prob[:, :, 0] = 1.0 - p
        self.prob[:, :, 1:] = p / 2.0

        # Deterministic effect of each executed action, then compose with slip.
        det_next = np.zeros((S, A), dtype=np.int64)
        det_rew = np.zeros((S, A))
        det_done = np.zeros((S, A), dtype=bool)
        det_bump = np.zeros((S, A), dtype=bool)
        for s, cell in enumerate(cells):
            for b in range(A):
                if self.terminal[s]:
                    det_next[s, b], det_rew[s, b], det_done[s, b] = s, 0.0, True
                    continue
                nxt = spec.move(cell, b)
                ns = int(self.index[nxt])
                det_next[s, b] = ns
                if nxt == cell:
                    det_rew[s, b], det_bump[s, b] = spec.rewards.wall, True
                elif self.is_goal[ns]:
                    det_rew[s, b], det_done[s, b] = spec.goal_reward(nxt), True
                elif self.is_trap[ns]:
                    det_rew[s, b], det_done[s, b] = spec.trap_reward(nxt), True
                else:
                    det_rew[s, b] = spec.step_reward(nxt)
        self.det_next, self.det_reward, self.det_done, self.det_bump = det_next, det_rew, det_done, det_bump
        executed = np.zeros((A, K), dtype=np.int64)
        for a in range(A):
            executed[a] = (a, *PERPENDICULAR[a])
        self.executed = executed
        for a in range(A):
            for k in range(K):
                b = executed[a, k]
                self.next[:, a, k] = det_next[:, b]
                self.reward[:, a, k] = det_rew[:, b]
                self.done[:, a, k] = det_done[:, b]
                self.bump[:, a, k] = det_bump[:, b]

    @property
    def deterministic(self) -> bool:
        return self.spec.slip_prob == 0.0

    def cell(self, s: int) -> tuple[int, int]:
        return self.cells[s]

    def expected_reward(self) -> np.ndarray:
        """r(s, a) = sum_k p_k * reward_k, shape (S, A)."""
        return (self.prob * self.reward).sum(axis=2)

    def dense_P(self) -> np.ndarray:
        """Dense transition tensor P[s, a, s'] (only for small mazes / tests)."""
        P = np.zeros((self.n_states, 4, self.n_states))
        for k in range(3):
            np.add.at(P, (np.arange(self.n_states)[:, None], np.arange(4)[None, :], self.next[:, :, k]),
                      self.prob[:, :, k])
        return P

    def to_grid(self, values: np.ndarray, fill=np.nan) -> np.ndarray:
        """Scatter a per-state array back onto the (rows, cols) grid."""
        out = np.full(self.spec.shape + values.shape[1:], fill, dtype=float)
        for s, cell in enumerate(self.cells):
            out[cell] = values[s]
        return out
