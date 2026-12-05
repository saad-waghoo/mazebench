"""Gymnasium environment for MazeBench mazes."""
from __future__ import annotations

from typing import Optional

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from ..spec import MazeSpec
from .model import MazeModel

OBS_MODES = ("index", "grid", "window")
N_CHANNELS = 4  # wall, agent, goal, trap

PALETTE = {
    "wall": (43, 43, 43), "free": (255, 255, 255), "start": (158, 202, 225),
    "goal": (161, 217, 155), "trap": (252, 146, 114), "agent": (230, 85, 13),
}


class GridMazeEnv(gym.Env):
    """Grid maze with optional slip.

    Observation modes
        index   Discrete(n_states): the agent's state index (tabular agents)
        grid    Box(4, H, W) one-hot planes [wall, agent, goal, trap]; the maze is
                placed top-left in an H x W canvas padded with walls, so one network
                can be used on mazes of different sizes (obs_shape=(H, W))
        window  Box(4, k, k) egocentric k x k crop of the same planes
    Actions: Discrete(4) 0=Up 1=Down 2=Left 3=Right.
    `terminated` is True on reaching a goal or trap; `truncated` after max_steps.
    """

    metadata = {"render_modes": ["ansi", "rgb_array"], "render_fps": 8}

    def __init__(self, spec: MazeSpec, obs_mode: str = "index", obs_shape: Optional[tuple[int, int]] = None,
                 window: int = 5, render_mode: Optional[str] = None):
        if obs_mode not in OBS_MODES:
            raise ValueError(f"obs_mode must be one of {OBS_MODES}")
        self.spec_maze = spec
        self.model = MazeModel(spec)
        self.obs_mode = obs_mode
        self.render_mode = render_mode
        self.max_steps = spec.max_steps
        self.action_space = spaces.Discrete(4)
        H, W = obs_shape or spec.shape
        if H < spec.rows or W < spec.cols:
            raise ValueError(f"obs_shape {obs_shape} is smaller than the maze {spec.shape}")
        self.obs_shape = (H, W)
        self.window = window
        if obs_mode == "index":
            self.observation_space = spaces.Discrete(self.model.n_states)
        elif obs_mode == "grid":
            self.observation_space = spaces.Box(0.0, 1.0, (N_CHANNELS, H, W), np.float32)
        else:
            if window % 2 == 0:
                raise ValueError("window must be odd")
            self.observation_space = spaces.Box(0.0, 1.0, (N_CHANNELS, window, window), np.float32)
        self._static = self._static_planes()
        self.state = self.model.start
        self.t = 0
        self._u = 1.0 - spec.slip_prob

    # ------------------------------------------------------------------ obs
    def _static_planes(self) -> np.ndarray:
        H, W = self.obs_shape
        planes = np.zeros((N_CHANNELS, H, W), np.float32)
        planes[0] = 1.0
        for r, row in enumerate(self.spec_maze.grid):
            for c, ch in enumerate(row):
                planes[0, r, c] = 1.0 if ch == "#" else 0.0
                planes[2, r, c] = 1.0 if ch == "G" else 0.0
                planes[3, r, c] = 1.0 if ch == "T" else 0.0
        return planes

    def _obs(self):
        if self.obs_mode == "index":
            return self.state
        r, c = self.model.cells[self.state]
        if self.obs_mode == "grid":
            o = self._static.copy()
            o[1, r, c] = 1.0
            return o
        k = self.window // 2
        H, W = self.obs_shape
        o = np.zeros((N_CHANNELS, self.window, self.window), np.float32)
        o[0] = 1.0
        r0, r1, c0, c1 = max(0, r - k), min(H, r + k + 1), max(0, c - k), min(W, c + k + 1)
        o[:, r0 - (r - k):r1 - (r - k), c0 - (c - k):c1 - (c - k)] = self._static[:, r0:r1, c0:c1]
        o[1, k, k] = 1.0
        return o

    # ------------------------------------------------------------------ API
    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        self.state = self.model.start
        self.t = 0
        return self._obs(), {"cell": self.model.cells[self.state]}

    def sample_outcome(self) -> int:
        """Which of the 3 outcomes happens (0 = intended)."""
        if self._u >= 1.0:
            return 0
        u = self.np_random.random()
        if u < self._u:
            return 0
        return 1 if u < self._u + (1.0 - self._u) / 2.0 else 2

    def step(self, action: int):
        m = self.model
        s, a = self.state, int(action)
        k = self.sample_outcome()
        ns = int(m.next[s, a, k])
        reward = float(m.reward[s, a, k])
        terminated = bool(m.done[s, a, k])
        self.state = ns
        self.t += 1
        truncated = (not terminated) and self.t >= self.max_steps
        info = {"cell": m.cells[ns], "bumped": bool(m.bump[s, a, k]), "slipped": k != 0,
                "goal": bool(m.is_goal[ns]), "trap": bool(m.is_trap[ns])}
        return self._obs(), reward, terminated, truncated, info

    # ------------------------------------------------------------------ render
    def render(self):
        if self.render_mode == "ansi":
            rows = [list(r) for r in self.spec_maze.grid]
            r, c = self.model.cells[self.state]
            rows[r][c] = "A"
            return "\n".join("".join(r) for r in rows)
        if self.render_mode == "rgb_array":
            return render_rgb(self.spec_maze, self.model.cells[self.state])
        return None


def render_rgb(spec: MazeSpec, agent=None, cell_px: int = 24) -> np.ndarray:
    R, C = spec.shape
    img = np.zeros((R * cell_px, C * cell_px, 3), np.uint8)
    names = {"#": "wall", ".": "free", "S": "start", "G": "goal", "T": "trap"}
    for r, row in enumerate(spec.grid):
        for c, ch in enumerate(row):
            img[r * cell_px:(r + 1) * cell_px, c * cell_px:(c + 1) * cell_px] = PALETTE[names[ch]]
    img[::cell_px, :] = 160
    img[:, ::cell_px] = 160
    if agent is not None:
        r, c = agent
        m = cell_px // 4
        img[r * cell_px + m:(r + 1) * cell_px - m, c * cell_px + m:(c + 1) * cell_px - m] = PALETTE["agent"]
    return img
