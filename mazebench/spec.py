"""MazeSpec: the single in-memory description of a maze environment.

Every parser (text / JSON / CSV) produces a MazeSpec; the validator checks it;
the environment, exact baselines and agents all consume it.

Grid symbols
    S  start (exactly one)
    G  goal  (one or more; terminal, positive reward)
    T  trap  (zero or more; terminal, negative reward)
    #  wall  (cannot be entered; bumping costs `rewards.wall`, agent stays)
    .  free cell

Cells are (row, col) tuples with row 0 at the top.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

WALL, FREE, START, GOAL, TRAP = "#", ".", "S", "G", "T"
SYMBOLS = (START, GOAL, TRAP, WALL, FREE)

# Action order matches the original lab script: 0=Up 1=Down 2=Left 3=Right.
ACTIONS = ((-1, 0), (1, 0), (0, -1), (0, 1))
ACTION_NAMES = ("Up", "Down", "Left", "Right")
ACTION_ARROWS = ("↑", "↓", "←", "→")
# The two perpendicular actions for each action (used by slip).
PERPENDICULAR = {0: (2, 3), 1: (2, 3), 2: (0, 1), 3: (0, 1)}

MAX_ROWS = 50
MAX_COLS = 50

Cell = tuple[int, int]


@dataclass
class Rewards:
    goal: float = 100.0
    trap: float = -50.0
    step: float = -1.0
    wall: float = -5.0


@dataclass
class MazeSpec:
    grid: list[str]
    rewards: Rewards = field(default_factory=Rewards)
    slip_prob: float = 0.0
    max_steps: int = 200
    gamma: float = 0.95
    # Optional per-cell overrides of the terminal rewards.
    goal_rewards: dict[Cell, float] = field(default_factory=dict)
    trap_rewards: dict[Cell, float] = field(default_factory=dict)
    # Optional cost of ENTERING each cell (positive). If given, a normal move into
    # cell c gives reward -costs[c] instead of rewards.step.
    costs: Optional[np.ndarray] = None
    name: str = "maze"

    # ---- derived geometry -------------------------------------------------
    @property
    def rows(self) -> int:
        return len(self.grid)

    @property
    def cols(self) -> int:
        return len(self.grid[0]) if self.grid else 0

    @property
    def shape(self) -> tuple[int, int]:
        return (self.rows, self.cols)

    def cells(self, symbol: str) -> list[Cell]:
        return [(r, c) for r, row in enumerate(self.grid) for c, ch in enumerate(row) if ch == symbol]

    @property
    def start(self) -> Cell:
        s = self.cells(START)
        if len(s) != 1:
            raise ValueError(f"maze has {len(s)} start cells, expected exactly 1")
        return s[0]

    @property
    def goals(self) -> list[Cell]:
        return self.cells(GOAL)

    @property
    def traps(self) -> list[Cell]:
        return self.cells(TRAP)

    @property
    def walls(self) -> list[Cell]:
        return self.cells(WALL)

    def is_wall(self, cell: Cell) -> bool:
        r, c = cell
        return not (0 <= r < self.rows and 0 <= c < self.cols) or self.grid[r][c] == WALL

    def is_terminal(self, cell: Cell) -> bool:
        return self.grid[cell[0]][cell[1]] in (GOAL, TRAP)

    def goal_reward(self, cell: Cell) -> float:
        return float(self.goal_rewards.get(cell, self.rewards.goal))

    def trap_reward(self, cell: Cell) -> float:
        return float(self.trap_rewards.get(cell, self.rewards.trap))

    def step_reward(self, cell: Cell) -> float:
        """Reward for a normal (non-terminal, non-bump) move into `cell`."""
        if self.costs is not None:
            return -float(self.costs[cell])
        return float(self.rewards.step)

    def enter_cost(self, cell: Cell) -> float:
        """Path cost of entering `cell` (1 per move unless per-cell costs are given)."""
        if self.costs is not None:
            return float(self.costs[cell])
        return 1.0

    @property
    def has_unit_costs(self) -> bool:
        return self.costs is None or bool(np.all(self.costs == self.costs.flat[0]))

    def move(self, cell: Cell, action: int) -> Cell:
        """Deterministic effect of `action`: next cell, or the same cell on a bump."""
        dr, dc = ACTIONS[action]
        nxt = (cell[0] + dr, cell[1] + dc)
        return cell if self.is_wall(nxt) else nxt

    def to_dict(self) -> dict:
        d = {
            "name": self.name,
            "grid": list(self.grid),
            "rewards": vars(self.rewards).copy(),
            "slip_prob": self.slip_prob,
            "max_steps": self.max_steps,
            "gamma": self.gamma,
        }
        if self.goal_rewards:
            d["goal_rewards"] = [{"cell": list(k), "reward": v} for k, v in self.goal_rewards.items()]
        if self.trap_rewards:
            d["trap_rewards"] = [{"cell": list(k), "reward": v} for k, v in self.trap_rewards.items()]
        if self.costs is not None:
            d["costs"] = self.costs.tolist()
        return d

    def text(self) -> str:
        return "\n".join(self.grid)
