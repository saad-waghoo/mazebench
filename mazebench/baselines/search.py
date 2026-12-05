"""Exact shortest paths on deterministic mazes (the ground truth for path length).

Traps are treated as impassable: a route through a trap ends the episode, so it is
never a valid route to the goal.

    bfs_shortest_path  fewest moves (unit costs)
    astar_path         least total entry cost (per-cell costs), Manhattan heuristic
    shortest_path      BFS when costs are uniform, A* otherwise
"""
from __future__ import annotations

import heapq
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from ..grid import bfs_tree, path_to
from ..spec import GOAL, TRAP, Cell, MazeSpec


@dataclass
class PathResult:
    path: list[Cell] = field(default_factory=list)   # includes start and goal
    goal: Optional[Cell] = None
    method: str = ""

    @property
    def found(self) -> bool:
        return self.goal is not None

    @property
    def steps(self) -> Optional[int]:
        return len(self.path) - 1 if self.found else None

    def cost(self, spec: MazeSpec) -> Optional[float]:
        return path_cost(spec, self.path) if self.found else None


def path_cost(spec: MazeSpec, path: list[Cell]) -> float:
    return float(sum(spec.enter_cost(c) for c in path[1:]))


def bfs_shortest_path(spec: MazeSpec) -> PathResult:
    dist, parent = bfs_tree(spec)
    goals = [g for g in spec.goals if g in dist]
    if not goals:
        return PathResult(method="bfs")
    g = min(goals, key=lambda c: (dist[c], c))
    return PathResult(path_to(parent, g), g, "bfs")


def astar_path(spec: MazeSpec) -> PathResult:
    goals = spec.goals
    min_cost = 1.0 if spec.costs is None else float(
        min(spec.enter_cost((r, c)) for r in range(spec.rows) for c in range(spec.cols) if spec.grid[r][c] != "#"))

    def h(cell):  # admissible: every move costs at least min_cost
        return min_cost * min(abs(cell[0] - g[0]) + abs(cell[1] - g[1]) for g in goals)

    start = spec.start
    g_score = {start: 0.0}
    parent = {start: None}
    heap = [(h(start), 0.0, start)]
    closed = set()
    while heap:
        _, g, cell = heapq.heappop(heap)
        if cell in closed:
            continue
        closed.add(cell)
        sym = spec.grid[cell[0]][cell[1]]
        if sym == GOAL:
            return PathResult(path_to(parent, cell), cell, "astar")
        if sym == TRAP and cell != start:
            continue
        for a in range(4):
            nxt = spec.move(cell, a)
            if nxt == cell or spec.grid[nxt[0]][nxt[1]] == TRAP:
                continue
            ng = g + spec.enter_cost(nxt)
            if ng < g_score.get(nxt, np.inf) - 1e-12:
                g_score[nxt] = ng
                parent[nxt] = cell
                heapq.heappush(heap, (ng + h(nxt), ng, nxt))
    return PathResult(method="astar")


def shortest_path(spec: MazeSpec) -> PathResult:
    return bfs_shortest_path(spec) if spec.has_unit_costs else astar_path(spec)
