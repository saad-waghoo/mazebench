"""Small graph helpers on a MazeSpec grid (deterministic moves only)."""
from __future__ import annotations

from collections import deque
from typing import Optional

from .spec import GOAL, TRAP, Cell, MazeSpec


def bfs_tree(spec: MazeSpec, source: Optional[Cell] = None, traps_passable: bool = False):
    """Breadth-first search over deterministic moves.

    Terminal cells are reached but not expanded (an episode ends there), except
    that traps are expanded when `traps_passable` is True (used by the validator
    to tell "unreachable" apart from "only reachable through a trap").

    Returns (dist, parent): dicts keyed by cell.
    """
    src = spec.start if source is None else source
    dist: dict[Cell, int] = {src: 0}
    parent: dict[Cell, Optional[Cell]] = {src: None}
    q = deque([src])
    while q:
        cell = q.popleft()
        sym = spec.grid[cell[0]][cell[1]]
        if cell != src and (sym == GOAL or (sym == TRAP and not traps_passable)):
            continue
        for a in range(4):
            nxt = spec.move(cell, a)
            if nxt not in dist:
                dist[nxt] = dist[cell] + 1
                parent[nxt] = cell
                q.append(nxt)
    return dist, parent


def path_to(parent: dict, target: Cell) -> list[Cell]:
    path = [target]
    while parent[path[-1]] is not None:
        path.append(parent[path[-1]])
    return path[::-1]
