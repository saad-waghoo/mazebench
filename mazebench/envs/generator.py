"""Random maze generator (recursive backtracker or randomized Prim's), always solvable.

1. Carve a perfect maze (exactly one route between any two cells) on a lattice
   of cells at even coordinates; everything else starts as wall.
2. Knock down random walls until the wall fraction is <= `wall_density`. This adds
   loops and open areas (a perfect maze is ~45-55% wall depending on size).
3. Start at the top-left cell; goal at the free cell farthest from it (BFS), or
   at the bottom-right corner cell with goal="corner".
4. Place `n_traps` traps on random free cells, rejecting any placement that would
   cut every route from S to G. With trap_bias > 0, a trap is placed next to the
   current shortest route with that probability (traps that matter).

Same arguments + same seed -> same maze.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from ..grid import bfs_tree, path_to
from ..parsers.validate import validate
from ..spec import MAX_COLS, MAX_ROWS, MazeSpec, Rewards

ALGORITHMS = ("backtracker", "prim")


def _carve_perfect(rows: int, cols: int, rng: np.random.Generator, algorithm: str) -> np.ndarray:
    wall = np.ones((rows, cols), dtype=bool)
    ch, cw = (rows + 1) // 2, (cols + 1) // 2           # lattice size
    visited = np.zeros((ch, cw), dtype=bool)
    dirs = ((-1, 0), (1, 0), (0, -1), (0, 1))

    def open_cell(i, j):
        wall[2 * i, 2 * j] = False

    def open_between(i, j, ni, nj):
        wall[i + ni, j + nj] = False                     # (2i + 2ni) / 2 = i + ni in grid coords

    def neighbours(i, j):
        return [(i + di, j + dj) for di, dj in dirs if 0 <= i + di < ch and 0 <= j + dj < cw]

    if algorithm == "backtracker":
        stack = [(0, 0)]
        visited[0, 0] = True
        open_cell(0, 0)
        while stack:
            i, j = stack[-1]
            nbrs = [(a, b) for a, b in neighbours(i, j) if not visited[a, b]]
            if not nbrs:
                stack.pop()
                continue
            ni, nj = nbrs[int(rng.integers(len(nbrs)))]
            visited[ni, nj] = True
            open_cell(ni, nj)
            open_between(i, j, ni, nj)
            stack.append((ni, nj))
    elif algorithm == "prim":
        visited[0, 0] = True
        open_cell(0, 0)
        frontier = [(0, 0, a, b) for a, b in neighbours(0, 0)]
        while frontier:
            k = int(rng.integers(len(frontier)))
            i, j, ni, nj = frontier[k]
            frontier[k] = frontier[-1]
            frontier.pop()
            if visited[ni, nj]:
                continue
            visited[ni, nj] = True
            open_cell(ni, nj)
            open_between(i, j, ni, nj)
            frontier.extend((ni, nj, a, b) for a, b in neighbours(ni, nj) if not visited[a, b])
    else:
        raise ValueError(f"algorithm must be one of {ALGORITHMS}")
    return wall


def generate_maze(rows: int = 10, cols: Optional[int] = None, seed: int = 0, algorithm: str = "backtracker",
                  wall_density: float = 0.35, n_traps: int = 1, trap_bias: float = 0.5, goal: str = "far",
                  slip_prob: float = 0.0, max_steps: Optional[int] = None, gamma: float = 0.95,
                  rewards: Optional[Rewards] = None, name: Optional[str] = None) -> MazeSpec:
    cols = rows if cols is None else cols
    if not (3 <= rows <= MAX_ROWS and 3 <= cols <= MAX_COLS):
        raise ValueError(f"size must be between 3x3 and {MAX_ROWS}x{MAX_COLS}")
    if not 0.0 <= wall_density < 1.0:
        raise ValueError("wall_density must be in [0, 1)")
    rng = np.random.default_rng(seed)
    wall = _carve_perfect(rows, cols, rng, algorithm)

    # 2. remove walls (interior ones first in random order) until density target is met
    target = int(np.floor(wall_density * rows * cols))
    wall_cells = np.argwhere(wall)
    rng.shuffle(wall_cells)
    n_walls = int(wall.sum())
    for r, c in wall_cells:
        if n_walls <= target:
            break
        wall[r, c] = False
        n_walls -= 1

    grid = [["#" if wall[r, c] else "." for c in range(cols)] for r in range(rows)]
    grid[0][0] = "S"
    spec = MazeSpec(grid=["".join(r) for r in grid], rewards=rewards or Rewards(), slip_prob=slip_prob,
                    gamma=gamma, max_steps=max_steps or 1)

    # 3. goal
    dist, _ = bfs_tree(spec)
    if goal == "corner":
        corner = max((cell for cell in dist), key=lambda c: (c[0] + c[1], c))
        g = corner
    elif goal == "far":
        g = max(dist, key=lambda c: (dist[c], c))
    else:
        raise ValueError("goal must be 'far' or 'corner'")
    grid[g[0]][g[1]] = "G"

    # 4. traps
    def current():
        return MazeSpec(grid=["".join(r) for r in grid], rewards=spec.rewards, slip_prob=slip_prob,
                        gamma=gamma, max_steps=1)

    placed, attempts = 0, 0
    while placed < n_traps and attempts < 50 * (n_traps + 1):
        attempts += 1
        cur = current()
        d, parent = bfs_tree(cur)
        route = set(path_to(parent, g)) if g in d else set()
        free = [(r, c) for r in range(rows) for c in range(cols) if grid[r][c] == "."]
        if not free:
            break
        if trap_bias > 0 and rng.random() < trap_bias:
            near = [cell for cell in free if cell not in route
                    and any(abs(cell[0] - p[0]) + abs(cell[1] - p[1]) == 1 for p in route)]
            pool = near or free
        else:
            pool = free
        cell = pool[int(rng.integers(len(pool)))]
        grid[cell[0]][cell[1]] = "T"
        if g not in bfs_tree(current())[0]:
            grid[cell[0]][cell[1]] = "."          # would block every route: undo
            continue
        placed += 1

    final = current()
    shortest = bfs_tree(final)[0][g]
    final.max_steps = max_steps or max(200, 8 * shortest, 2 * rows * cols)
    final.name = name or f"{algorithm}_{rows}x{cols}_d{wall_density:g}_t{placed}_s{seed}"
    rep = validate(final)
    if not rep.ok:   # should be impossible; fail loudly rather than return a broken maze
        raise RuntimeError(f"generator produced an invalid maze: {rep.errors}")
    return final


def maze_set(seeds, **kwargs) -> list[MazeSpec]:
    return [generate_maze(seed=int(s), **kwargs) for s in seeds]
