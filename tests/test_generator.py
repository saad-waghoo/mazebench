import numpy as np
import pytest

from mazebench.baselines import bfs_shortest_path
from mazebench.envs.generator import generate_maze
from mazebench.parsers import validate


@pytest.mark.parametrize("algorithm", ["backtracker", "prim"])
@pytest.mark.parametrize("size", [5, 8, 15, 30])
def test_solvable_and_valid(algorithm, size):
    for seed in range(5):
        spec = generate_maze(size, seed=seed, algorithm=algorithm, n_traps=3)
        rep = validate(spec)
        assert rep.ok, rep.errors
        assert spec.shape == (size, size)
        assert bfs_shortest_path(spec).found


def test_deterministic_by_seed():
    a = generate_maze(12, seed=3, n_traps=2)
    b = generate_maze(12, seed=3, n_traps=2)
    c = generate_maze(12, seed=4, n_traps=2)
    assert a.grid == b.grid and a.grid != c.grid


def test_wall_density_controls_walls():
    dense = generate_maze(21, seed=0, wall_density=0.9, n_traps=0)    # perfect maze, nothing removed
    sparse = generate_maze(21, seed=0, wall_density=0.2, n_traps=0)
    frac = lambda s: len(s.walls) / (s.rows * s.cols)
    assert frac(sparse) <= 0.2 + 1e-9 < frac(dense)


def test_perfect_maze_has_unique_routes():
    # with no walls removed, a backtracker maze is a tree: free cells - 1 == number of adjacencies
    spec = generate_maze(11, seed=1, wall_density=0.99, n_traps=0)
    free = {(r, c) for r in range(spec.rows) for c in range(spec.cols) if spec.grid[r][c] != "#"}
    edges = sum(((r + 1, c) in free) + ((r, c + 1) in free) for r, c in free)
    assert edges == len(free) - 1


def test_trap_count_and_options():
    spec = generate_maze(15, seed=2, n_traps=4, slip_prob=0.1, goal="corner")
    assert len(spec.traps) == 4 and spec.slip_prob == 0.1
    assert spec.goals == [max(spec.goals)]


def test_bad_args():
    with pytest.raises(ValueError):
        generate_maze(2)
    with pytest.raises(ValueError):
        generate_maze(10, algorithm="kruskal")
