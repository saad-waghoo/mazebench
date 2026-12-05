import importlib.util
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from mazebench.envs import GridMazeEnv, MazeModel
from mazebench.parsers import load_maze, load_maze_string

ROOT = Path(__file__).resolve().parents[1]


def load_reference():
    spec = importlib.util.spec_from_file_location("maze_rl_reference", ROOT / "reference" / "maze_rl.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_transitions_match_original_script():
    ref = load_reference()
    spec = load_maze(ROOT / "examples" / "original.txt")
    m = MazeModel(spec)
    for s, cell in enumerate(m.cells):
        if m.terminal[s]:
            continue
        for a in range(4):
            ns, r, done = ref.step(cell, a)
            assert m.cells[m.det_next[s, a]] == ns
            assert m.det_reward[s, a] == r
            assert m.det_done[s, a] == done


def test_hand_checked_3x3():
    # S . .
    # . # T
    # . . G
    spec = load_maze_string("S..\n.#T\n..G")
    env = GridMazeEnv(spec)
    obs, _ = env.reset(seed=0)
    assert env.model.cells[obs] == (0, 0)
    _, r, term, trunc, info = env.step(0)            # up into boundary
    assert (r, term, info["bumped"], info["cell"]) == (-5, False, True, (0, 0))
    _, r, term, _, info = env.step(3)                # right
    assert (r, term, info["cell"]) == (-1, False, (0, 1))
    _, r, _, _, info = env.step(1)                   # down into wall
    assert (r, info["cell"], info["bumped"]) == (-5, (0, 1), True)
    env.step(3)                                      # (0, 2)
    _, r, term, _, info = env.step(1)                # into trap (1, 2)
    assert (r, term, info["trap"]) == (-50, True, True)
    env.reset()
    for a in (1, 1, 3, 3):
        _, r, term, _, info = env.step(a)
    assert (r, term, info["goal"], info["cell"]) == (100, True, True, (2, 2))


def test_truncation_at_max_steps():
    spec = load_maze_string('{"grid": ["S...G"], "max_steps": 5}')
    env = GridMazeEnv(spec)
    env.reset(seed=0)
    for t in range(5):
        _, _, term, trunc, _ = env.step(2)           # keep bumping left
    assert not term and trunc


def test_slip_model_probabilities():
    spec = load_maze_string('{"grid": ["...", ".S.", "..G"], "slip_prob": 0.3}')
    m = MazeModel(spec)
    s = m.start
    P = m.dense_P()
    np.testing.assert_allclose(P.sum(axis=2), 1.0)
    up = m.index[0, 1]
    left = m.index[1, 0]
    right = m.index[1, 2]
    np.testing.assert_allclose(P[s, 0, up], 0.7)
    np.testing.assert_allclose(P[s, 0, left], 0.15)
    np.testing.assert_allclose(P[s, 0, right], 0.15)
    down = m.index[2, 1]
    assert P[s, 0, down] == 0.0  # never the opposite direction


def test_slip_sampling_frequencies():
    spec = load_maze_string('{"grid": ["...", ".S.", "..G"], "slip_prob": 0.2}')
    env = GridMazeEnv(spec)
    env.reset(seed=123)
    counts = {}
    n = 20000
    for _ in range(n):
        env.reset()
        _, _, _, _, info = env.step(0)
        counts[info["cell"]] = counts.get(info["cell"], 0) + 1
    assert set(counts) == {(0, 1), (1, 0), (1, 2)}
    assert abs(counts[(0, 1)] / n - 0.8) < 0.015
    assert abs(counts[(1, 0)] / n - 0.1) < 0.01
    assert abs(counts[(1, 2)] / n - 0.1) < 0.01


def test_slip_into_wall_bumps():
    spec = load_maze_string('{"grid": ["#.#", "#S#", "#G#"], "slip_prob": 0.5}')
    m = MazeModel(spec)
    s = m.start
    # moving down: intended reaches G, perpendicular moves (left/right) hit walls
    assert m.done[s, 1, 0] and m.reward[s, 1, 0] == 100
    assert m.bump[s, 1, 1] and m.bump[s, 1, 2] and m.next[s, 1, 1] == s


def test_seeding_reproducible():
    spec = load_maze(ROOT / "examples" / "original_slippery.json")
    def run(seed):
        env = GridMazeEnv(spec)
        env.reset(seed=seed)
        return [env.step(i % 4)[0] for i in range(50)]
    assert run(7) == run(7)
    assert run(7) != run(8)


@pytest.mark.parametrize("mode", ["index", "grid", "window"])
def test_gymnasium_checker(mode):
    spec = load_maze(ROOT / "examples" / "original_slippery.json")
    env = GridMazeEnv(spec, obs_mode=mode, obs_shape=(12, 12) if mode == "grid" else None)
    check_env(env, skip_render_check=True)


def test_grid_obs_padding_and_window():
    spec = load_maze_string("S.\n.G")
    env = GridMazeEnv(spec, obs_mode="grid", obs_shape=(4, 3))
    o, _ = env.reset(seed=0)
    assert o.shape == (4, 4, 3)
    assert o[0, 2:, :].all() and o[0, :, 2].all()    # padding is wall
    assert o[1, 0, 0] == 1 and o[2, 1, 1] == 1
    env = GridMazeEnv(spec, obs_mode="window", window=3)
    o, _ = env.reset(seed=0)
    assert o.shape == (4, 3, 3) and o[1, 1, 1] == 1
    assert o[0, 0, :].all() and o[0, :, 0].all()     # outside grid is wall
    assert o[2, 2, 2] == 1                            # goal diagonally down-right


def test_gym_make_and_render():
    spec = load_maze_string("S.\n.G")
    env = gym.make("MazeBench-v0", spec=spec, render_mode="ansi")
    env.reset(seed=0)
    assert env.render() == "A.\n.G"
    rgb = GridMazeEnv(spec, render_mode="rgb_array")
    rgb.reset(seed=0)
    assert rgb.render().shape == (48, 48, 3)
