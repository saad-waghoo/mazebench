from pathlib import Path

import numpy as np
import pytest

from mazebench.baselines import (astar_path, bfs_shortest_path, evaluate_policy, greedy_rollout,
                                 policy_iteration, shortest_path, value_iteration)
from mazebench.envs import GridMazeEnv, MazeModel
from mazebench.parsers import load_maze, load_maze_string

EX = Path(__file__).resolve().parents[1] / "examples"
G = 0.95


def test_bfs_original_is_22_and_matches_report_route():
    spec = load_maze(EX / "original.txt")
    res = bfs_shortest_path(spec)
    assert res.steps == 22 and res.goal == (9, 9)
    assert (8, 8) not in res.path                      # never through the trap
    assert astar_path(spec).steps == 22


def test_bfs_avoids_trap_even_if_longer():
    spec = load_maze_string("S.T.G\n.....")
    assert bfs_shortest_path(spec).steps == 6


def test_astar_uses_costs_and_differs_from_bfs():
    spec = load_maze(EX / "mud_costs.json")
    bfs, ast = bfs_shortest_path(spec), astar_path(spec)
    assert bfs.steps == 6 and bfs.cost(spec) == 31     # straight through the mud
    assert ast.steps == 10 and ast.cost(spec) == 10    # around it
    assert shortest_path(spec).method == "astar"


def test_multi_goal_nearest():
    spec = load_maze(EX / "multi_goal.json")
    assert bfs_shortest_path(spec).goal == (4, 0)


def test_vi_hand_checked_corridor():
    # S . G : V(mid) = 100, V(S) = -1 + 0.95 * 100 = 94
    m = MazeModel(load_maze_string("S.G"))
    vi = value_iteration(m)
    assert vi.V[m.index[0, 1]] == pytest.approx(100.0)
    assert vi.V[m.start] == pytest.approx(94.0)
    assert vi.policy[m.start] == 3


def test_vi_hand_checked_slip():
    # S G with slip p: Right succeeds w.p. 1-p, else bumps (-5) and stays.
    # V = ((1-p)*100 - 5p) / (1 - p*gamma)
    p = 0.2
    m = MazeModel(load_maze_string('{"grid": ["SG"], "slip_prob": %s}' % p))
    vi = value_iteration(m)
    assert vi.V[m.start] == pytest.approx(((1 - p) * 100 - 5 * p) / (1 - p * G))


def test_vi_equals_pi():
    for f in ["original.txt", "original_slippery.json", "cliff.json", "multi_goal.json", "mud_costs.json"]:
        m = MazeModel(load_maze(EX / f))
        vi, pi = value_iteration(m), policy_iteration(m)
        np.testing.assert_allclose(vi.V, pi.V, atol=1e-6)


def test_vi_original_greedy_path_22_and_exact_return():
    m = MazeModel(load_maze(EX / "original.txt"))
    vi = value_iteration(m)
    path = greedy_rollout(m, vi.policy)
    assert len(path) - 1 == 22 and m.is_goal[path[-1]]
    ev = evaluate_policy(m, vi.policy)
    expected = -sum(G ** t for t in range(21)) + G ** 21 * 100
    assert ev.success_prob == pytest.approx(1.0)
    assert ev.expected_steps == pytest.approx(22)
    assert ev.expected_return == pytest.approx(expected)
    assert vi.V[m.start] == pytest.approx(expected)


def test_vi_with_costs_prefers_detour():
    spec = load_maze(EX / "mud_costs.json")
    m = MazeModel(spec)
    path = greedy_rollout(m, value_iteration(m).policy)
    assert len(path) - 1 == 10


def test_multi_goal_vi_prefers_bigger_reward():
    m = MazeModel(load_maze(EX / "multi_goal.json"))
    path = greedy_rollout(m, value_iteration(m).policy)
    assert m.cells[path[-1]] == (2, 9)


def test_policy_eval_bad_policy():
    m = MazeModel(load_maze_string('{"grid": ["S.G"], "max_steps": 10}'))
    always_left = np.full(m.n_states, 2)
    ev = evaluate_policy(m, always_left)
    assert ev.success_prob == 0 and ev.timeout_prob == pytest.approx(1)
    assert ev.expected_return == pytest.approx(-5 * sum(G ** t for t in range(10)))
    assert ev.expected_steps == pytest.approx(10)


def test_exact_eval_matches_monte_carlo_with_slip():
    spec = load_maze(EX / "original_slippery.json")
    m = MazeModel(spec)
    vi = value_iteration(m)
    ev = evaluate_policy(m, vi.policy)
    env = GridMazeEnv(spec)
    env.reset(seed=0)
    n, succ, traps, rets = 4000, 0, 0, []
    for _ in range(n):
        s, _ = env.reset()
        ret, disc = 0.0, 1.0
        while True:
            s, r, term, trunc, info = env.step(vi.policy[s])
            ret += disc * r
            disc *= G
            if term or trunc:
                break
        succ += info["goal"]
        traps += info["trap"]
        rets.append(ret)
    assert abs(succ / n - ev.success_prob) < 0.02
    assert abs(traps / n - ev.trap_prob) < 0.02
    assert abs(np.mean(rets) - ev.expected_return) < 3 * np.std(rets) / np.sqrt(n) + 0.5


def test_stochastic_policy_eval():
    m = MazeModel(load_maze_string('{"grid": ["S.G"], "max_steps": 50}'))
    uniform = np.full((m.n_states, 4), 0.25)
    ev = evaluate_policy(m, uniform)
    assert 0 < ev.success_prob <= 1
    assert ev.success_prob + ev.trap_prob + ev.timeout_prob == pytest.approx(1)
