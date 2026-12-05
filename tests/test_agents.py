import numpy as np
import pytest

from mazebench.agents import TABULAR_AGENTS, Budget, make_agent, resolve_algos
from mazebench.baselines import bfs_shortest_path, evaluate_policy, greedy_rollout
from mazebench.envs import GridMazeEnv
from mazebench.parsers import load_maze_string

MAZE_3X3 = "S..\n.#.\nT.G"


@pytest.mark.parametrize("algo", sorted(TABULAR_AGENTS))
def test_each_tabular_agent_solves_3x3(algo):
    spec = load_maze_string(MAZE_3X3)
    env = GridMazeEnv(spec)
    res = make_agent(algo, eps_decay=0.97).train(env, Budget(episodes=300), seed=0)
    path = greedy_rollout(env.model, res.policy)
    assert env.model.is_goal[path[-1]]
    assert len(path) - 1 == bfs_shortest_path(spec).steps == 4
    assert res.logs["reward"].shape == (300,)


@pytest.mark.parametrize("algo", sorted(TABULAR_AGENTS))
def test_each_tabular_agent_solves_3x3_with_slip(algo):
    spec = load_maze_string('{"grid": ["S..", ".#.", "..G"], "slip_prob": 0.1}')
    env = GridMazeEnv(spec)
    res = make_agent(algo, eps_decay=0.98).train(env, Budget(episodes=400), seed=1)
    assert evaluate_policy(env.model, res.policy).success_prob > 0.99


def test_seed_determinism():
    spec = load_maze_string('{"grid": ["S...", ".#..", "...G"], "slip_prob": 0.2}')
    a = make_agent("dyna_q").train(GridMazeEnv(spec), Budget(episodes=50), seed=3)
    b = make_agent("dyna_q").train(GridMazeEnv(spec), Budget(episodes=50), seed=3)
    c = make_agent("dyna_q").train(GridMazeEnv(spec), Budget(episodes=50), seed=4)
    assert np.array_equal(a.Q, b.Q) and not np.array_equal(a.Q, c.Q)


def test_env_step_budget_is_respected():
    spec = load_maze_string(MAZE_3X3)
    res = make_agent("q_learning").train(GridMazeEnv(spec), Budget(env_steps=777), seed=0)
    assert res.logs["env_steps"][-1] == 777


def test_eval_callback_and_final_eval():
    spec = load_maze_string(MAZE_3X3)
    env = GridMazeEnv(spec)
    res = make_agent("sarsa").train(env, Budget(episodes=25), seed=0,
                                    eval_fn=lambda pi: {"ok": 1}, eval_every=10)
    assert [e["episode"] for e in res.evals] == [10, 20, 25]


def test_unknown_param_and_algo():
    with pytest.raises(ValueError, match="unknown parameter"):
        make_agent("q_learning", alpah=0.1)
    with pytest.raises(ValueError, match="unknown algorithm"):
        resolve_algos("q_learning,ppo")
    assert resolve_algos("tabular") == list(TABULAR_AGENTS)
