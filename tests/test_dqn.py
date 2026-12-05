import numpy as np
import pytest

torch = pytest.importorskip("torch")

from mazebench.agents import Budget, make_agent
from mazebench.baselines import evaluate_policy, greedy_rollout
from mazebench.envs import GridMazeEnv
from mazebench.parsers import load_maze_string

FAST = dict(learning_starts=200, target_update=200, train_freq=1, batch_size=32, eps_frac=0.6, lr=1e-3,
            hidden=64, channels=8)


@pytest.mark.parametrize("algo", ["dqn", "double_dqn"])
def test_deep_agent_solves_3x3(algo):
    spec = load_maze_string("S..\n.#.\nT.G")
    env = GridMazeEnv(spec, obs_mode="grid")
    res = make_agent(algo, **FAST).train(env, Budget(env_steps=4000), seed=0)
    path = greedy_rollout(env.model, res.policy)
    assert env.model.is_goal[path[-1]] and len(path) - 1 == 4
    assert evaluate_policy(env.model, res.policy).success_prob == 1.0
    assert res.Q.shape == (env.model.n_states, 4)


def test_double_flag_and_multi_env_training():
    a = make_agent("double_dqn")
    assert a.params["double"] is True
    specs = [load_maze_string("S.G\n..."), load_maze_string("S..\n..G")]
    envs = [GridMazeEnv(s, obs_mode="grid", obs_shape=(3, 3)) for s in specs]
    res = make_agent("dqn", **FAST).train(envs, Budget(env_steps=600), seed=1)
    assert res.logs["env_steps"][-1] == 600 and "state_dict" in res.extra


def test_window_observation_works():
    spec = load_maze_string("S..\n.#.\n..G")
    env = GridMazeEnv(spec, obs_mode="window", window=5)
    res = make_agent("dqn", **FAST).train(env, Budget(env_steps=300), seed=0)
    assert res.policy.shape == (env.model.n_states,)
