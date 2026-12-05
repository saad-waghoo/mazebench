"""The new implementation must reproduce the original lab script exactly on its maze."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from mazebench.agents import Budget, make_agent
from mazebench.envs import GridMazeEnv
from mazebench.parsers import load_maze

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def ref():
    spec = importlib.util.spec_from_file_location("maze_rl_reference", ROOT / "reference" / "maze_rl.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("seed", [0, 3, 9])
@pytest.mark.parametrize("algo,ref_name", [("q_learning", "q"), ("sarsa", "sarsa")])
def test_identical_q_tables_and_logs(ref, algo, ref_name, seed):
    Q_ref, rew, steps, succ, eps = ref.train(ref_name, 1000, 0.1, 0.95, 1.0, 0.01, 0.995, seed)
    env = GridMazeEnv(load_maze(ROOT / "examples" / "original.txt"))
    res = make_agent(algo).train(env, Budget(episodes=1000), seed=seed)
    Q_new = np.array([Q_ref[c] for c in env.model.cells])
    assert np.array_equal(Q_new, res.Q)
    assert np.array_equal(rew, res.logs["reward"])
    assert np.array_equal(steps, res.logs["steps"])
    assert np.array_equal(succ, res.logs["success"])
    assert np.allclose(eps, res.logs["epsilon"])


@pytest.mark.slow
def test_e1_experiment_matches_report(tmp_path):
    from mazebench.experiments import e1_reproduce
    res = e1_reproduce.run(results=tmp_path, progress=lambda *a: None)
    comp = res["comparison"]
    assert comp.match.all(), comp[~comp.match]
    assert (tmp_path / "e1" / "per_seed.csv").exists()
