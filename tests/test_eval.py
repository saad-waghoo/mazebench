import numpy as np
import pytest

from mazebench.agents import Budget
from mazebench.envs import MazeModel
from mazebench.envs.generator import generate_maze
from mazebench.eval.metrics import (convergence_episode_original, moving_average, policy_metrics,
                                    steps_to_threshold, visitation)
from mazebench.eval.runner import curve_band, run_benchmark
from mazebench.eval.stats import bootstrap_ci, summarize
from mazebench.eval.tuning import tune
from mazebench.experiments.common import optimal_reference
from mazebench.parsers import load_maze_string


def test_bootstrap_ci_contains_mean_and_degenerate_cases():
    x = np.random.default_rng(0).normal(5, 1, 30)
    lo, hi = bootstrap_ci(x)
    assert lo < x.mean() < hi
    assert bootstrap_ci([3, 3, 3]) == (3.0, 3.0)
    s = summarize([1.0, None, 3.0])
    assert s["n"] == 2 and s["n_missing"] == 1 and s["mean"] == 2.0


def test_moving_average_and_original_convergence():
    assert np.allclose(moving_average([1, 2, 3, 4], 2), [1.5, 2.5, 3.5])
    succ = [0] * 100 + [1] * 200
    assert convergence_episode_original(succ) == 100 + 48   # first 50-window with >= 95% success
    assert convergence_episode_original([0] * 100) is None


def test_steps_to_threshold_requires_staying_above():
    ev = [{"episode": i, "env_steps": 10 * i, "success_prob": p} for i, p in enumerate([0, 1, 0, 1, 1])]
    assert steps_to_threshold(ev) == {"episode": 3, "env_steps": 30}
    assert steps_to_threshold(ev[:3])["env_steps"] is None


def test_policy_metrics_optimal_vs_bad():
    spec = load_maze_string("S..\n.#.\n.TG")
    m = MazeModel(spec)
    opt = optimal_reference(spec, m)
    good = policy_metrics(m, opt["vi"].policy, opt)
    assert good["regret"] == pytest.approx(0) and good["path_gap"] == 0 and good["success_prob"] == 1
    bad = policy_metrics(m, np.zeros(m.n_states, int), opt)
    assert bad["success_prob"] == 0 and bad["regret"] > 0 and bad["greedy_steps"] is None


def test_visitation_counts_path_cells():
    spec = load_maze_string("S.G")
    m = MazeModel(spec)
    v = visitation(m, np.full(m.n_states, 3))
    assert v[m.start] == 1 and v[m.index[0, 1]] == 1


def test_run_benchmark_ranks_and_bands():
    spec = load_maze_string("S...\n.##.\n..TG")
    res = run_benchmark(spec, ["q_learning", "dyna_q"], [0, 1], Budget(env_steps=3000), eval_every_steps=200)
    assert set(res.summary.algo) == {"q_learning", "dyna_q"}
    assert list(res.summary["rank"]) == [1, 2]
    assert len(res.per_seed) == 4
    b = curve_band(res.curves, "q_learning")
    assert {"env_steps", "mean", "lo", "hi"} <= set(b.columns)
    algo, seed = res.best()
    assert algo == res.summary.iloc[0]["algo"]


def test_tune_smoke():
    dev = [generate_maze(5, seed=1000, n_traps=1)]
    best, trials = tune("q_learning", dev, [0], env_steps=1500, n_trials=3)
    assert "alpha" in best and len(trials) == 3
    assert trials.iloc[0]["params_alpha"] == pytest.approx(0.1)    # trial 0 = original defaults
