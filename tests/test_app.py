import time
from pathlib import Path

import pytest

pytest.importorskip("gradio")

from mazebench.app.app import editor_image, rollout_gif, spec_from_text
from mazebench.app.jobs import JobManager, check_request, load_limits
from mazebench.envs import MazeModel
from mazebench.parsers import load_maze_string


def test_spec_from_text_valid_invalid_and_slip():
    spec, msg = spec_from_text("S..\n.#.\n..G", 0.2)
    assert spec is not None and spec.slip_prob == 0.2 and "4 steps" in msg
    spec, msg = spec_from_text("S.#\nT..\n##G".replace("T..", "T.#"), 0.0)
    assert spec is None and "Invalid" in msg
    assert editor_image("S.\n.G").shape == (88, 88, 3)   # 2x2 grid at the 44 px max cell size
    assert editor_image("S.x\n.G") is not None     # unknown symbols still preview


def test_demo_caps():
    lim = load_limits(local=False)
    spec = load_maze_string("S..\n..G")
    assert check_request(spec, ["q_learning"], 3, 10_000, lim) == []
    errs = check_request(spec, ["dqn"], lim["deep_max_seeds"] + 1, lim["deep_max_env_steps"] + 1, lim)
    assert any("DQN" in e and "seeds" in e for e in errs) and any("DQN" in e and "steps" in e for e in errs)
    assert check_request(spec, [], 1, 1000, lim)
    big = load_maze_string("\n".join(["S" + "." * 34] + ["." * 35] * 33 + ["." * 34 + "G"]))
    assert any("demo allows" in e for e in check_request(big, ["q_learning"], 1, 1000, lim))
    assert load_limits(local=True)["max_seeds"] > lim["max_seeds"]


def test_job_manager_runs_and_reports_progress():
    lim = dict(load_limits(local=False), workers_per_job=1)
    jm = JobManager(lim)
    job = jm.submit(load_maze_string("S..\n.#.\n..G"), ["q_learning"], [0, 1], 2000, {})
    for _ in range(200):
        if job.status in ("done", "failed"):
            break
        time.sleep(0.05)
    assert job.status == "done", job.error
    assert job.done_runs == job.total_runs == 2
    spec = job.result.spec
    gif = rollout_gif(spec, MazeModel(spec), job.result.runs[("q_learning", 0)]["policy"], "t")
    assert Path(gif).exists()


def test_queue_full_is_rejected():
    lim = dict(load_limits(local=False), max_queue=0)
    with pytest.raises(RuntimeError, match="busy"):
        JobManager(lim).submit(load_maze_string("S.G"), ["q_learning"], [0], 100, {})
