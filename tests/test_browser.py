"""The static build: browser.py (run here natively) must give what run_benchmark gives; the site must build."""
import json
import zipfile

import pytest

from mazebench.agents import Budget
from mazebench.app import browser as B
from mazebench.app import site
from mazebench.eval.runner import run_benchmark
from mazebench.parsers import load_maze_string

MAZE = "S..\n.#.\n..G"


def run_in_browser_module(job_id, body):
    plan = json.loads(B.plan(job_id, json.dumps(body)))
    if "__errors__" in plan:
        return plan
    outs = [B.train(B.task(job_id, i)) for i in range(len(plan["runs"]))]   # as the training workers do
    return json.loads(B.finish(job_id, outs, 1.0, 2))


def test_browser_runs_match_run_benchmark():
    body = {"text": MAZE, "algos": ["q_learning", "dyna_q"], "n_seeds": 2, "env_steps": 3000, "tuned": False,
            "name": "tiny"}
    res = run_in_browser_module("t1", body)
    assert [r["algo"] for r in res["summary"]] and len(res["runs"]) == 4 and not B.PENDING
    direct = run_benchmark(load_maze_string(MAZE), ["q_learning", "dyna_q"], [0, 1], Budget(env_steps=3000))
    mine = B.RESULTS["t1"].per_seed.drop(columns="wall_time")
    assert mine.equals(direct.per_seed.drop(columns="wall_time"))
    assert B.report_zip("t1")[:2] == b"PK" and json.loads(B.best_policy("t1"))["algo"] == res["best"]["algo"]
    assert B.file_name("t1", "zip") == "mazebench_tiny_t1.zip"


def test_browser_config_and_refusals():
    cfg = json.loads(B.config())
    assert cfg["browser"] and not cfg["limits"]["allow_deep"]
    assert not any(a["deep"] for a in cfg["agents"]) and len(cfg["examples"]) == 6
    assert json.loads(B.maze(json.dumps({"text": MAZE, "slip": 0.1})))["maze"]["slip"] == 0.1
    assert "__errors__" in json.loads(B.generate(json.dumps({"size": 2})))
    bad = run_in_browser_module("t2", {"text": "S#\n#G", "algos": ["q_learning"], "n_seeds": 1, "env_steps": 1000})
    assert bad["__errors__"][0] == "The maze isn't valid yet." and "t2" not in B.PENDING
    deep = run_in_browser_module("t3", {"text": MAZE, "algos": ["dqn"], "n_seeds": 1, "env_steps": 1000})
    assert any("deep agents are disabled" in e for e in deep["__errors__"])


def test_site_build(tmp_path):
    out = site.build(tmp_path / "site")
    landing = (out / "index.html").read_text()
    assert 'href="app.html"' in landing and "/static/" not in landing and (out / "assets" / "system.css").exists()
    html = (out / "app.html").read_text()
    assert '<script src="local.js"></script>' in html and 'href="app.css"' in html and "/static/" not in html
    vendored = sorted(p.name for p in site.VENDOR.glob("*.whl"))
    assert any(w.startswith("gymnasium-") for w in vendored)
    assert f"window.MB_WHEELS = {json.dumps(['wheels/' + w for w in vendored])}" in html
    assert sorted(p.name for p in (out / "wheels").iterdir()) == vendored
    for f in ("app.js", "app.css", "local.js", "py-worker.js"):
        assert (out / f).exists()
    names = zipfile.ZipFile(out / "mazebench.zip").namelist()
    assert "mazebench/app/browser.py" in names and "configs/demo_limits.yaml" in names and "examples/original.txt" in names
    assert not any("__pycache__" in n for n in names)
    (out / ".vercel").mkdir()
    (out / ".vercel" / "project.json").write_text("{}")
    (out / "stale.js").write_text("old")
    site.build(out)                                     # rebuilding its own folder is fine...
    assert (out / ".vercel" / "project.json").exists() and not (out / "stale.js").exists()   # ...and keeps the link
    other = tmp_path / "mine"
    other.mkdir()
    (other / "keep.txt").write_text("x")
    with pytest.raises(SystemExit):                     # never empties a folder it didn't make
        site.build(other)
    assert (other / "keep.txt").exists()
