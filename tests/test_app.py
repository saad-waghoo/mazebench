import time

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from mazebench.app.jobs import JobManager, check_request, load_limits  # noqa: E402
from mazebench.app.server import create_app, episode, preview_grid  # noqa: E402
from mazebench.envs import MazeModel  # noqa: E402
from mazebench.parsers import load_maze_string  # noqa: E402


@pytest.fixture(scope="module")
def client():
    return TestClient(create_app(limits=dict(load_limits(local=False), workers_per_job=1)))


def wait(client, job_id, timeout=120):
    t0 = time.time()
    while time.time() - t0 < timeout:
        st = client.get(f"/api/jobs/{job_id}").json()
        if st["status"] in ("done", "failed"):
            return st
        time.sleep(0.1)
    raise TimeoutError(job_id)


def test_page_and_config(client):
    assert "MazeBench" in client.get("/").text                     # the landing page
    assert 'id="maze"' in client.get("/app").text                  # the app
    assert client.get("/static/app.js").status_code == 200
    cfg = client.get("/api/config").json()
    assert cfg["examples"][0]["file"] == "original.txt" and len(cfg["examples"]) == 6
    assert {a["key"] for a in cfg["agents"]} >= {"q_learning", "sarsa", "dyna_q"}
    assert cfg["presets"]["Recommended"] == ["q_learning", "sarsa", "expected_sarsa", "dyna_q"]
    assert cfg["limits"]["max_seeds"] == load_limits(local=False)["max_seeds"]


def test_maze_parse_valid_invalid_csv_and_slip(client):
    r = client.post("/api/maze", json={"text": "S..\n.#.\n..G", "slip": 0.2}).json()
    assert r["ok"] and r["shortest_steps"] == 4 and r["maze"]["slip"] == 0.2
    opt = r["maze"]["optimal"]
    assert len(opt["V"]) == len(opt["policy"]) == len(r["maze"]["cells"]) and opt["path"][0] == [0, 0]
    bad = client.post("/api/maze", json={"text": "S.#\n###\n..G", "slip": 0}).json()
    assert not bad["ok"] and bad["errors"] and bad["preview"] == ["S.#", "###", "..G"]
    csv = client.post("/api/maze", json={"text": "S,.,#\n.,.,G\n", "slip": 0, "filename": "m.csv"}).json()
    assert csv["ok"] and csv["text"] == "S.#\n..G"
    js = client.post("/api/maze", json={"text": '{"grid": ["S..", "..G"], "slip_prob": 0.1}', "slip": 0.4}).json()
    assert js["ok"] and js["json"] and js["maze"]["slip"] == 0.1     # a JSON maze keeps its own slip
    assert preview_grid("S.x\n.G") == ["S..", ".G."]                 # unknown symbols still preview


def test_generate_and_run_rejections(client):
    text = client.post("/api/generate", json={"size": 7, "traps": 1, "seed": 2}).json()["text"]
    assert client.post("/api/maze", json={"text": text}).json()["ok"]
    r = client.post("/api/run", json={"text": text, "algos": ["q_learning"], "n_seeds": 99, "env_steps": 1000})
    assert r.status_code == 400 and "seeds" in r.json()["detail"]["errors"][0]
    r = client.post("/api/run", json={"text": "S#\n#G", "algos": ["q_learning"], "n_seeds": 1, "env_steps": 1000})
    assert r.status_code == 400
    assert client.get("/api/jobs/nope").status_code == 404


def test_full_run_result_and_downloads(client):
    r = client.post("/api/run", json={"text": "S..\n.#.\n..G", "algos": ["q_learning", "sarsa"], "n_seeds": 2,
                                      "env_steps": 3000, "name": "tiny maze"}).json()
    st = wait(client, r["job_id"])
    assert st["status"] == "done", st["error"]
    assert st["per_algo"] == {"q_learning": 2, "sarsa": 2} and len(st["log"]) == 4
    res = client.get(f"/api/jobs/{r['job_id']}/result").json()
    assert [row["rank"] for row in res["summary"]] == [1, 2]
    assert len(res["runs"]) == 4 and res["best"]["algo"] in ("q_learning", "sarsa")
    run = res["runs"][0]
    n_states = len(res["maze"]["cells"])
    assert len(run["policy"]) == len(run["values"]) == n_states and run["path"][0] == [0, 0]
    assert set(res["curves"]["sarsa"]) == {"success_prob", "regret"}
    assert res["timing"]["rates"]["q_learning"] > 0 and res["timing"]["overhead"] is not None
    z = client.get(f"/api/jobs/{r['job_id']}/report.zip")
    assert z.status_code == 200 and z.content[:2] == b"PK" and "tiny_maze" in z.headers["content-disposition"]
    pol = client.get(f"/api/jobs/{r['job_id']}/best_policy.json").json()
    assert pol["algo"] == res["best"]["algo"] and "policy" in pol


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
    assert job.done_runs == job.total_runs == 2 and len(job.log) == 2
    spec = job.result.spec
    cells = episode(spec, job.result.runs[("q_learning", 0)]["policy"])
    assert cells[0] == MazeModel(spec).cells[MazeModel(spec).start]


def test_queue_full_is_rejected():
    lim = dict(load_limits(local=False), max_queue=0)
    with pytest.raises(RuntimeError, match="busy"):
        JobManager(lim).submit(load_maze_string("S.G"), ["q_learning"], [0], 100, {})
