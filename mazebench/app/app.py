"""MazeBench web app (Gradio).

Three steps: (1) pick, generate, draw or upload a maze; (2) choose agents and budget;
(3) run as a background job with live progress. Results: summary, leaderboard, A* path vs
learned path, policy arrows, learned and optimal value maps, learning curves with 95%
bootstrap bands, a replay of the greedy rollout, and downloads (report zip, best policy).
"""
from __future__ import annotations

import html
import shutil
import tempfile
import time
from pathlib import Path

import gradio as gr
import imageio.v2 as imageio
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from ..agents import ALL_AGENTS, DEEP_AGENTS, TABULAR_AGENTS  # noqa: E402
from ..baselines import greedy_rollout  # noqa: E402
from ..envs import GridMazeEnv, MazeModel  # noqa: E402
from ..envs.generator import generate_maze  # noqa: E402
from ..eval.bench_io import save_benchmark  # noqa: E402
from ..eval.runner import curve_band  # noqa: E402
from ..experiments.common import ROOT  # noqa: E402
from ..experiments.tune_dev import load_best_params  # noqa: E402
from ..parsers import MazeError, parse_maze, validate  # noqa: E402
from ..viz.plots import pretty  # noqa: E402
from . import render  # noqa: E402
from .jobs import JobManager, check_request, load_limits  # noqa: E402

TMP = Path(tempfile.gettempdir()) / "mazebench_app"
TMP.mkdir(exist_ok=True)

EXAMPLE_LABELS = {
    "original.txt": "Original lab maze · 10×10",
    "original_slippery.json": "Original maze, slippery floor",
    "cliff.json": "Cliff walk · 4×10",
    "multi_goal.json": "Two goals, different rewards",
    "mud_costs.json": "Mud field · per-cell costs",
    "small.csv": "Small maze · 5×5 (CSV)",
}
EXAMPLES = {EXAMPLE_LABELS.get(p.name, p.name): p for p in sorted((ROOT / "examples").glob("*.*"))}
DEFAULT_EXAMPLE = EXAMPLE_LABELS["original.txt"]
BRUSHES = {"Wall": "#", "Path": ".", "Trap": "T", "Goal": "G", "Start": "S"}
MODES = ["Examples", "Generate", "Draw", "Upload"]
SERIES = ["#0F766E", "#D97706", "#2563EB", "#BE185D", "#7C3AED", "#059669", "#B45309", "#475569", "#DC2626"]


def presets(allow_deep: bool) -> dict:
    p = {"Recommended · 4 agents": ["q_learning", "sarsa", "expected_sarsa", "dyna_q"],
         "Classic · Q-learning vs SARSA": ["q_learning", "sarsa"],
         "All tabular · 7 agents": list(TABULAR_AGENTS)}
    if allow_deep:
        p["Everything · incl. DQN"] = list(ALL_AGENTS)
    p["Custom…"] = None
    return p


# ----------------------------------------------------------------- maze helpers
def _rows(text: str) -> list[str]:
    return [r.rstrip() for r in text.splitlines() if r.strip() and not r.lstrip().startswith(";")]


def is_json(text: str) -> bool:
    return text.lstrip().startswith("{")


def spec_from_text(text: str, slip: float):
    """Parse the editor contents (text grid or JSON). Returns (spec or None, status HTML)."""
    try:
        spec = parse_maze(text)
    except MazeError as e:
        return None, status_html(False, "Invalid maze", e.errors)
    if not is_json(text):
        spec.slip_prob = float(slip)
    rep = validate(spec)
    if not rep.ok:
        return None, status_html(False, "Invalid maze", rep.errors)
    facts = [f"{spec.rows}×{spec.cols}", f"{len(spec.goals)} goal{'s' * (len(spec.goals) != 1)}",
             f"{len(spec.traps)} trap{'s' * (len(spec.traps) != 1)}",
             f"slip {spec.slip_prob:g}", f"shortest safe path <b>{rep.info['shortest_path_steps']} steps</b>"]
    return spec, status_html(True, "Valid", rep.warnings, " · ".join(facts))


def status_html(ok: bool, title: str, items: list[str], facts: str = "") -> str:
    cls = "ok" if ok else "bad"
    lis = "".join(f"<li>{html.escape(i)}</li>" for i in items)
    return (f"<div class='mb-status {cls}'><span class='dot'></span><b>{title}</b>"
            f"{(' · ' + facts) if facts else ''}{f'<ul>{lis}</ul>' if lis else ''}</div>")


def canvas(text: str):
    """Image of the maze being edited (also shown for partially invalid grids)."""
    try:
        grid = parse_maze(text).grid if is_json(text) else _rows(text)
    except MazeError:
        return None
    if not grid:
        return None
    w = max(len(r) for r in grid)
    grid = ["".join(ch if ch in "SGT#." else "." for ch in r.ljust(w, ".")) for r in grid][:60]
    return render.draw(grid)


editor_image = canvas   # backwards-compatible name


def paint(text: str, brush: str, mode: str, evt: gr.SelectData):
    if mode != "Draw":
        return gr.skip(), gr.skip()
    if is_json(text):
        gr.Warning("Drawing works on text grids. Load a text maze or start a blank grid.")
        return gr.skip(), gr.skip()
    rows = [list(r) for r in _rows(text)]
    if not rows:
        return gr.skip(), gr.skip()
    cell = render.cell_size(len(rows), max(len(r) for r in rows))
    r, c = render.cell_at(evt.index[0], evt.index[1], cell)
    if not (0 <= r < len(rows) and 0 <= c < len(rows[r])):
        return gr.skip(), gr.skip()
    sym = BRUSHES[brush]
    if sym == "S":   # exactly one start: move it
        rows = [["." if ch == "S" else ch for ch in row] for row in rows]
    rows[r][c] = sym
    new = "\n".join("".join(row) for row in rows)
    return new, canvas(new)


def load_example(label: str):
    text = EXAMPLES[label].read_text()
    return text, canvas(text)


def load_upload(file):
    if file is None:
        return gr.skip(), gr.skip()
    path = Path(file if isinstance(file, str) else file.name)
    text = path.read_text(encoding="utf-8-sig")
    if path.suffix.lower() == ".csv":
        try:
            text = parse_maze(text, "csv").text()
        except MazeError as e:
            gr.Warning("; ".join(e.errors))
    return text, canvas(text)


def do_generate(size, traps, seed, density, algo):
    spec = generate_maze(int(size), seed=int(seed), n_traps=int(traps), wall_density=float(density), algorithm=algo)
    return spec.text(), canvas(spec.text())


def random_seed():
    return int(np.random.default_rng().integers(0, 10_000))


def blank(rows, cols):
    g = [["."] * int(cols) for _ in range(int(rows))]
    g[0][0], g[-1][-1] = "S", "G"
    text = "\n".join("".join(r) for r in g)
    return text, canvas(text)


# ----------------------------------------------------------------- result views
def _ci(r, m, d=2):
    if not r.get(f"{m}_n"):
        return None, ""
    return r[f"{m}_mean"], f"{r[f'{m}_ci_low']:.{d}f}–{r[f'{m}_ci_high']:.{d}f}"


def leaderboard_html(res) -> str:
    s = res.summary
    n = int(s["n_seeds"].max())
    rows = []
    for _, r in s.iterrows():
        succ, succ_ci = _ci(r, "success_prob")
        reg, reg_ci = _ci(r, "regret")
        gap, _ = _ci(r, "path_gap")
        trap, _ = _ci(r, "trap_prob")
        k = int(r.seeds_reaching_95)
        steps = (f"{r.steps_to_95_mean:,.0f}<small>{k}/{n} seeds</small>" if k else f"<span class='muted'>never</span>"
                 f"<small>0/{n} seeds</small>")
        rank = int(r["rank"])
        badge = f"<span class='rank r{min(rank, 4)}'>{rank}</span>"
        bar = f"<div class='bar'><i style='width:{100 * (succ or 0):.0f}%'></i></div>"
        rows.append(
            f"<tr><td>{badge}</td><td class='agent'>{pretty(r.algo)}</td>"
            f"<td><b>{100 * succ:.0f}%</b>{bar}<small>95% CI {succ_ci}</small></td>"
            f"<td><b>{reg:.2f}</b><small>CI {reg_ci}</small></td>"
            f"<td>{'—' if gap is None else f'{gap:+.1f}'}</td>"
            f"<td>{'—' if trap is None else f'{100 * trap:.1f}%'}</td>"
            f"<td>{steps}</td><td>{r.wall_time_mean:.1f}s</td></tr>")
    head = ("<tr><th></th><th>Agent</th><th>Success</th><th>Regret</th><th>Path vs A*</th><th>Trap risk</th>"
            "<th>Steps to 95%</th><th>Time</th></tr>")
    note = (f"<p class='note'>Mean over {n} seeds. Success, regret and trap risk are computed exactly from the "
            "maze model for each agent's greedy policy. Regret = optimal expected return − agent's. "
            "Path vs A* = extra steps over the shortest safe path.</p>")
    return f"<div class='mb-table'><table>{head}{''.join(rows)}</table>{note}</div>"


def stats_html(res, seconds: float) -> str:
    algo, seed = res.best()
    best = res.summary.iloc[0]
    model = MazeModel(res.spec)
    path = greedy_rollout(model, res.runs[(algo, seed)]["policy"])
    reached = bool(model.is_goal[path[-1]])
    cards = [
        ("Best agent", pretty(algo), f"{100 * best.success_prob_mean:.0f}% success on average"),
        ("Shortest safe path", f"{res.optimal['steps']} steps", "A* / BFS with the full map"),
        ("Best learned path", f"{len(path) - 1} steps" if reached else "doesn't reach goal", f"{pretty(algo)}, seed {seed}"),
        ("Optimal success", f"{100 * res.optimal['success_prob']:.0f}%",
         "value iteration" + (" with slip" if res.spec.slip_prob > 0 else "")),
        ("Run time", f"{seconds:.1f}s", f"{len(res.per_seed)} training runs"),
    ]
    return "<div class='mb-stats'>" + "".join(
        f"<div class='card'><span>{a}</span><b>{b}</b><small>{c}</small></div>" for a, b, c in cards) + "</div>"


def _paths_image(res, algo, seed):
    model = MazeModel(res.spec)
    path = [model.cells[s] for s in greedy_rollout(model, res.runs[(algo, seed)]["policy"])]
    return render.draw(res.spec.grid, paths=[(res.optimal["path"], render.OPTIMAL), (path, render.ACCENT)])


def agent_views(res, algo_label, seed):
    if res is None:
        return [gr.skip()] * 5
    algo = {pretty(a): a for a in res.summary.algo}.get(algo_label, res.summary.algo.iloc[0])
    seeds = sorted(int(s) for s in res.per_seed[res.per_seed.algo == algo].seed)
    seed = int(seed) if seed is not None and int(seed) in seeds else seeds[0]
    run = res.runs[(algo, seed)]
    model = MazeModel(res.spec)
    paths = _paths_image(res, algo, seed)
    policy = render.draw(res.spec.grid, model=model, policy=run["policy"])
    value = (render.draw(res.spec.grid, model=model, values=np.asarray(run["Q"]).max(axis=1))
             if run["Q"] is not None else None)
    gif = rollout_gif(res.spec, model, run["policy"], f"{algo}_{seed}")
    return paths, policy, value, gif, gr.update(choices=seeds, value=seed)


def rollout_gif(spec, model, policy, tag) -> str:
    env = GridMazeEnv(spec)
    env.reset(seed=0)
    cell = render.cell_size(spec.rows, spec.cols, target=420)
    frames, trail = [], []
    s = env.model.start
    for _ in range(min(spec.max_steps, 300)):
        frames.append(render.draw(spec.grid, cell, agent=model.cells[s], trail=list(trail)))
        trail.append(model.cells[s])
        s, _, term, trunc, _ = env.step(int(policy[s]))
        if term or trunc:
            break
    frames += [render.draw(spec.grid, cell, agent=model.cells[s], trail=trail)] * 6
    out = TMP / f"rollout_{tag}_{int(time.time() * 1000)}.gif"
    imageio.mimsave(out, frames, duration=0.11, loop=0)
    return str(out)


def _curve(bands: dict, ylabel: str, optimum=None, symlog=False):
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": "#D9D4CA",
                         "axes.labelcolor": "#4B4F57", "xtick.color": "#6B6F77", "ytick.color": "#6B6F77"}):
        fig, ax = plt.subplots(figsize=(7.2, 3.6))
        fig.patch.set_facecolor("white")
        for i, (algo, b) in enumerate(bands.items()):
            col = SERIES[i % len(SERIES)]
            ax.step(b.env_steps, b["mean"], where="post", color=col, lw=2.2, label=pretty(algo))
            ax.fill_between(b.env_steps, b["lo"], b["hi"], step="post", color=col, alpha=0.13, lw=0)
        if optimum is not None:
            ax.axhline(optimum, color="#9A948A", ls=(0, (4, 3)), lw=1.2, label="Exact optimum")
        if symlog:
            ax.set_yscale("symlog", linthresh=1.0)
        ax.set_xlabel("Environment steps")
        ax.set_ylabel(ylabel)
        ax.grid(color="#EFEBE3", lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=9, ncol=min(5, len(bands) + 1), loc="upper center",
                  bbox_to_anchor=(0.5, 1.18))
        fig.tight_layout()
    return fig


def curves(res):
    s = {a: curve_band(res.curves, a) for a in res.summary.algo}
    r = {a: curve_band(res.curves, a, "regret") for a in res.summary.algo}
    return (_curve(s, "Success probability", res.optimal["success_prob"]),
            _curve(r, "Regret (lower is better)", 0.0, symlog=True))


def optimum_image(res):
    model = MazeModel(res.spec)
    return render.draw(res.spec.grid, model=model, values=res.optimal["vi"].V, policy=res.optimal["vi"].policy)


def downloads(res, job_id, name):
    d = TMP / f"run_{job_id}"
    if d.exists():
        shutil.rmtree(d)
    res.spec.name = name
    save_benchmark(res, d, title=f"MazeBench — {name}")
    (d / "README.txt").write_text("MazeBench run. section.md is the report; summary.csv the ranked table; "
                                  "best_policy.json / .npz the best greedy policy.\n")
    z = shutil.make_archive(str(TMP / f"mazebench_{name}_{job_id}"), "zip", d)
    return z, str(d / "best_policy.json")


def progress_html(text: str, frac: float | None = None) -> str:
    bar = "" if frac is None else f"<div class='mb-prog'><i style='width:{100 * frac:.0f}%'></i></div>"
    return f"<div class='mb-run'>{bar}<span>{text}</span></div>"


# ----------------------------------------------------------------- styling
THEME = gr.themes.Base(
    primary_hue=gr.themes.colors.teal, neutral_hue=gr.themes.colors.stone, radius_size=gr.themes.sizes.radius_lg,
    font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui", "sans-serif"],
    font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "ui-monospace", "monospace"],
).set(
    body_background_fill="#F6F4EF", body_text_color="#1F2328", block_background_fill="#FFFFFF",
    block_border_color="#E7E2D8", block_border_width="1px", block_shadow="0 1px 2px rgba(31,35,40,.04)",
    block_label_text_color="#6B6F77", block_title_text_color="#1F2328", input_background_fill="#FFFFFF",
    border_color_primary="#E7E2D8", button_primary_background_fill="#0F766E",
    button_primary_background_fill_hover="#115E59", button_primary_text_color="#FFFFFF",
    button_secondary_background_fill="#F1EEE7", button_secondary_background_fill_hover="#E8E3D9",
    button_secondary_text_color="#1F2328", slider_color="#0F766E", checkbox_label_background_fill_selected="#E6F2F0",
    checkbox_background_color_selected="#0F766E", color_accent_soft="#E6F2F0",
)

CSS = """
.gradio-container {max-width: 1220px !important; margin: auto;}
footer {display: none !important;}
.mb-hero {padding: 18px 4px 6px;}
.mb-hero h1 {font-size: 30px; letter-spacing: -0.02em; margin: 0; font-weight: 700;}
.mb-hero h1 span {color: #0F766E;}
.mb-hero p {color: #5B5F66; margin: 6px 0 0; font-size: 15px; max-width: 760px;}
.mb-step {display: flex; align-items: center; gap: 10px; font-weight: 650; font-size: 16px; margin: 2px 0 4px;}
.mb-step i {font-style: normal; width: 26px; height: 26px; border-radius: 50%; background: #0F766E; color: #fff;
  display: inline-flex; align-items: center; justify-content: center; font-size: 13px;}
.mb-card {background: #fff; border: 1px solid #E7E2D8; border-radius: 16px; padding: 16px !important;}
.mb-seg .wrap {gap: 6px !important;}
.mb-seg label {border-radius: 999px !important; padding: 6px 14px !important; border: 1px solid #E7E2D8 !important;
  background: #FBFAF7 !important;}
.mb-seg label.selected {background: #0F766E !important; color: #fff !important; border-color: #0F766E !important;}
.mb-canvas img {image-rendering: auto; border-radius: 12px;}
.mb-canvas {background: #F6F4EF !important; border: none !important;}
.mb-legend {display: flex; flex-wrap: wrap; gap: 12px; font-size: 13px; color: #5B5F66; margin: 4px 2px;}
.mb-legend span {display: inline-flex; align-items: center; gap: 6px;}
.mb-legend i {width: 14px; height: 14px; border-radius: 4px; display: inline-block;}
.mb-status {border-radius: 12px; padding: 10px 14px; font-size: 14px; border: 1px solid;}
.mb-status.ok {background: #EEF7F2; border-color: #CFE8DA; color: #1E4D36;}
.mb-status.bad {background: #FDF0EC; border-color: #F4D3C8; color: #7A2E1C;}
.mb-status .dot {display: inline-block; width: 8px; height: 8px; border-radius: 50%; margin-right: 8px;
  background: currentColor; vertical-align: middle;}
.mb-status ul {margin: 6px 0 0 18px; padding: 0;}
.mb-run {font-size: 14px; color: #4B4F57;}
.mb-prog {height: 8px; background: #EFEBE3; border-radius: 999px; overflow: hidden; margin: 4px 0 8px;}
.mb-prog i {display: block; height: 100%; background: linear-gradient(90deg, #14B8A6, #0F766E); transition: width .4s;}
.mb-runbtn {font-size: 16px !important; padding: 14px !important;}
.mb-hint {color: #6B6F77; font-size: 13px; margin: 0;}
.mb-stats {display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 12px;}
.mb-stats .card {background: #fff; border: 1px solid #E7E2D8; border-radius: 14px; padding: 14px;}
.mb-stats span {display: block; color: #6B6F77; font-size: 12px; text-transform: uppercase; letter-spacing: .05em;}
.mb-stats b {display: block; font-size: 22px; margin: 4px 0 2px; letter-spacing: -0.01em;}
.mb-stats small {color: #8A867E; font-size: 12px;}
@media (max-width: 900px) {.mb-stats {grid-template-columns: repeat(2, 1fr);}}
.mb-table table {width: 100%; border-collapse: collapse; font-size: 14px; border: none !important;}
.mb-table tr {border: none !important;}
.mb-table th, .mb-table td {border-left: none !important; border-right: none !important; border-top: none !important;
  background: transparent !important;}
.mb-cap {font-size: 13px; font-weight: 600; color: #4B4F57; margin: 4px 2px -4px;}
.mb-table th {text-align: left; color: #6B6F77; font-weight: 600; font-size: 12px; text-transform: uppercase;
  letter-spacing: .04em; padding: 8px 10px; border-bottom: 1px solid #E7E2D8 !important;}
.mb-table td {padding: 10px; border-bottom: 1px solid #F1EEE7 !important; vertical-align: top;}
.mb-table td small {display: block; color: #8A867E; font-size: 11.5px; margin-top: 2px;}
.mb-table .agent {font-weight: 600;}
.mb-table .muted {color: #A8A39A;}
.mb-table .bar {height: 5px; width: 90px; background: #EFEBE3; border-radius: 99px; margin-top: 4px; overflow: hidden;}
.mb-table .bar i {display: block; height: 100%; background: #0F766E;}
.mb-table .rank {display: inline-flex; width: 26px; height: 26px; border-radius: 50%; align-items: center;
  justify-content: center; font-weight: 700; font-size: 13px; background: #F1EEE7; color: #5B5F66;}
.mb-table .rank.r1 {background: #F2B740; color: #3D2B00;}
.mb-table .rank.r2 {background: #D9DCE1; color: #2F343B;}
.mb-table .rank.r3 {background: #E8C4A2; color: #4A2C10;}
.mb-table .note {color: #8A867E; font-size: 12.5px; margin-top: 10px;}
.mb-pathlegend {display: flex; gap: 18px; font-size: 13px; color: #5B5F66; margin: 2px 4px 8px;}
.mb-pathlegend i {display: inline-block; width: 22px; height: 5px; border-radius: 4px; margin-right: 6px; vertical-align: middle;}
.mb-img img {border-radius: 12px;}
"""

FORCE_LIGHT = """
() => {
  const u = new URL(window.location);
  if (u.searchParams.get('__theme') !== 'light') { u.searchParams.set('__theme', 'light'); window.location.replace(u); }
}
"""

LEGEND = ("<div class='mb-legend'><span><i style='background:#7AAAD6'></i>Start</span>"
          "<span><i style='background:#6CB484'></i>Goal</span><span><i style='background:#E07058'></i>Trap</span>"
          "<span><i style='background:#2B2F36'></i>Wall</span>"
          "<span><i style='background:#FFFDF9;border:1px solid #E2DDD3'></i>Open floor</span></div>")
PATH_LEGEND = ("<div class='mb-pathlegend'><span><i style='background:#F2B740'></i>Shortest safe path (A*)</span>"
               "<span><i style='background:#0F766E'></i>Agent's greedy path</span></div>")


# ----------------------------------------------------------------- app
def _img():
    return gr.Image(show_label=False, interactive=False, buttons=[], elem_classes="mb-img")


def build(local: bool | None = None) -> gr.Blocks:
    lim = load_limits(local)
    jobs = JobManager(lim)
    tuned = load_best_params()
    pre = presets(lim["allow_deep"])
    first_text = EXAMPLES[DEFAULT_EXAMPLE].read_text()
    algo_choices = [(pretty(a), a) for a in ALL_AGENTS if lim["allow_deep"] or a not in DEEP_AGENTS]

    def run_job(text, slip, preset, custom, n_seeds, env_steps, use_tuned, name):
        algos = pre[preset] if pre.get(preset) is not None else list(custom or [])
        spec, msg = spec_from_text(text, slip)
        hide = gr.update(visible=False)
        nothing = [gr.skip()] * 14
        if spec is None:
            yield [progress_html("Fix the maze first — see the message under the maze."), hide, *nothing]
            return
        errs = check_request(spec, algos, int(n_seeds), int(env_steps), lim)
        if errs:
            yield [status_html(False, "Too big for the demo", errs), hide, *nothing]
            return
        params = {a: (tuned.get(a, {}) if use_tuned else {}) for a in algos}
        try:
            job = jobs.submit(spec, algos, list(range(int(n_seeds))), int(env_steps), params)
        except RuntimeError as e:
            yield [status_html(False, str(e), []), hide, *nothing]
            return
        while job.status in ("queued", "running"):
            if job.status == "queued":
                yield [progress_html(f"Waiting in queue (position {jobs.position(job)})…", 0.0), gr.skip(), *nothing]
            else:
                el = time.time() - job.started
                yield [progress_html(f"Training… {job.done_runs} of {job.total_runs} runs done · {el:.0f}s",
                                     job.done_runs / max(1, job.total_runs)), gr.skip(), *nothing]
            time.sleep(0.6)
        if job.status == "failed":
            yield [status_html(False, "The run failed", [job.error]), hide, *nothing]
            return
        res = job.result
        secs = job.finished - job.started
        algo, seed = res.best()
        paths, policy, value, gif, seed_upd = agent_views(res, pretty(algo), seed)
        c1, c2 = curves(res)
        z, pol = downloads(res, job.id, (name or "maze").strip().replace(" ", "_") or "maze")
        labels = [pretty(a) for a in res.summary.algo]
        yield [progress_html(f"Done in {secs:.1f}s — results below.", 1.0), gr.update(visible=True),
               stats_html(res, secs), leaderboard_html(res), res, gr.update(choices=labels, value=pretty(algo)),
               seed_upd, paths, policy, value, optimum_image(res), c1, c2, gif, z, pol]

    with gr.Blocks(title="MazeBench") as demo:
        gr.HTML("<div class='mb-hero'><h1>Maze<span>Bench</span></h1><p>Drop a robot into a maze it has never seen. "
                "Watch reinforcement-learning agents learn their way out — and see how close they get to the "
                "<b>exact optimum</b> computed with the full map.</p></div>")
        res_state = gr.State(None)
        maze_name = gr.State(EXAMPLES[DEFAULT_EXAMPLE].stem)
        with gr.Row(equal_height=False):
            # ---------------- step 1: maze
            with gr.Column(scale=6, elem_classes="mb-card"):
                gr.HTML("<div class='mb-step'><i>1</i>Choose a maze</div>")
                mode = gr.Radio(MODES, value="Examples", show_label=False, container=False, elem_classes="mb-seg")
                with gr.Group(visible=True) as g_ex:
                    ex = gr.Dropdown(list(EXAMPLES), value=DEFAULT_EXAMPLE, show_label=False, container=False)
                with gr.Group(visible=False) as g_gen:
                    with gr.Row():
                        g_size = gr.Slider(5, lim["max_rows"], value=12, step=1, label="Size")
                        g_traps = gr.Slider(0, 8, value=2, step=1, label="Traps")
                    with gr.Row():
                        g_seed = gr.Number(value=3, precision=0, label="Seed", scale=2)
                        g_dice = gr.Button("🎲 Surprise me", scale=1)
                        g_btn = gr.Button("Generate", variant="primary", scale=1)
                    with gr.Accordion("More options", open=False):
                        with gr.Row():
                            g_dens = gr.Slider(0.0, 0.6, value=0.35, step=0.05, label="Wall density")
                            g_alg = gr.Radio(["backtracker", "prim"], value="backtracker", label="Carving algorithm")
                with gr.Group(visible=False) as g_draw:
                    brush = gr.Radio(list(BRUSHES), value="Wall", label="Brush — click cells on the maze to paint",
                                     elem_classes="mb-seg")
                    with gr.Row():
                        b_rows = gr.Slider(3, lim["max_rows"], value=8, step=1, label="Rows")
                        b_cols = gr.Slider(3, lim["max_cols"], value=8, step=1, label="Columns")
                        b_btn = gr.Button("Start a blank grid")
                with gr.Group(visible=False) as g_up:
                    up = gr.File(label="Drop a .txt, .json or .csv maze", file_types=[".txt", ".json", ".csv", ".maze"],
                                 height=110)
                img = gr.Image(value=canvas(first_text), show_label=False, interactive=False, buttons=[],
                               elem_classes="mb-canvas", height=440)
                gr.HTML(LEGEND)
                slip = gr.Slider(0.0, 0.5, value=0.0, step=0.05, label="Slippery floor",
                                 info="Chance that a move slides sideways instead. Value iteration still computes the exact optimum.")
                status = gr.HTML()
                with gr.Accordion("Edit as text or JSON", open=False):
                    gr.Markdown("`S` start · `G` goal · `T` trap · `#` wall · `.` floor. Paste a JSON maze to set "
                                "rewards, slip, costs or several goals.", elem_classes="mb-hint")
                    text = gr.Code(value=first_text, show_label=False, lines=12)
            # ---------------- step 2 + 3: agents and run
            with gr.Column(scale=4, elem_classes="mb-card"):
                gr.HTML("<div class='mb-step'><i>2</i>Pick the learners</div>")
                preset = gr.Radio(list(pre), value=list(pre)[0], show_label=False, container=False)
                custom = gr.CheckboxGroup(algo_choices, value=pre[list(pre)[0]], label="Agents", visible=False)
                n_seeds = gr.Slider(1, lim["max_seeds"], value=min(3, lim["max_seeds"]), step=1,
                                    label="Seeds", info="Independent training runs per agent (more = more reliable)")
                env_steps = gr.Slider(1000, lim["max_env_steps"], value=min(30000, lim["max_env_steps"]), step=1000,
                                      label="Training steps per run")
                with gr.Accordion("Advanced", open=False):
                    use_tuned = gr.Checkbox(value=bool(tuned), interactive=bool(tuned),
                                            label="Use hyper-parameters tuned on separate DEV mazes")
                    gr.Markdown(
                        f"Demo limits: mazes up to {lim['max_rows']}×{lim['max_cols']}, {lim['max_seeds']} seeds, "
                        f"{lim['max_env_steps']:,} steps per run, {lim['max_total_env_steps']:,} per job. DQN: up to "
                        f"{lim['deep_max_env_steps']:,} steps and {lim['deep_max_seeds']} seeds."
                        + (" **Local mode: limits lifted.**" if lim["local"] else ""), elem_classes="mb-hint")
                gr.HTML("<div class='mb-step' style='margin-top:10px'><i>3</i>Train and compare</div>")
                run_btn = gr.Button("Run benchmark", variant="primary", elem_classes="mb-runbtn")
                run_msg = gr.HTML(progress_html("Takes about 10–60 seconds with the defaults."))

        # ---------------- results
        with gr.Column(visible=False) as results:
            gr.HTML("<div class='mb-step' style='margin-top:18px'>Results</div>")
            stats = gr.HTML()
            with gr.Tabs():
                with gr.Tab("Leaderboard"):
                    board = gr.HTML()
                with gr.Tab("Paths & policy"):
                    with gr.Row():
                        sel_algo = gr.Dropdown([], label="Agent", scale=3)
                        sel_seed = gr.Dropdown([], label="Seed", scale=1)
                    gr.HTML(PATH_LEGEND)
                    with gr.Row():
                        with gr.Column():
                            gr.HTML("<div class='mb-cap'>Learned path vs shortest path</div>")
                            p_paths = _img()
                        with gr.Column():
                            gr.HTML("<div class='mb-cap'>Policy: the move it picks in every cell</div>")
                            p_policy = _img()
                    with gr.Row():
                        with gr.Column():
                            gr.HTML("<div class='mb-cap'>What the agent learned: value of each cell</div>")
                            p_value = _img()
                        with gr.Column():
                            gr.HTML("<div class='mb-cap'>Exact optimum (value iteration): value and best move</div>")
                            p_opt = _img()
                with gr.Tab("Learning curves"):
                    p_curve = gr.Plot(show_label=False)
                    p_regret = gr.Plot(show_label=False)
                with gr.Tab("Replay"):
                    gr.Markdown("The selected agent following its greedy policy from the start"
                                " (with slip, one sampled episode).", elem_classes="mb-hint")
                    anim = gr.Image(show_label=False, type="filepath", height=460, elem_classes="mb-img")
                with gr.Tab("Download"):
                    gr.Markdown("**Report** — markdown report, all CSVs (per seed, curves, ranked table) and figures. "
                                "**Policy** — the best agent's move in every cell, plus its Q-values.",
                                elem_classes="mb-hint")
                    with gr.Row():
                        dl_zip = gr.File(label="Report (.zip)")
                        dl_pol = gr.File(label="Best policy (.json)")

        # ---------------- events
        def switch(m):
            return [gr.update(visible=m == x) for x in MODES]

        def on_text(t, s):
            spec, msg = spec_from_text(t, s)
            slip_upd = (gr.update(value=spec.slip_prob, interactive=False, info="Set by the JSON file.")
                        if spec is not None and is_json(t) else
                        gr.update(interactive=True, info="Chance that a move slides sideways instead. Value iteration "
                                                         "still computes the exact optimum."))
            return canvas(t), msg, slip_upd

        mode.change(switch, mode, [g_ex, g_gen, g_draw, g_up])
        ex.change(load_example, ex, [text, img]).then(lambda label: EXAMPLES[label].stem, ex, maze_name)
        up.change(load_upload, up, [text, img]).then(
            lambda f: Path(f if isinstance(f, str) else f.name).stem if f else "maze", up, maze_name)
        g_btn.click(do_generate, [g_size, g_traps, g_seed, g_dens, g_alg], [text, img]).then(
            lambda n, s: f"generated_{int(n)}x{int(n)}_s{int(s)}", [g_size, g_seed], maze_name)
        g_dice.click(random_seed, None, g_seed).then(do_generate, [g_size, g_traps, g_seed, g_dens, g_alg],
                                                     [text, img])
        b_btn.click(blank, [b_rows, b_cols], [text, img]).then(lambda: "drawn", None, maze_name)
        img.select(paint, [text, brush, mode], [text, img])
        text.change(on_text, [text, slip], [img, status, slip])
        slip.change(lambda t, s: spec_from_text(t, s)[1], [text, slip], status)
        preset.change(lambda p: gr.update(visible=pre.get(p) is None), preset, custom)
        run_btn.click(run_job, [text, slip, preset, custom, n_seeds, env_steps, use_tuned, maze_name],
                      [run_msg, results, stats, board, res_state, sel_algo, sel_seed, p_paths, p_policy, p_value,
                       p_opt, p_curve, p_regret, anim, dl_zip, dl_pol], concurrency_limit=lim["max_queue"])
        sel_algo.change(lambda r, a: agent_views(r, a, None), [res_state, sel_algo],
                        [p_paths, p_policy, p_value, anim, sel_seed])
        sel_seed.input(agent_views, [res_state, sel_algo, sel_seed], [p_paths, p_policy, p_value, anim, sel_seed])
        demo.load(lambda t: spec_from_text(t, 0.0)[1], text, status)
    return demo


def launch(share: bool = False, port: int = 7860, local: bool | None = None):
    demo = build(local)
    demo.queue(max_size=load_limits(local)["max_queue"] * 4).launch(
        server_port=port, share=share, theme=THEME, css=CSS, js=FORCE_LIGHT)


if __name__ == "__main__":
    launch()
