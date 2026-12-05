"""MazeBench web app (Gradio).

Upload, pick, generate or draw a maze -> validate -> choose algorithms and budget ->
run as a background job with progress -> inspect the A* path, each agent's learned
path and policy arrows, value heatmaps, learning curves with CIs, the ranked table,
an animation of the greedy rollout, and download the report and the best policy.
"""
from __future__ import annotations

import json
import shutil
import tempfile
import time
from pathlib import Path

import gradio as gr
import imageio.v2 as imageio
import numpy as np
import pandas as pd

from ..agents import ALL_AGENTS, DEEP_AGENTS
from ..baselines import greedy_rollout
from ..envs import GridMazeEnv, MazeModel, render_rgb
from ..envs.generator import generate_maze
from ..eval.bench_io import save_benchmark
from ..eval.runner import curve_band
from ..experiments.common import ROOT, optimal_reference
from ..experiments.tune_dev import load_best_params
from ..parsers import MazeError, parse_maze, validate
from ..spec import MazeSpec
from ..viz.plots import learning_curve_figure, maze_figure, plt, pretty
from .jobs import JobManager, check_request, load_limits

EXAMPLES = {p.name: p for p in sorted((ROOT / "examples").glob("*.*"))}
BRUSHES = {"Wall #": "#", "Free .": ".", "Trap T": "T", "Goal G": "G", "Start S": "S"}
CELL_PX = 24
TMP = Path(tempfile.gettempdir()) / "mazebench_app"
TMP.mkdir(exist_ok=True)


# ----------------------------------------------------------------- maze helpers
def spec_from_text(text: str, slip: float):
    """Parse the editor contents (text grid or JSON). Returns (spec, report_markdown)."""
    try:
        spec = parse_maze(text)
    except MazeError as e:
        return None, "**Invalid maze**\n\n" + "\n".join(f"- {x}" for x in e.errors)
    if not text.lstrip().startswith("{"):
        spec.slip_prob = float(slip)
    rep = validate(spec)
    if not rep.ok:
        return None, "**Invalid maze**\n\n" + "\n".join(f"- {x}" for x in rep.errors)
    lines = [f"**Valid** — {spec.rows}x{spec.cols}, {len(spec.goals)} goal(s), {len(spec.traps)} trap(s), "
             f"slip_prob={spec.slip_prob}, shortest safe path **{rep.info['shortest_path_steps']} steps**."]
    lines += [f"- warning: {w}" for w in rep.warnings]
    return spec, "\n".join(lines)


def editor_image(text: str):
    rows = [r for r in text.splitlines() if r.strip() and not r.lstrip().startswith(";")]
    if not rows or text.lstrip().startswith("{"):
        try:
            return render_rgb(parse_maze(text), cell_px=CELL_PX)
        except Exception:
            return None
    w = max(len(r) for r in rows)
    grid = [r.ljust(w, ".") for r in rows]
    safe = ["".join(ch if ch in "SGT#." else "." for ch in r) for r in grid]
    return render_rgb(MazeSpec(grid=safe), cell_px=CELL_PX)


def paint(text: str, brush: str, evt: gr.SelectData):
    if text.lstrip().startswith("{"):
        gr.Warning("Click-to-draw works on text grids; switch the editor to a text grid first.")
        return text, editor_image(text)
    rows = [list(r) for r in text.splitlines() if r.strip() and not r.lstrip().startswith(";")]
    x, y = evt.index
    r, c = int(y) // CELL_PX, int(x) // CELL_PX
    if not (0 <= r < len(rows) and 0 <= c < len(rows[r])):
        return text, editor_image(text)
    sym = BRUSHES[brush]
    if sym == "S":   # exactly one start: move it
        rows = [["." if ch == "S" else ch for ch in row] for row in rows]
    rows[r][c] = sym
    new = "\n".join("".join(row) for row in rows)
    return new, editor_image(new)


def load_example(name: str):
    text = EXAMPLES[name].read_text()
    return text, editor_image(text)


def load_upload(file):
    if file is None:
        return gr.update(), gr.update()
    path = Path(file if isinstance(file, str) else file.name)
    text = path.read_text(encoding="utf-8-sig")
    if path.suffix.lower() == ".csv":
        try:
            text = parse_maze(text, "csv").text()
        except MazeError as e:
            gr.Warning("; ".join(e.errors))
    return text, editor_image(text)


def do_generate(size, seed, traps, density, algo):
    spec = generate_maze(int(size), seed=int(seed), n_traps=int(traps), wall_density=float(density), algorithm=algo)
    text = spec.text()
    return text, editor_image(text)


def blank(rows, cols):
    rows, cols = int(rows), int(cols)
    g = [["."] * cols for _ in range(rows)]
    g[0][0], g[-1][-1] = "S", "G"
    text = "\n".join("".join(r) for r in g)
    return text, editor_image(text)


# ----------------------------------------------------------------- result views
def table(res) -> pd.DataFrame:
    s = res.summary
    n = int(s["n_seeds"].max())

    def f(r, m, d=3):
        if not r.get(f"{m}_n"):
            return "n/a"
        return f"{r[f'{m}_mean']:.{d}f} [{r[f'{m}_ci_low']:.{d}f}, {r[f'{m}_ci_high']:.{d}f}]"

    return pd.DataFrame([{
        "Rank": int(r["rank"]), "Algorithm": pretty(r.algo), "Success prob.": f(r, "success_prob"),
        "Regret vs optimum": f(r, "regret"), "Path gap vs A*": f(r, "path_gap", 2), "Trap prob.": f(r, "trap_prob"),
        "Env steps to 95%": (f(r, "steps_to_95", 0) + f" ({int(r.seeds_reaching_95)}/{n})")
        if r.seeds_reaching_95 else f"never (0/{n})",
        "Wall-clock s": f"{r.wall_time_mean:.2f}"} for _, r in s.iterrows()])


def agent_views(res, algo_label, seed):
    if res is None:
        return None, None, None, None
    algo = {pretty(a): a for a in res.summary.algo}.get(algo_label, res.summary.algo.iloc[0])
    seeds = sorted(res.per_seed[res.per_seed.algo == algo].seed)
    seed = int(seed) if int(seed) in seeds else seeds[0]
    run = res.runs[(algo, seed)]
    spec = res.spec
    model = MazeModel(spec)
    path = [model.cells[s] for s in greedy_rollout(model, run["policy"])]
    f1 = maze_figure(spec, paths={"A*/BFS shortest": res.optimal["path"], f"{pretty(algo)} seed {seed}": path},
                     title="Shortest path vs learned greedy path")
    f2 = maze_figure(spec, policy=run["policy"], model=model, title=f"{pretty(algo)} greedy policy (seed {seed})")
    values = np.asarray(run["Q"]).max(axis=1) if run["Q"] is not None else None
    if values is not None:
        f3 = maze_figure(spec, model=model, values=values, title=f"{pretty(algo)}: learned max_a Q(s,a)")
    else:
        f3 = None
    gif = rollout_gif(spec, model, run["policy"], f"{algo}_{seed}")
    return f1, f2, f3, gif


def rollout_gif(spec, model, policy, tag) -> str:
    env = GridMazeEnv(spec)
    env.reset(seed=0)
    frames, trail = [], []
    s = env.model.start
    for _ in range(min(spec.max_steps, 300)):
        img = render_rgb(spec, model.cells[s], cell_px=20)
        for (r, c) in trail:
            img[r * 20 + 8:r * 20 + 12, c * 20 + 8:c * 20 + 12] = (230, 85, 13)
        frames.append(img)
        trail.append(model.cells[s])
        s, _, term, trunc, _ = env.step(int(policy[s]))
        if term or trunc:
            break
    frames.append(render_rgb(spec, model.cells[s], cell_px=20))
    out = TMP / f"rollout_{tag}_{int(time.time() * 1000)}.gif"
    imageio.mimsave(out, frames, duration=0.12, loop=0)
    return str(out)


def curves(res):
    bands = {a: curve_band(res.curves, a) for a in res.summary.algo}
    f1 = learning_curve_figure(bands, optimum=res.optimal["success_prob"],
                               title="Greedy-policy success (mean, 95% bootstrap band)")
    bands_r = {a: curve_band(res.curves, a, "regret") for a in res.summary.algo}
    f2 = learning_curve_figure(bands_r, metric_label="Regret vs VI optimum", optimum=0.0,
                               title="Regret (mean, 95% bootstrap band)")
    f2.axes[0].set_yscale("symlog", linthresh=1.0)
    return f1, f2


def optimum_fig(res):
    model = MazeModel(res.spec)
    return maze_figure(res.spec, policy=res.optimal["vi"].policy, model=model, values=res.optimal["vi"].V,
                       title="Exact optimum (value iteration): V*(s) and optimal actions")


def downloads(res, job_id):
    d = TMP / f"run_{job_id}"
    if d.exists():
        shutil.rmtree(d)
    info = save_benchmark(res, d, title=f"MazeBench — {res.spec.name}")
    (d / "README.txt").write_text("MazeBench run. section.md is the report; summary.csv the ranked table; "
                                  "best_policy.json / .npz the best greedy policy.\n")
    z = shutil.make_archive(str(TMP / f"mazebench_{res.spec.name}_{job_id}"), "zip", d)
    return z, str(d / "best_policy.json"), info["markdown"]


# ----------------------------------------------------------------- app
def build(local: bool | None = None) -> gr.Blocks:
    lim = load_limits(local)
    jobs = JobManager(lim)
    tuned = load_best_params()
    default_algos = ["q_learning", "sarsa", "expected_sarsa", "dyna_q"]
    original = EXAMPLES["original.txt"].read_text()

    def run_job(text, slip, algos, n_seeds, env_steps, use_tuned):
        spec, msg = spec_from_text(text, slip)
        empty = [None] * 12
        if spec is None:
            yield [msg, gr.update(), None, None, *empty[:10]]
            return
        errs = check_request(spec, algos, int(n_seeds), int(env_steps), lim)
        if errs:
            yield ["**Request exceeds the demo limits**\n\n" + "\n".join(f"- {e}" for e in errs), gr.update(), None,
                   None, *empty[:10]]
            return
        params = {a: (tuned.get(a, {}) if use_tuned else {}) for a in algos}
        try:
            job = jobs.submit(spec, list(algos), list(range(int(n_seeds))), int(env_steps), params)
        except RuntimeError as e:
            yield [f"**{e}**", gr.update(), None, None, *empty[:10]]
            return
        while job.status in ("queued", "running"):
            if job.status == "queued":
                txt = f"Queued (position {jobs.position(job)})…"
            else:
                el = time.time() - job.started
                txt = f"Running: {job.done_runs}/{job.total_runs} runs finished ({el:.0f}s). Last: {job.message}"
            yield [txt, gr.update(), None, None, *([gr.update()] * 10)]
            time.sleep(0.7)
        if job.status == "failed":
            yield [f"**Job failed:** {job.error}", gr.update(), None, None, *empty[:10]]
            return
        res = job.result
        algo, seed = res.best()
        f_paths, f_policy, f_value, gif = agent_views(res, pretty(algo), seed)
        c1, c2 = curves(res)
        z, pol, md = downloads(res, job.id)
        labels = [pretty(a) for a in res.summary.algo]
        done = (f"**Done** in {job.finished - job.started:.1f}s. Best: **{pretty(algo)}** (seed {seed}). "
                f"Ground truth: A* = {res.optimal['steps']} steps, VI success probability "
                f"{res.optimal['success_prob']:.4f}.")
        yield [done, gr.update(choices=labels, value=pretty(algo)), res, gr.update(value=seed),
               table(res), f_paths, f_policy, f_value, optimum_fig(res), c1, c2, gif, z, pol]

    with gr.Blocks(title="MazeBench") as demo:
        gr.Markdown("# MazeBench\nBenchmark reinforcement-learning agents on your maze against the **exact optimum**. "
                    "A*/BFS gives the shortest path when the map is known; value iteration gives the optimal policy "
                    "even with slip. RL agents learn without the map and are scored against them, never the other "
                    "way round.")
        res_state = gr.State(None)
        with gr.Row():
            with gr.Column(scale=5):
                gr.Markdown("### 1. Maze")
                with gr.Tab("Example"):
                    ex = gr.Dropdown(list(EXAMPLES), value="original.txt", label="Example maze")
                with gr.Tab("Upload"):
                    up = gr.File(label=".txt / .json / .csv", file_types=[".txt", ".json", ".csv", ".maze"])
                with gr.Tab("Generate"):
                    with gr.Row():
                        g_size = gr.Slider(5, lim["max_rows"], value=12, step=1, label="Size")
                        g_seed = gr.Number(value=3, precision=0, label="Seed")
                    with gr.Row():
                        g_traps = gr.Slider(0, 8, value=2, step=1, label="Traps")
                        g_dens = gr.Slider(0.0, 0.6, value=0.35, step=0.05, label="Wall density")
                        g_alg = gr.Radio(["backtracker", "prim"], value="backtracker", label="Algorithm")
                    g_btn = gr.Button("Generate")
                with gr.Tab("Draw"):
                    with gr.Row():
                        b_rows = gr.Slider(3, lim["max_rows"], value=8, step=1, label="Rows")
                        b_cols = gr.Slider(3, lim["max_cols"], value=8, step=1, label="Cols")
                        b_btn = gr.Button("New blank grid")
                    brush = gr.Radio(list(BRUSHES), value="Wall #", label="Brush (click cells in the picture)")
                text = gr.Code(value=original, label="Maze (S start, G goal, T trap, # wall, . free) — or JSON",
                               lines=12)
                img = gr.Image(value=editor_image(original), label="Maze preview", show_label=False,
                               interactive=False, buttons=[])
                slip = gr.Slider(0.0, 0.5, value=0.0, step=0.05, label="slip_prob (text grids; JSON sets its own)")
                vmsg = gr.Markdown()
            with gr.Column(scale=4):
                gr.Markdown("### 2. Agents and budget")
                algos = gr.CheckboxGroup([a for a in ALL_AGENTS if lim["allow_deep"] or a not in DEEP_AGENTS],
                                         value=default_algos, label="Algorithms")
                n_seeds = gr.Slider(1, lim["max_seeds"], value=min(3, lim["max_seeds"]), step=1, label="Seeds")
                env_steps = gr.Slider(1000, lim["max_env_steps"], value=min(30000, lim["max_env_steps"]), step=1000,
                                      label="Env steps per run")
                use_tuned = gr.Checkbox(value=bool(tuned), label="Use hyper-parameters tuned on DEV mazes",
                                        interactive=bool(tuned))
                gr.Markdown(f"Demo limits: up to {lim['max_rows']}x{lim['max_cols']}, {lim['max_seeds']} seeds, "
                            f"{lim['max_env_steps']:,} steps per run, {lim['max_total_env_steps']:,} per job; DQN up to "
                            f"{lim['deep_max_env_steps']:,} steps and {lim['deep_max_seeds']} seeds. "
                            + ("**Local mode: limits lifted.**" if lim["local"] else ""))
                run_btn = gr.Button("3. Run benchmark", variant="primary")
                status = gr.Markdown()
        gr.Markdown("### Results")
        rank = gr.Dataframe(label="Ranked results (mean [95% bootstrap CI] over seeds; exact metrics)", wrap=True)
        with gr.Row():
            sel_algo = gr.Dropdown([], label="Show agent")
            sel_seed = gr.Number(value=0, precision=0, label="Seed")
        with gr.Row():
            p_paths = gr.Plot(label="A* path vs learned path")
            p_policy = gr.Plot(label="Policy arrows")
        with gr.Row():
            p_value = gr.Plot(label="Learned value")
            p_opt = gr.Plot(label="Exact optimum")
        with gr.Row():
            p_curve = gr.Plot(label="Success curve")
            p_regret = gr.Plot(label="Regret curve")
        with gr.Row():
            anim = gr.Image(label="Greedy rollout animation", type="filepath")
            with gr.Column():
                dl_zip = gr.File(label="Download report + CSVs + figures (.zip)")
                dl_pol = gr.File(label="Download best policy (.json)")

        ex.change(load_example, ex, [text, img])
        up.change(load_upload, up, [text, img])
        g_btn.click(do_generate, [g_size, g_seed, g_traps, g_dens, g_alg], [text, img])
        b_btn.click(blank, [b_rows, b_cols], [text, img])
        img.select(paint, [text, brush], [text, img])
        text.change(lambda t, s: (editor_image(t), spec_from_text(t, s)[1]), [text, slip], [img, vmsg])
        slip.change(lambda t, s: spec_from_text(t, s)[1], [text, slip], vmsg)
        run_btn.click(run_job, [text, slip, algos, n_seeds, env_steps, use_tuned],
                      [status, sel_algo, res_state, sel_seed, rank, p_paths, p_policy, p_value, p_opt, p_curve,
                       p_regret, anim, dl_zip, dl_pol], concurrency_limit=lim["max_queue"])
        for comp in (sel_algo, sel_seed):
            comp.change(agent_views, [res_state, sel_algo, sel_seed], [p_paths, p_policy, p_value, anim])
        demo.load(lambda t: spec_from_text(t, 0.0)[1], text, vmsg)
    return demo


def launch(share: bool = False, port: int = 7860, local: bool | None = None):
    demo = build(local)
    demo.queue(max_size=load_limits(local)["max_queue"] * 4).launch(server_port=port, share=share)


if __name__ == "__main__":
    launch()
