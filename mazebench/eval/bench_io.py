"""Save a single-maze benchmark: CSVs, figures, best policy, and a markdown section."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..baselines import greedy_rollout
from ..envs import MazeModel
from ..spec import ACTION_NAMES
from ..viz.plots import learning_curve_figure, maze_figure, pretty, save
from .runner import BenchmarkResult, curve_band
from .stats import fmt_ci


def _cell(row, m, digits=3, show_ci=True):
    n = row.get(f"{m}_n", 0)
    if not n or pd.isna(row.get(f"{m}_mean")):
        return "n/a"
    s = {"mean": row[f"{m}_mean"], "std": row[f"{m}_std"], "ci_low": row[f"{m}_ci_low"],
         "ci_high": row[f"{m}_ci_high"], "n": n}
    if not show_ci:
        return f"{s['mean']:.{digits}f} ± {s['std']:.{digits}f}"
    return fmt_ci(s, digits)


def ranked_table(summary: pd.DataFrame, n_seeds: int, stochastic: bool) -> str:
    head = ("| Rank | Algorithm | Success prob. (greedy) | Regret vs VI optimum | "
            + ("Path gap vs A* (intended moves) | " if stochastic else "Path gap vs A* (steps) | ")
            + "Trap prob. | Env steps to 95% success | Wall-clock (s) |")
    lines = [head, "|" + "---|" * 8]
    for _, r in summary.iterrows():
        reach = int(r["seeds_reaching_95"])
        steps = _cell(r, "steps_to_95", 0) + f" ({reach}/{n_seeds} seeds reached)" if reach else f"never (0/{n_seeds})"
        lines.append(f"| {int(r['rank'])} | {pretty(r['algo'])} | {_cell(r, 'success_prob')} | {_cell(r, 'regret')} | "
                     f"{_cell(r, 'path_gap', 2)} | {_cell(r, 'trap_prob')} | {steps} | {_cell(r, 'wall_time', 2)} |")
    return "\n".join(lines)


def policy_to_json(model: MazeModel, policy: np.ndarray, Q=None) -> dict:
    out = {"actions": ACTION_NAMES, "policy": {}}
    for s, cell in enumerate(model.cells):
        if not model.terminal[s]:
            out["policy"][f"{cell[0]},{cell[1]}"] = ACTION_NAMES[int(policy[s])]
    if Q is not None:
        out["Q"] = {f"{c[0]},{c[1]}": [round(float(v), 6) for v in Q[s]] for s, c in enumerate(model.cells)}
    return out


def save_benchmark(res: BenchmarkResult, d: Path, title: str | None = None) -> dict:
    d = Path(d)
    d.mkdir(parents=True, exist_ok=True)
    spec = res.spec
    model = MazeModel(spec)
    res.per_seed.to_csv(d / "per_seed.csv", index=False, float_format="%.6g")
    res.curves.to_csv(d / "curves.csv", index=False, float_format="%.6g")
    res.summary.to_csv(d / "summary.csv", index=False, float_format="%.6g")
    (d / "maze.json").write_text(json.dumps(spec.to_dict(), indent=1))

    algo, seed = res.best()
    best = res.runs[(algo, seed)]
    np.savez_compressed(d / "best_policy.npz", policy=best["policy"], Q=best["Q"] if best["Q"] is not None else [],
                        cells=np.array(model.cells), algo=algo, seed=seed)
    (d / "best_policy.json").write_text(json.dumps({"algo": algo, "seed": seed, "params": best["params"],
                                                    **policy_to_json(model, best["policy"], best["Q"])}, indent=1))
    # figures
    best_path = [model.cells[s] for s in greedy_rollout(model, best["policy"])]
    paths = {"A*/BFS shortest": res.optimal["path"], f"{pretty(algo)} (best)": best_path}
    save(maze_figure(spec, paths=paths, title="Shortest path vs best learned greedy path"), d / "fig_paths.png")
    save(maze_figure(spec, policy=best["policy"], model=model, title=f"{pretty(algo)} greedy policy (seed {seed})"),
         d / "fig_policy.png")
    save(maze_figure(spec, policy=res.optimal["vi"].policy, model=model, values=res.optimal["vi"].V,
                     title="Exact optimum: V*(s) and optimal actions"), d / "fig_value_optimal.png")
    if best["Q"] is not None:
        save(maze_figure(spec, model=model, values=np.asarray(best["Q"]).max(axis=1),
                         title=f"{pretty(algo)}: learned max_a Q(s,a)"), d / "fig_value_learned.png")
    bands = {a: curve_band(res.curves, a) for a in res.summary.algo}
    save(learning_curve_figure(bands, optimum=res.optimal["success_prob"],
                               title="Greedy-policy success (mean, 95% bootstrap band)"), d / "fig_success_curve.png")
    bands_r = {a: curve_band(res.curves, a, "regret") for a in res.summary.algo}
    fig = learning_curve_figure(bands_r, metric_label="Regret vs VI optimum", optimum=0.0,
                                title="Regret of the greedy policy (mean, 95% bootstrap band)")
    fig.axes[0].set_yscale("symlog", linthresh=1.0)
    save(fig, d / "fig_regret_curve.png")
    md = markdown(res, title)
    (d / "section.md").write_text(md)
    return {"best_algo": algo, "best_seed": seed, "markdown": md}


def markdown(res: BenchmarkResult, title: str | None = None, fig_prefix: str = "") -> str:
    spec, opt = res.spec, res.optimal
    n_seeds = int(res.summary["n_seeds"].max())
    stochastic = spec.slip_prob > 0
    algo, seed = res.best()
    lines = []
    if title:
        lines += [f"### {title}", ""]
    lines += [f"Maze `{spec.name}`: {spec.rows}x{spec.cols}, slip_prob={spec.slip_prob}, gamma={spec.gamma}, "
              f"max_steps={spec.max_steps}, {len(spec.goals)} goal(s), {len(spec.traps)} trap(s).", "",
              f"Ground truth: shortest safe path = **{opt['steps']} steps** ({opt['path_method']}"
              + (f", cost {opt['cost']:g}" if not spec.has_unit_costs else "") + "); "
              f"value-iteration optimum: expected return {opt['return']:.3f}, "
              f"success probability {opt['success_prob']:.4f}, trap probability {opt['trap_prob']:.4f}.", "",
              f"Ranked by greedy success probability, then regret. Mean ± std [95% bootstrap CI] over {n_seeds} seeds; "
              "success, trap probability and regret are computed exactly from the maze model.", "",
              ranked_table(res.summary, n_seeds, stochastic), "",
              f"Best policy: **{pretty(algo)}**, seed {seed} (lowest regret within the top-ranked algorithm)."]
    return "\n".join(lines)
