"""E3: stochasticity sweep. slip_prob in {0, 0.1, 0.2, 0.3}.

Question: do on-policy methods (SARSA, Expected SARSA) learn policies that stay
further from traps than Q-learning, and how does each compare with the exact optimal
policy (value iteration on the true slippery MDP)?

Two exploration settings:
  tuned     tuned hyper-parameters (epsilon decays towards 0.01)
  const_eps constant epsilon = 0.1, the textbook cliff-walking setting

For every learned greedy policy (and the optimal one) we report exact success / trap
probabilities, regret, and visitation-weighted distance to the nearest trap. For
const_eps we also report the exact trap probability of the epsilon-greedy BEHAVIOUR
policy (what the agent experiences while learning).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from ..agents import Budget
from ..baselines import evaluate_policy
from ..envs import MazeModel
from ..eval.metrics import policy_metrics, trap_distance_grid, visitation
from ..eval.runner import run_benchmark
from ..eval.stats import summarize
from ..parsers import load_maze_string
from ..viz.plots import draw_maze, plt, pretty, save
from .common import load_config, optimal_reference, out_dir, resolve, save_meta, write_csv
from .e2_benchmark import maze_from_entry
from .tune_dev import load_best_params

CONST_EPS = dict(eps_start=0.1, eps_min=0.1, eps_decay=1.0, eps_schedule="exp")


def eps_greedy(policy: np.ndarray, eps: float) -> np.ndarray:
    pi = np.full((len(policy), 4), eps / 4)
    pi[np.arange(len(policy)), policy] += 1 - eps
    return pi


def with_slip(spec, p):
    d = spec.to_dict()
    d["slip_prob"] = p
    return load_maze_string(json.dumps(d))


def run(config_path: str | Path = "configs/e3.yaml", results: Path | None = None, n_jobs: int | None = None,
        progress=print) -> dict:
    cfg = load_config(resolve(config_path))
    d = out_dir("e3", results)
    tuned = load_best_params(results) if cfg.get("use_tuned_params", True) else {}
    n_jobs = n_jobs or max(1, (os.cpu_count() or 2) - 1)
    rows, vis_rows = [], []
    for entry in cfg["mazes"]:
        base = maze_from_entry(entry)
        for p in cfg["slips"]:
            spec = with_slip(base, p)
            model = MazeModel(spec)
            opt = optimal_reference(spec, model)
            dist = trap_distance_grid(model)
            om = policy_metrics(model, opt["vi"].policy, opt)
            rows.append({"maze": base.name, "slip": p, "setting": "exact", "algo": "optimal", "seed": -1, **om,
                         "behaviour_trap_prob": None})
            vis_rows.append({"maze": base.name, "slip": p, "setting": "exact", "algo": "optimal",
                             "visits": visitation(model, opt["vi"].policy).tolist()})
            for setting in cfg["settings"]:
                params = {a: ({**tuned.get(a, {}), **CONST_EPS} if setting == "const_eps" else tuned.get(a, {}))
                          for a in cfg["algos"]}
                budget = Budget(env_steps=int(entry["env_steps"]))
                progress(f"E3 {base.name} slip={p} {setting}")
                res = run_benchmark(spec, cfg["algos"], cfg["seeds"], budget, params=params,
                                    eval_every_steps=max(100, budget.env_steps // 20), n_jobs=n_jobs, optimal=opt)
                for (algo, seed), out in res.runs.items():
                    row = {"maze": base.name, "slip": p, "setting": setting, **out["row"]}
                    row["behaviour_trap_prob"] = (evaluate_policy(model, eps_greedy(out["policy"], 0.1)).trap_prob
                                                  if setting == "const_eps" else None)
                    rows.append(row)
                for algo in cfg["algos"]:
                    v = np.mean([visitation(model, res.runs[(algo, s)]["policy"]) for s in cfg["seeds"]], axis=0)
                    vis_rows.append({"maze": base.name, "slip": p, "setting": setting, "algo": algo, "visits": v.tolist()})
    per_seed = pd.DataFrame(rows)
    write_csv(per_seed, d / "per_seed.csv")
    (d / "visitation.json").write_text(json.dumps(vis_rows))
    summary = summarize_e3(per_seed)
    write_csv(summary, d / "summary.csv")
    figs = make_figures(cfg, vis_rows, d)
    md = markdown(summary, cfg, figs)
    (d / "section.md").write_text(md)
    save_meta(d, cfg, params=tuned)
    return {"per_seed": per_seed, "summary": summary}


METRICS = ("success_prob", "trap_prob", "regret", "mean_trap_distance", "trap_adjacent_visits", "behaviour_trap_prob")


def summarize_e3(per_seed: pd.DataFrame) -> pd.DataFrame:
    out = []
    for keys, g in per_seed.groupby(["maze", "slip", "setting", "algo"], sort=False):
        row = dict(zip(["maze", "slip", "setting", "algo"], keys))
        row["n_seeds"] = len(g)
        for m in METRICS:
            vals = [None if pd.isna(v) else float(v) for v in g[m]]
            s = summarize(vals)
            row.update({f"{m}_mean": s["mean"], f"{m}_ci_low": s["ci_low"], f"{m}_ci_high": s["ci_high"],
                        f"{m}_n": s["n"]})
        out.append(row)
    return pd.DataFrame(out)


def make_figures(cfg, vis_rows, d: Path) -> list[str]:
    files = []
    df = pd.DataFrame(vis_rows)
    for entry in cfg["mazes"]:
        base = maze_from_entry(entry)
        for setting in cfg["settings"]:
            algos = ["optimal"] + list(cfg["algos"])
            fig, axes = plt.subplots(len(cfg["slips"]), len(algos),
                                     figsize=(2.6 * len(algos), 2.6 * len(cfg["slips"]) * base.rows / base.cols + 0.6))
            axes = np.atleast_2d(axes)
            vmax = 0
            for i, p in enumerate(cfg["slips"]):
                spec = with_slip(base, p)
                model = MazeModel(spec)
                for j, algo in enumerate(algos):
                    sel = df[(df.maze == base.name) & (df.slip == p) & (df.algo == algo)
                             & (df.setting == ("exact" if algo == "optimal" else setting))]
                    v = np.array(sel.iloc[0]["visits"])
                    vmax = max(vmax, v.max())
                    draw_maze(axes[i, j], spec, model=model, values=np.log10(1 + v), cmap="magma_r", show_labels=False,
                              title=(f"{pretty(algo)}" if i == 0 else "") )
                    if j == 0:
                        axes[i, j].text(-0.5, base.rows / 2, f"slip={p}", rotation=90, va="center", ha="right")
            fig.suptitle(f"{base.name} — expected visits per episode, log10(1+visits) ({setting})", fontsize=11)
            fig.tight_layout()
            name = f"fig_visits_{base.name}_{setting}.png"
            save(fig, d / name)
            files.append(name)
    return files


def _fmt(r, m, digits=3):
    if not r.get(f"{m}_n"):
        return "n/a"
    return f"{r[f'{m}_mean']:.{digits}f} [{r[f'{m}_ci_low']:.{digits}f}, {r[f'{m}_ci_high']:.{digits}f}]"


def markdown(summary: pd.DataFrame, cfg, figs) -> str:
    lines = ["Exact metrics of each learned greedy policy on the true slippery MDP; mean [95% bootstrap CI] over "
             f"{len(cfg['seeds'])} seeds. *Trap distance* = visitation-weighted mean Manhattan distance to the "
             "nearest trap (higher = keeps further from traps). *Behaviour trap prob.* = exact trap probability of "
             "the epsilon-greedy (eps=0.1) behaviour policy, only for the constant-epsilon setting.", ""]
    for maze in summary.maze.unique():
        for setting in cfg["settings"]:
            lines += [f"#### {maze} — {'tuned, decaying epsilon' if setting == 'tuned' else 'constant epsilon = 0.1'}",
                      "", "| slip | Policy | Success prob. | Trap prob. | Regret | Trap distance | Behaviour trap prob. |",
                      "|---|---|---|---|---|---|---|"]
            sub = summary[(summary.maze == maze) & (summary.setting.isin(["exact", setting]))]
            for p in cfg["slips"]:
                for _, r in sub[sub.slip == p].iterrows():
                    lines.append(f"| {p} | {pretty(r.algo)} | {_fmt(r, 'success_prob')} | {_fmt(r, 'trap_prob')} | "
                                 f"{_fmt(r, 'regret')} | {_fmt(r, 'mean_trap_distance', 2)} | "
                                 f"{_fmt(r, 'behaviour_trap_prob')} |")
            lines.append("")
    lines += [f"![visits](e3/{f})" for f in figs]
    return "\n".join(lines)


if __name__ == "__main__":
    run()
