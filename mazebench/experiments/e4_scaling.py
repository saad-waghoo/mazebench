"""E4: scaling. Generated test mazes from 5x5 to 30x30; env steps until the greedy
policy reaches (and keeps) 95% success, per algorithm. Sizes an algorithm was not run
on (by config) are reported as "not run"."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

from ..agents import Budget, resolve_algos
from ..envs.generator import generate_maze
from ..eval.runner import run_benchmark
from ..eval.stats import summarize
from ..viz.plots import SERIES, plt, pretty, save
from .common import load_config, out_dir, resolve, save_meta, write_csv
from .e2_benchmark import algo_params


def run(config_path: str | Path = "configs/e4.yaml", results: Path | None = None, n_jobs: int | None = None,
        algos: list[str] | None = None, progress=print) -> dict:
    cfg = load_config(resolve(config_path))
    algos = resolve_algos(algos or cfg["algos"])
    d = out_dir("e4", results)
    params = algo_params(algos, cfg.get("use_tuned_params", True), results)
    n_jobs = n_jobs or max(1, (os.cpu_count() or 2) - 1)
    max_size = cfg.get("max_size_per_algo", {})
    rows = []
    for size in cfg["sizes"]:
        budget = Budget(env_steps=int(cfg["env_steps"][size]))
        run_algos = [a for a in algos if size <= max_size.get(a, 10 ** 9)]
        for k in range(cfg["mazes_per_size"]):
            spec = generate_maze(size, seed=cfg["maze_seed_base"] + 100 * size + k, **cfg["generator"])
            progress(f"E4 {spec.name}: {len(run_algos)} algos x {len(cfg['seeds'])} seeds, {budget.env_steps} steps")
            res = run_benchmark(spec, run_algos, cfg["seeds"], budget, params=params,
                                eval_every_steps=max(100, budget.env_steps // cfg.get("eval_points", 50)),
                                n_jobs=n_jobs)
            df = res.per_seed.copy()
            df.insert(0, "maze", spec.name)
            df.insert(0, "size", size)
            df["budget"] = budget.env_steps
            df["optimal_steps"] = res.optimal["steps"]
            rows.append(df)
    per_seed = pd.concat(rows, ignore_index=True)
    write_csv(per_seed, d / "per_seed.csv")
    summary = summarize_e4(per_seed, cfg, algos)
    write_csv(summary, d / "summary.csv")
    figure(summary, d / "fig_scaling.png")
    md = markdown(summary, cfg, algos)
    (d / "section.md").write_text(md + "\n\n![E4 scaling](e4/fig_scaling.png)")
    save_meta(d, cfg, params=params)
    return {"per_seed": per_seed, "summary": summary}


def summarize_e4(per_seed, cfg, algos) -> pd.DataFrame:
    out = []
    for size in cfg["sizes"]:
        for algo in algos:
            g = per_seed[(per_seed["size"] == size) & (per_seed.algo == algo)]
            row = {"size": size, "algo": algo, "runs": len(g)}
            if len(g) == 0:
                out.append(row)
                continue
            s = summarize([None if pd.isna(v) else float(v) for v in g.steps_to_95])
            f = summarize(g.success_prob.tolist())
            row.update({"reached_95": int(g.steps_to_95.notna().sum()), "steps_to_95_mean": s["mean"],
                        "steps_to_95_ci_low": s["ci_low"], "steps_to_95_ci_high": s["ci_high"],
                        "steps_to_95_median": float(np.nanmedian(g.steps_to_95.astype(float)))
                        if g.steps_to_95.notna().any() else np.nan,
                        "final_success_mean": f["mean"], "final_success_ci_low": f["ci_low"],
                        "final_success_ci_high": f["ci_high"], "budget": int(g.budget.iloc[0]),
                        "wall_time_mean": float(g.wall_time.mean())})
            out.append(row)
    return pd.DataFrame(out)


def capped_note(cfg, algos) -> str:
    """Say which agents were deliberately not run at the larger sizes (and why)."""
    by_size = {}
    for a, n in (cfg.get("max_size_per_algo") or {}).items():
        if a in algos:
            by_size.setdefault(n, []).append(pretty(a))
    return "".join(f" {' and '.join(names)} {'was' if len(names) == 1 else 'were'} only run up to {n}x{n} "
                   f"(`max_size_per_algo` in configs/e4.yaml), so larger sizes say not run." for n, names in by_size.items())


def markdown(summary, cfg, algos) -> str:
    lines = ["Env steps until the greedy policy's exact success probability is >= 0.95 at every later checkpoint. "
             f"{cfg['mazes_per_size']} generated mazes per size x {len(cfg['seeds'])} seeds. Mean [95% bootstrap CI] "
             "over the runs that reached 95%, with how many did; runs that never reached it within the budget are "
             "counted in 'reached', not in the mean." + capped_note(cfg, algos), "",
             "| Size | Budget (env steps) | " + " | ".join(pretty(a) for a in algos) + " |",
             "|---|---|" + "---|" * len(algos)]
    for size in cfg["sizes"]:
        cells = []
        sub = summary[summary["size"] == size]
        budget = int(cfg["env_steps"][size])
        for algo in algos:
            r = sub[sub.algo == algo].iloc[0]
            if r["runs"] == 0:
                cells.append("not run")
            elif r["reached_95"] == 0:
                cells.append(f"never (0/{int(r['runs'])})")
            else:
                cells.append(f"{r['steps_to_95_mean']:,.0f} [{r['steps_to_95_ci_low']:,.0f}, "
                             f"{r['steps_to_95_ci_high']:,.0f}] ({int(r['reached_95'])}/{int(r['runs'])})")
        lines.append(f"| {size}x{size} | {budget:,} | " + " | ".join(cells) + " |")
    lines += ["", "Final greedy success probability at the end of the budget (mean [95% CI]):", "",
              "| Size | " + " | ".join(pretty(a) for a in algos) + " |", "|---|" + "---|" * len(algos)]
    for size in cfg["sizes"]:
        sub = summary[summary["size"] == size]
        cells = []
        for algo in algos:
            r = sub[sub.algo == algo].iloc[0]
            cells.append("not run" if r["runs"] == 0 else
                         f"{r['final_success_mean']:.3f} [{r['final_success_ci_low']:.3f}, {r['final_success_ci_high']:.3f}]")
        lines.append(f"| {size}x{size} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def figure(summary, path):
    fig, ax = plt.subplots(figsize=(7, 4))
    for i, (algo, g) in enumerate(summary.groupby("algo", sort=False)):
        g = g[g.get("reached_95", 0) > 0] if "reached_95" in g else g.iloc[0:0]
        if g.empty:
            continue
        col = SERIES[i % len(SERIES)]
        ax.errorbar(g["size"] + (i - 3) * 0.25, g.steps_to_95_mean,
                    yerr=[g.steps_to_95_mean - g.steps_to_95_ci_low, g.steps_to_95_ci_high - g.steps_to_95_mean],
                    color=col, marker="o", ms=4, lw=1.5, capsize=2, label=pretty(algo))
    ax.set_yscale("log")
    ax.set_xlabel("Maze size (N x N)")
    ax.set_ylabel("Env steps to 95% greedy success")
    ax.set_title("E4: sample efficiency vs maze size (runs that reached 95%)")
    ax.grid(alpha=0.3, which="both")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    save(fig, path)


if __name__ == "__main__":
    run()
