"""E1: reproduce the original lab project's results on its 10x10 maze.

Uses the original hyper-parameters and the original metric definitions, and puts
every reproduced number next to the number printed in the report.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..agents import Budget, make_agent
from ..baselines import greedy_rollout
from ..envs import GridMazeEnv
from ..eval.metrics import convergence_episode_original, policy_metrics
from ..eval.stats import fmt_ci, summarize
from ..parsers import load_maze
from .common import load_config, optimal_reference, out_dir, resolve, save_meta, write_csv

LABEL = {"q_learning": "Q-learning", "sarsa": "SARSA"}


def run(config_path: str | Path = "configs/e1.yaml", results: Path | None = None, progress=print) -> dict:
    cfg = load_config(resolve(config_path))
    spec = load_maze(resolve(cfg["maze"]))
    d = out_dir("e1", results)
    env = GridMazeEnv(spec)
    model = env.model
    opt = optimal_reference(spec, model)
    rows, runs = [], {}
    for algo in cfg["algos"]:
        for seed in cfg["seeds"]:
            res = make_agent(algo, **cfg["params"]).train(env, Budget(episodes=cfg["episodes"]), seed=seed)
            runs[(algo, seed)] = res
            lg = res.logs
            path = greedy_rollout(model, res.policy)
            reached = bool(model.is_goal[path[-1]])
            pm = policy_metrics(model, res.policy, opt)
            rows.append({
                "algo": algo, "seed": seed,
                "first100_reward": lg["reward"][:100].mean(), "last100_reward": lg["reward"][-100:].mean(),
                "first100_success_pct": 100 * lg["success"][:100].mean(),
                "last100_success_pct": 100 * lg["success"][-100:].mean(),
                "first100_steps": lg["steps"][:100].mean(), "last100_steps": lg["steps"][-100:].mean(),
                "converge_episode": convergence_episode_original(lg["success"]),
                "best_episode_reward": lg["reward"].max(), "final_epsilon": lg["epsilon"][-1],
                "greedy_reaches_goal": reached, "greedy_steps": len(path) - 1 if reached else None,
                "greedy_optimal": reached and len(path) - 1 == opt["steps"],
                "exact_return": pm["expected_return"], "regret": pm["regret"],
                "train_seconds": res.wall_time,
            })
            progress(f"E1 {algo} seed {seed}: last100 reward {rows[-1]['last100_reward']:.2f}, "
                     f"converged at {rows[-1]['converge_episode']}")
    per_seed = pd.DataFrame(rows)
    write_csv(per_seed, d / "per_seed.csv")
    # learning curves for plotting
    curves = []
    for (algo, seed), res in runs.items():
        curves.append(pd.DataFrame({"algo": algo, "seed": seed, "episode": np.arange(1, cfg["episodes"] + 1),
                                    **{k: res.logs[k] for k in ("reward", "steps", "success", "epsilon")}}))
    write_csv(pd.concat(curves), d / "curves.csv")

    comp = compare_with_report(per_seed, cfg["reported"], opt["steps"])
    write_csv(comp, d / "comparison.csv")
    summary = []
    for algo in cfg["algos"]:
        sub = per_seed[per_seed.algo == algo]
        for m in ("last100_reward", "last100_success_pct", "converge_episode", "regret", "train_seconds"):
            summary.append({"algo": algo, "metric": m, **summarize(sub[m].tolist())})
    write_csv(pd.DataFrame(summary), d / "summary.csv")
    save_meta(d, cfg, optimal_steps=opt["steps"], optimal_return=opt["return"])
    out = {"per_seed": per_seed, "comparison": comp, "summary": pd.DataFrame(summary), "optimal": opt,
           "runs": runs, "spec": spec}
    figure(runs, cfg, d / "fig_reward_compare.png")
    (d / "section.md").write_text(markdown(out) + "\n\n![E1 reward curves](e1/fig_reward_compare.png)")
    return out


def figure(runs, cfg, path):
    """Original report's Figure 8, with a 95% bootstrap band across seeds added."""
    from ..eval.metrics import moving_average
    from ..viz.plots import SERIES, plt, save
    fig, ax = plt.subplots(figsize=(7, 3.8))
    rng = np.random.default_rng(0)
    for i, algo in enumerate(cfg["algos"]):
        mat = np.array([moving_average(runs[(algo, s)].logs["reward"], 25) for s in cfg["seeds"]])
        boots = mat[rng.integers(0, len(mat), (2000, len(mat)))].mean(axis=1)
        x = np.arange(25, cfg["episodes"] + 1)
        ax.plot(x, mat.mean(0), color=SERIES[i], lw=2, label=f"{LABEL[algo]} (mean of {len(mat)} seeds)")
        ax.fill_between(x, *np.quantile(boots, [0.025, 0.975], axis=0), color=SERIES[i], alpha=0.2, lw=0)
    ax.set_xlabel("Episode")
    ax.set_ylabel("Reward (moving avg 25)")
    ax.set_title("E1: Q-learning vs SARSA, 95% bootstrap band")
    ax.grid(alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="lower right", frameon=False)
    save(fig, path)


def compare_with_report(per_seed: pd.DataFrame, rep: dict, optimal_steps: int) -> pd.DataFrame:
    rows = []

    def add(metric, algo, reported, reproduced, digits):
        """Match = the reproduced value rounds to the reported one (within half a unit of the
        report's last digit). If plain formatting would differ only because of the rounding
        convention (e.g. 22.25 -> '22.2' vs the report's '22.3'), show one more digit."""
        if isinstance(reported, (int, float)):
            r_str = f"{reported:.{digits}f}"
            match = abs(float(reproduced) - float(reported)) <= 0.5 * 10 ** -digits + 1e-9
            p_str = f"{float(reproduced):.{digits}f}"
            if match and p_str != r_str:
                p_str = f"{float(reproduced):.{digits + 1}f} (rounds to {r_str})"
        else:
            r_str, p_str = str(reported), str(reproduced)
            match = r_str == p_str
        rows.append({"metric": metric, "algo": algo, "reported": r_str, "reproduced": p_str, "match": match})

    add("BFS optimal path length (steps)", "-", rep["optimal_steps"], optimal_steps, 0)
    s0 = per_seed[(per_seed.algo == "q_learning") & (per_seed.seed == 0)].iloc[0]
    r0 = rep["seed0_q_learning"]
    for key, digits in [("first100_reward", 1), ("last100_reward", 1), ("first100_success_pct", 1),
                        ("last100_success_pct", 1), ("first100_steps", 1), ("last100_steps", 1),
                        ("converge_episode", 0), ("greedy_steps", 0)]:
        add(f"seed 0: {key}", "q_learning", r0[key], float(s0[key]), digits)
    for algo in ("q_learning", "sarsa"):
        sub = per_seed[per_seed.algo == algo]
        r = rep[algo]
        conv = sub["converge_episode"].astype(float)
        add("last-100 reward, mean over seeds", algo, r["last100_reward_mean"], sub.last100_reward.mean(), 1)
        add("last-100 reward, std over seeds", algo, r["last100_reward_std"], sub.last100_reward.std(ddof=0), 2)
        add("last-100 success %, mean", algo, r["last100_success_pct"], sub.last100_success_pct.mean(), 1)
        add("episodes to converge, mean", algo, r["converge_mean"], conv.mean(), 0)
        add("episodes to converge, min", algo, r["converge_min"], conv.min(), 0)
        add("episodes to converge, max", algo, r["converge_max"], conv.max(), 0)
        add("episodes to converge, per seed", algo, str(r["converge_per_seed"]),
            str([int(v) for v in conv]), 0)
        add("seeds whose greedy policy reaches goal", algo, r["greedy_reaches_goal"],
            int(sub.greedy_reaches_goal.sum()), 0)
        add("seeds whose greedy path is optimal", algo, r["greedy_optimal"], int(sub.greedy_optimal.sum()), 0)
    return pd.DataFrame(rows)


def markdown(result: dict) -> str:
    comp = result["comparison"]
    n_match = int(comp.match.sum())
    lines = [f"{n_match} of {len(comp)} numbers printed in the original report are reproduced "
             "(to the report's precision).", "",
             "| Metric | Algorithm | Reported | Reproduced | Match |", "|---|---|---|---|---|"]
    for _, r in comp.iterrows():
        lines.append(f"| {r.metric} | {LABEL.get(r.algo, r.algo)} | {r.reported} | {r.reproduced} | "
                     f"{'yes' if r.match else '**no**'} |")
    s = result["summary"]
    lines += ["", "Extra MazeBench metrics on the same runs (mean ± std [95% bootstrap CI] over 10 seeds):", "",
              "| Algorithm | Regret vs value-iteration optimum | Training time (s) |", "|---|---|---|"]
    for algo in s.algo.unique():
        g = s[s.algo == algo].set_index("metric")
        lines.append(f"| {LABEL.get(algo, algo)} | {fmt_ci(g.loc['regret'].to_dict(), 3)} | "
                     f"{fmt_ci(g.loc['train_seconds'].to_dict(), 2)} |")
    return "\n".join(lines)
