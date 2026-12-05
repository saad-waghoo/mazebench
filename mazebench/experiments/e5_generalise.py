"""E5: generalisation to unseen mazes.

One DQN (full-grid observation) is trained on N random mazes (a random training maze
per episode) and then applied ZERO-SHOT to held-out test mazes generated from a
disjoint seed range. Each test maze is scored exactly (success probability, regret,
path length vs A*). Comparisons:
  * A*/BFS on each test maze (needs the map; the ground truth, success 1 by construction)
  * tabular agents trained FROM SCRATCH on each test maze, read at several env-step budgets
"""
from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from ..agents import Budget, make_agent
from ..baselines import evaluate_policy, greedy_rollout
from ..envs import GridMazeEnv
from ..envs.generator import generate_maze
from ..eval.runner import run_one
from ..eval.stats import fmt_ci, summarize
from ..viz.plots import SERIES, plt, pretty, save
from .common import load_config, optimal_reference, out_dir, resolve, save_meta, write_csv
from .e2_benchmark import algo_params


def mazes(cfg, base, n):
    return [generate_maze(cfg["size"], seed=base + i, **cfg["generator"]) for i in range(n)]


def score_on(agent, specs, opts, obs_shape) -> list[dict]:
    rows = []
    for spec, opt in zip(specs, opts):
        env = GridMazeEnv(spec, obs_mode="grid", obs_shape=obs_shape)
        policy, _ = agent.policy_table(env)
        ev = evaluate_policy(env.model, policy)
        path = greedy_rollout(env.model, policy)
        reached = bool(env.model.is_goal[path[-1]])
        rows.append({"maze": spec.name, "success_prob": ev.success_prob, "trap_prob": ev.trap_prob,
                     "regret": opt["return"] - ev.expected_return,
                     "path_gap": (len(path) - 1 - opt["steps"]) if reached else None})
    return rows


def train_and_test_dqn(cfg, algo, params, n_train, seed, d: Path) -> list[dict]:
    import torch
    obs_shape = (cfg["size"], cfg["size"])
    train_specs = mazes(cfg, cfg["train_seed_base"], n_train)
    test_specs = mazes(cfg, cfg["test_seed_base"], cfg["test_mazes"])
    test_opts = [optimal_reference(s) for s in test_specs]
    seen_specs = train_specs[: cfg["test_mazes"]]
    seen_opts = [optimal_reference(s) for s in seen_specs]
    envs = [GridMazeEnv(s, obs_mode="grid", obs_shape=obs_shape) for s in train_specs]
    agent = make_agent(algo, **params)
    res = agent.train(envs, Budget(env_steps=int(cfg["env_steps"])), seed=seed)
    if seed == 0:
        torch.save({"state_dict": res.extra["state_dict"], "obs_shape": (4, *obs_shape), "params": res.params,
                    "algo": algo, "n_train": n_train}, d / f"{algo}_N{n_train}_seed0.pt")
    out = []
    for split, specs, opts in (("test", test_specs, test_opts), ("train", seen_specs, seen_opts)):
        for r in score_on(agent, specs, opts, obs_shape):
            out.append({"method": algo, "n_train": n_train, "seed": seed, "split": split, "budget": 0,
                        "train_time": res.wall_time, "train_success_rate_last1000": float(res.logs["success"][-1000:].mean()),
                        **r})
    return out


def tabular_from_scratch(cfg, algo, params, spec_idx, seed) -> list[dict]:
    spec = mazes(cfg, cfg["test_seed_base"], cfg["test_mazes"])[spec_idx]
    opt = optimal_reference(spec)
    budgets = cfg["tabular_budgets"]
    out = run_one(spec, algo, params, seed, Budget(env_steps=max(budgets)), cfg["tabular_eval_every"],
                  {k: opt[k] for k in ("return", "steps", "cost")})
    curve = out["curve"].sort_values("env_steps")
    rows = []
    for b in budgets:
        before = curve[curve.env_steps <= b]
        sp = float(before.success_prob.iloc[-1]) if len(before) else 0.0
        rg = float(before.regret.iloc[-1]) if len(before) else None
        rows.append({"method": algo, "n_train": None, "seed": seed, "split": "test", "budget": b,
                     "maze": spec.name, "success_prob": sp, "regret": rg})
    return rows


def run(config_path: str | Path = "configs/e5.yaml", results: Path | None = None, n_jobs: int | None = None,
        progress=print) -> dict:
    cfg = load_config(resolve(config_path))
    d = out_dir("e5", results)
    n_jobs = n_jobs or max(1, (os.cpu_count() or 2) - 1)
    tuned = algo_params(cfg["dqn_algos"] + cfg["tabular_algos"], cfg.get("use_tuned_params", True), results)
    rows = []
    with ProcessPoolExecutor(max_workers=n_jobs) as ex:
        futs = []
        for algo in cfg["dqn_algos"]:
            params = {**tuned.get(algo, {}), **cfg.get("dqn_params", {})}
            for n in cfg["train_counts"]:
                for seed in cfg["seeds"]:
                    futs.append(ex.submit(train_and_test_dqn, cfg, algo, params, n, seed, d))
        for algo in cfg["tabular_algos"]:
            for i in range(cfg["test_mazes"]):
                for seed in cfg["seeds"]:
                    futs.append(ex.submit(tabular_from_scratch, cfg, algo, tuned.get(algo, {}), i, seed))
        for k, f in enumerate(futs):
            rows.extend(f.result())
            if progress and (k + 1) % 10 == 0:
                progress(f"E5 {k + 1}/{len(futs)} jobs done")
    per = pd.DataFrame(rows)
    write_csv(per, d / "per_maze.csv")
    summary = summarize_e5(per, cfg)
    write_csv(summary, d / "summary.csv")
    figure(summary, cfg, d / "fig_generalisation.png")
    (d / "section.md").write_text(markdown(summary, cfg) + "\n\n![E5](e5/fig_generalisation.png)")
    save_meta(d, cfg, params=tuned)
    return {"per_maze": per, "summary": summary}


def summarize_e5(per, cfg) -> pd.DataFrame:
    out = []
    keys = ["method", "n_train", "split", "budget"]
    per = per.copy()
    per["n_train"] = per["n_train"].fillna(-1)
    for k, g in per.groupby(keys, sort=False):
        by_seed = g.groupby("seed")
        succ = by_seed.success_prob.mean().tolist()                       # mean over mazes, one value per seed
        solved = by_seed.success_prob.apply(lambda s: float((s >= 0.95).mean())).tolist()
        regret = by_seed.regret.mean().tolist()
        gap = by_seed.path_gap.mean().tolist() if "path_gap" in g else []
        row = dict(zip(keys, k))
        for name, vals in (("success", succ), ("solved_frac", solved), ("regret", regret), ("path_gap", gap)):
            s = summarize([None if pd.isna(v) else v for v in vals])
            row.update({f"{name}_{m}": s[m] for m in ("mean", "std", "ci_low", "ci_high", "n")})
        row["n_mazes"] = int(g.maze.nunique())
        out.append(row)
    return pd.DataFrame(out)


def _c(r, m, digits=3):
    if not r.get(f"{m}_n"):
        return "n/a"
    return fmt_ci({k: r[f"{m}_{k}"] for k in ("mean", "std", "ci_low", "ci_high", "n")}, digits)


def markdown(summary, cfg) -> str:
    n_test = cfg["test_mazes"]
    lines = [f"{cfg['size']}x{cfg['size']} mazes (wall density {cfg['generator']['wall_density']}, "
             f"{cfg['generator']['n_traps']} traps). Test set: {n_test} unseen mazes (generator seeds "
             f"{cfg['test_seed_base']}-{cfg['test_seed_base'] + n_test - 1}); training mazes come from a disjoint "
             f"range starting at {cfg['train_seed_base']}. Each DQN: {cfg['env_steps']:,} env steps in total, "
             f"{len(cfg['seeds'])} seeds. Per seed, metrics are averaged over test mazes; table shows mean ± std "
             "[95% bootstrap CI] over seeds. *Solved* = fraction of mazes with exact success probability >= 0.95.", "",
             "| Method | Env steps on each test maze | Success prob. | Mazes solved | Path gap vs A* (solved) | Regret |",
             "|---|---|---|---|---|---|",
             f"| A*/BFS (needs the full map) | 0 (planning) | 1.000 | 1.000 ({n_test}/{n_test}) | 0 | — |"]
    test = summary[summary.split == "test"]
    for _, r in test[test.n_train >= 0].iterrows():
        lines.append(f"| {pretty(r.method)} trained on N={int(r.n_train)} mazes (zero-shot) | 0 | "
                     f"{_c(r, 'success')} | {_c(r, 'solved_frac')} | {_c(r, 'path_gap', 2)} | {_c(r, 'regret', 2)} |")
    for _, r in test[test.n_train < 0].iterrows():
        lines.append(f"| {pretty(r.method)} from scratch on each test maze | {int(r.budget):,} | {_c(r, 'success')} | "
                     f"{_c(r, 'solved_frac')} | n/a | {_c(r, 'regret', 2)} |")
    tr = summary[summary.split == "train"]
    if len(tr):
        lines += ["", "Generalisation gap (DQN, same metric on up to "
                  f"{n_test} of its own training mazes vs the unseen test mazes):", "",
                  "| Method | N training mazes | Success on training mazes | Success on unseen mazes |", "|---|---|---|---|"]
        for _, r in tr.iterrows():
            t = test[(test.method == r.method) & (test.n_train == r.n_train)].iloc[0]
            lines.append(f"| {pretty(r.method)} | {int(r.n_train)} | {_c(r, 'success')} | {_c(t, 'success')} |")
    return "\n".join(lines)


def figure(summary, cfg, path):
    test = summary[summary.split == "test"]
    fig, ax = plt.subplots(figsize=(7, 4))
    for i, (m, g) in enumerate(test[test.n_train < 0].groupby("method", sort=False)):
        ax.errorbar(g.budget, g.success_mean, yerr=[g.success_mean - g.success_ci_low, g.success_ci_high - g.success_mean],
                    marker="o", color=SERIES[i + 2], capsize=3, label=f"{pretty(m)} from scratch (per maze)")
    for i, (_, r) in enumerate(test[test.n_train >= 0].iterrows()):
        ax.axhspan(r.success_ci_low, r.success_ci_high, color=SERIES[i % 2], alpha=0.08 + 0.05 * i)
        ax.axhline(r.success_mean, color=SERIES[i % 2], ls=["-", "--", ":", "-."][i % 4], lw=1.5,
                   label=f"{pretty(r.method)}, N={int(r.n_train)} (zero-shot)")
    ax.axhline(1.0, color="black", lw=1, label="A* (needs map)")
    ax.set_xscale("symlog", linthresh=1000)
    ax.set_xlabel("Env steps spent on each unseen test maze")
    ax.set_ylabel("Exact success probability (mean over test mazes)")
    ax.set_ylim(-0.02, 1.05)
    ax.set_title("E5: one DQN on unseen mazes vs per-maze retraining")
    ax.grid(alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=7, frameon=False, loc="lower right")
    fig.tight_layout()
    save(fig, path)


if __name__ == "__main__":
    run()
