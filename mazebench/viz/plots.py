"""Matplotlib figures: maze + path + policy arrows, value heatmap, learning curves with CIs."""
from __future__ import annotations

from typing import Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

from ..envs.model import MazeModel  # noqa: E402
from ..spec import MazeSpec  # noqa: E402

COLORS = {"#": "#2b2b2b", ".": "#ffffff", "S": "#9ecae1", "G": "#a1d99b", "T": "#fc9272"}
# Okabe-Ito: colour-blind-safe categorical palette
SERIES = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#F0E442", "#000000", "#999999"]
ARROW = {0: (0, 0.3), 1: (0, -0.3), 2: (-0.3, 0), 3: (0.3, 0)}
PRETTY = {"q_learning": "Q-learning", "sarsa": "SARSA", "expected_sarsa": "Expected SARSA",
          "double_q": "Double Q", "q_lambda": "Q(λ)", "sarsa_lambda": "SARSA(λ)", "dyna_q": "Dyna-Q",
          "dqn": "DQN", "double_dqn": "Double DQN", "optimal": "Optimal (VI)", "astar": "A*/BFS"}


def pretty(name: str) -> str:
    return PRETTY.get(name, name)


def draw_maze(ax, spec: MazeSpec, policy: Optional[np.ndarray] = None, model: Optional[MazeModel] = None,
              paths: Optional[dict] = None, title: str = "", values: Optional[np.ndarray] = None,
              cmap: str = "viridis", show_labels: bool = True):
    """paths: {label: [cells]} drawn as lines. values: per-state array drawn as a heatmap."""
    R, C = spec.shape
    model = model if model is not None else (MazeModel(spec) if (policy is not None or values is not None) else None)
    if values is not None:
        grid = model.to_grid(np.asarray(values, float))
        for (r, c) in spec.cells("G") + spec.cells("T"):
            grid[r, c] = np.nan
        im = ax.imshow(grid, cmap=cmap, extent=(0, C, 0, R), origin="upper", interpolation="nearest")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    for r in range(R):
        for c in range(C):
            ch = spec.grid[r][c]
            if values is not None and ch in ".S":
                continue
            ax.add_patch(Rectangle((c, R - 1 - r), 1, 1, fc=COLORS[ch], ec="#bbbbbb", lw=0.5))
    fs = max(5, min(11, int(120 / max(R, C))))
    if show_labels:
        for sym in "SGT":
            for (r, c) in spec.cells(sym):
                ax.text(c + 0.5, R - 0.5 - r, sym, ha="center", va="center", fontsize=fs, fontweight="bold",
                        color="#a50f15" if sym == "T" else "black")
    if policy is not None:
        for s, (r, c) in enumerate(model.cells):
            if model.terminal[s] or spec.grid[r][c] == "S":
                continue
            dx, dy = ARROW[int(policy[s])]
            ax.arrow(c + 0.5 - dx / 2, R - 0.5 - r - dy / 2, dx, dy, head_width=0.18, width=0.02,
                     fc="#08519c", ec="#08519c", length_includes_head=True)
    for i, (label, path) in enumerate((paths or {}).items()):
        if not path:
            continue
        off = (i - (len(paths) - 1) / 2) * 0.12
        xs = [p[1] + 0.5 + off for p in path]
        ys = [R - 0.5 - p[0] + off for p in path]
        ax.plot(xs, ys, color=SERIES[i % len(SERIES)], lw=2.5, alpha=0.9, marker="o", ms=2.5,
                label=f"{label} ({len(path) - 1} steps)")
    if paths:
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=2, fontsize=8, frameon=False)
    ax.set_xlim(0, C)
    ax.set_ylim(0, R)
    ax.set_aspect("equal")
    ax.axis("off")
    if title:
        ax.set_title(title, fontsize=11)
    return ax


def maze_figure(spec, size: float = 5.0, **kw):
    R, C = spec.shape
    fig, ax = plt.subplots(figsize=(size, size * R / C + 0.6))
    draw_maze(ax, spec, **kw)
    fig.tight_layout()
    return fig


def learning_curve_figure(bands: dict, metric_label: str = "Greedy-policy success probability",
                          optimum: Optional[float] = None, title: str = "", x_label: str = "Environment steps"):
    """bands: {algo: DataFrame(env_steps, mean, lo, hi)}"""
    fig, ax = plt.subplots(figsize=(7, 4))
    for i, (algo, b) in enumerate(bands.items()):
        col = SERIES[i % len(SERIES)]
        ax.step(b.env_steps, b["mean"], where="post", color=col, lw=2, label=pretty(algo))
        ax.fill_between(b.env_steps, b["lo"], b["hi"], step="post", color=col, alpha=0.15, lw=0)
    if optimum is not None:
        ax.axhline(optimum, color="black", ls="--", lw=1, label="Exact optimum")
    ax.set_xlabel(x_label)
    ax.set_ylabel(metric_label)
    ax.grid(alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=8, frameon=False, loc="best")
    if title:
        ax.set_title(title)
    fig.tight_layout()
    return fig


def save(fig, path) -> None:
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
