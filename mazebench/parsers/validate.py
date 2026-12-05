"""Validation of a parsed MazeSpec. Collects every problem, not just the first."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ..grid import bfs_tree, path_to
from ..spec import GOAL, MAX_COLS, MAX_ROWS, START, SYMBOLS, TRAP, MazeSpec
from .errors import MazeError

MAX_LISTED = 8
MAX_EPISODE_STEPS = 100_000


@dataclass
class ValidationReport:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    info: dict = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.errors


def _fmt_cells(cells) -> str:
    cells = list(cells)
    s = ", ".join(str(c) for c in cells[:MAX_LISTED])
    return s + (f" and {len(cells) - MAX_LISTED} more" if len(cells) > MAX_LISTED else "")


def _check_structure(spec: MazeSpec, rep: ValidationReport) -> bool:
    g = spec.grid
    if not g or all(not row for row in g):
        rep.errors.append("the grid is empty")
        return False
    bad = [(r, c, ch) for r, row in enumerate(g) for c, ch in enumerate(row) if ch not in SYMBOLS]
    # cells that came from multi-character CSV/JSON tokens are wrapped in <...>
    bad_tokens = [(r, row) for r, row in enumerate(g) if "<" in row]
    if bad_tokens:
        rep.errors.append("cells must be single symbols (S G T # .); found multi-character cell(s) in row(s) "
                          + ", ".join(str(r) for r, _ in bad_tokens[:MAX_LISTED]))
        bad = [b for b in bad if b[2] not in "<>"]
    if bad:
        shown = "; ".join(f"{ch!r} at (row {r}, col {c})" for r, c, ch in bad[:MAX_LISTED])
        more = f" and {len(bad) - MAX_LISTED} more" if len(bad) > MAX_LISTED else ""
        rep.errors.append(f"unknown symbol(s): {shown}{more}. Allowed: S=start G=goal T=trap #=wall .=free")
    widths = [len(row) for row in g]
    expected = max(set(widths), key=widths.count)
    ragged = [(r, w) for r, w in enumerate(widths) if w != expected]
    if ragged:
        rep.errors.append("the grid is not rectangular: most rows have %d columns but %s"
                          % (expected, "; ".join(f"row {r} has {w}" for r, w in ragged[:MAX_LISTED])))
    rows, cols = len(g), expected
    if rows > MAX_ROWS or cols > MAX_COLS:
        rep.errors.append(f"the grid is {rows}x{cols}; the maximum size is {MAX_ROWS}x{MAX_COLS}")
    if rows * cols < 2:
        rep.errors.append("the grid needs at least 2 cells")
    starts = [(r, c) for r, row in enumerate(g) for c, ch in enumerate(row) if ch == START]
    goals = [(r, c) for r, row in enumerate(g) for c, ch in enumerate(row) if ch == GOAL]
    if not starts:
        rep.errors.append("no start cell: mark exactly one cell with 'S'")
    elif len(starts) > 1:
        rep.errors.append(f"{len(starts)} start cells found at {_fmt_cells(starts)}; exactly one 'S' is allowed")
    if not goals:
        rep.errors.append("no goal cell: mark at least one cell with 'G'")
    return not rep.errors


def _check_params(spec: MazeSpec, rep: ValidationReport) -> None:
    if not (0.0 <= spec.slip_prob < 1.0):
        rep.errors.append(f"slip_prob must be in [0, 1), got {spec.slip_prob}")
    elif spec.slip_prob > 0.5:
        rep.warnings.append(f"slip_prob={spec.slip_prob} means the intended move happens less often than a slip")
    if not (0.0 < spec.gamma < 1.0):
        rep.errors.append(f"gamma must be in (0, 1), got {spec.gamma}")
    if not (1 <= spec.max_steps <= MAX_EPISODE_STEPS):
        rep.errors.append(f"max_steps must be between 1 and {MAX_EPISODE_STEPS}, got {spec.max_steps}")
    rw = spec.rewards
    for k in ("goal", "trap", "step", "wall"):
        if not math.isfinite(getattr(rw, k)):
            rep.errors.append(f"rewards.{k} must be finite")
    if rw.goal <= 0:
        rep.warnings.append(f"rewards.goal={rw.goal} is not positive; agents have no incentive to reach the goal")
    if rw.trap >= 0:
        rep.warnings.append(f"rewards.trap={rw.trap} is not negative; traps are not penalised")
    if rw.step > 0:
        rep.warnings.append(f"rewards.step={rw.step} is positive; agents may prefer to wander until timeout")


def _check_cell_overrides(spec: MazeSpec, rep: ValidationReport) -> None:
    for key, mapping, sym in (("goal_rewards", spec.goal_rewards, GOAL), ("trap_rewards", spec.trap_rewards, TRAP)):
        for (r, c) in mapping:
            if not (0 <= r < spec.rows and 0 <= c < spec.cols) or spec.grid[r][c] != sym:
                rep.errors.append(f"{key} lists cell ({r}, {c}), which is not a '{sym}' cell")
    if spec.costs is not None:
        if spec.costs.shape != spec.shape:
            rep.errors.append(f"costs has shape {spec.costs.shape} but the grid is {spec.shape}")
            return
        enterable = np.array([[ch != "#" for ch in row] for row in spec.grid])
        vals = spec.costs[enterable]
        if not np.all(np.isfinite(vals)) or np.any(vals <= 0):
            bad = [(int(r), int(c)) for r, c in zip(*np.where(enterable & ~(np.isfinite(spec.costs) & (spec.costs > 0))))]
            rep.errors.append(f"costs must be positive and finite on every non-wall cell; bad at {_fmt_cells(bad)}")
        rep.info["note_costs"] = "per-cell costs replace rewards.step for normal moves"


def _check_reachability(spec: MazeSpec, rep: ValidationReport) -> None:
    dist, parent = bfs_tree(spec)
    goals = spec.goals
    reached = [g for g in goals if g in dist]
    rep.info["free_cells"] = sum(ch != "#" for row in spec.grid for ch in row)
    rep.info["reachable_cells"] = len(dist)
    if reached:
        best = min(reached, key=dist.get)
        rep.info["shortest_path_steps"] = dist[best]
        rep.info["nearest_goal"] = best
        unreached = [g for g in goals if g not in dist]
        if unreached:
            rep.warnings.append(f"goal(s) at {_fmt_cells(unreached)} cannot be reached from the start without "
                                "passing through a trap or wall; only the other goal(s) count")
        if spec.max_steps < dist[best]:
            rep.errors.append(f"max_steps={spec.max_steps} is shorter than the shortest route ({dist[best]} steps), "
                              "so no agent can ever reach the goal")
        return
    dist_t, parent_t = bfs_tree(spec, traps_passable=True)
    reached_t = [g for g in goals if g in dist_t]
    if reached_t:
        g = min(reached_t, key=dist_t.get)
        through = [c for c in path_to(parent_t, g) if spec.grid[c[0]][c[1]] == TRAP]
        rep.errors.append(f"the goal is only reachable through a trap: the shortest route from S {spec.start} "
                          f"to G {g} crosses trap(s) at {_fmt_cells(through)}, and traps end the episode. "
                          "Open a path around the trap(s) or move them.")
    else:
        rep.errors.append(f"no goal is reachable from the start {spec.start}: walls enclose it "
                          f"(only {len(dist_t)} cell(s) can be reached). Open a gap in the walls.")


def validate(spec: MazeSpec) -> ValidationReport:
    rep = ValidationReport()
    structure_ok = _check_structure(spec, rep)
    _check_params(spec, rep)
    if structure_ok:
        _check_cell_overrides(spec, rep)
        _check_reachability(spec, rep)
        rep.info["size"] = spec.shape
    return rep


def validate_or_raise(spec: MazeSpec) -> ValidationReport:
    rep = validate(spec)
    if not rep.ok:
        raise MazeError(rep.errors, rep.warnings)
    return rep
