"""Crisp maze graphics for the web app (Pillow): the editable canvas, learned/optimal
paths, policy arrows, value heatmaps and rollout animation frames, all in one style."""
from __future__ import annotations

from functools import lru_cache
from typing import Optional

import numpy as np
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image, ImageDraw, ImageFont

# palette (shared with the CSS in app.py)
PAPER = (246, 244, 239)
CELL_FREE = (255, 253, 249)
WALL = (43, 47, 54)
GRIDLINE = (226, 221, 211)
START = (120, 170, 214)
GOAL = (108, 180, 132)
TRAP = (224, 112, 88)
INK = (31, 35, 40)
MUTED = (120, 116, 108)
ACCENT = (15, 118, 110)        # agent path / marker (teal)
OPTIMAL = (242, 183, 64)       # A* path (amber)
VALUE_CMAP = LinearSegmentedColormap.from_list("mb", ["#FBF3E4", "#BFE1D2", "#5FAFA0", "#0F5C55"])

GAP = 2


@lru_cache(maxsize=8)
def _font(size: int, bold: bool = True):
    path = font_manager.findfont(font_manager.FontProperties(family="DejaVu Sans",
                                                             weight="bold" if bold else "normal"))
    return ImageFont.truetype(path, size)


def cell_size(rows: int, cols: int, target: int = 560) -> int:
    return int(max(14, min(44, target // max(rows, cols))))


def cell_at(x: float, y: float, cell: int) -> tuple[int, int]:
    """Grid cell under image pixel (x, y)."""
    return int(y) // cell, int(x) // cell


def _center(rc, cell):
    return (rc[1] * cell + cell / 2, rc[0] * cell + cell / 2)


def draw(grid: list[str], cell: Optional[int] = None, *, values=None, model=None, policy=None,
         paths: Optional[list[tuple[list, tuple]]] = None, agent=None, trail=None, legend: bool = True) -> np.ndarray:
    """grid: list of row strings (S G T # .). values/policy are per-state arrays (needs model).
    paths: [(cells, rgb), ...] drawn in order (later on top)."""
    rows, cols = len(grid), max(len(r) for r in grid)
    cell = cell or cell_size(rows, cols)
    vgrid = None
    if values is not None:
        vals = np.asarray(values, float)
        live = ~model.terminal
        lo, hi = (float(vals[live].min()), float(vals[live].max())) if live.any() else (0.0, 1.0)
        span = hi - lo if hi > lo else 1.0
        vgrid = {model.cells[s]: VALUE_CMAP((vals[s] - lo) / span) for s in range(model.n_states) if live[s]}
    strip = 34 if (vgrid is not None and legend) else 0
    img = Image.new("RGB", (cols * cell, rows * cell + strip), PAPER)
    d = ImageDraw.Draw(img)
    rad = max(2, cell // 6)
    for r in range(rows):
        for c in range(cols):
            ch = grid[r][c] if c < len(grid[r]) else "."
            box = (c * cell + GAP // 2, r * cell + GAP // 2, (c + 1) * cell - GAP // 2 - 1, (r + 1) * cell - GAP // 2 - 1)
            if ch == "#":
                d.rounded_rectangle(box, rad, fill=WALL)
                continue
            fill = {"S": START, "G": GOAL, "T": TRAP}.get(ch, CELL_FREE)
            if ch in ".S" and vgrid is not None and (r, c) in vgrid and ch == ".":
                fill = tuple(int(255 * v) for v in vgrid[(r, c)][:3])
            d.rounded_rectangle(box, rad, fill=fill, outline=GRIDLINE if fill == CELL_FREE else None)
            if ch in "SGT" and cell >= 16:
                glyph = {"S": "S", "G": "G", "T": "×"}[ch]
                f = _font(int(cell * (0.62 if ch == "T" else 0.5)))
                cx, cy = _center((r, c), cell)
                d.text((cx, cy), glyph, font=f, fill=(255, 255, 255), anchor="mm")
    if trail:
        for rc in trail:
            cx, cy = _center(rc, cell)
            rr = max(2, cell // 9)
            d.ellipse((cx - rr, cy - rr, cx + rr, cy + rr), fill=(140, 196, 188))
    if policy is not None:
        arrow = {0: (0, -1), 1: (0, 1), 2: (-1, 0), 3: (1, 0)}
        for s, rc in enumerate(model.cells):
            if model.terminal[s] or grid[rc[0]][rc[1]] == "S":
                continue
            dx, dy = arrow[int(policy[s])]
            cx, cy = _center(rc, cell)
            L, W = cell * 0.26, cell * 0.17
            tip = (cx + dx * L, cy + dy * L)
            base = (cx - dx * L * 0.55, cy - dy * L * 0.55)
            left = (base[0] - dy * W, base[1] + dx * W)
            right = (base[0] + dy * W, base[1] - dx * W)
            d.polygon([tip, left, right], fill=(70, 76, 86) if vgrid is None else INK)
    for cells, color in paths or []:
        if len(cells) < 2:
            continue
        pts = [_center(rc, cell) for rc in cells]
        w = max(3, cell // 5) if color == OPTIMAL else max(2, cell // 8)
        d.line(pts, fill=color, width=w, joint="curve")
        for p in (pts[0], pts[-1]):
            d.ellipse((p[0] - w * 0.6, p[1] - w * 0.6, p[0] + w * 0.6, p[1] + w * 0.6), fill=color)
    if agent is not None:
        cx, cy = _center(agent, cell)
        rr = cell * 0.3
        d.ellipse((cx - rr, cy - rr, cx + rr, cy + rr), fill=ACCENT, outline=(255, 255, 255), width=max(1, cell // 14))
    if strip:
        y0 = rows * cell + 10
        x0, x1 = 8, max(60, min(cols * cell - 8, 260))
        for i in range(x1 - x0):
            col = tuple(int(255 * v) for v in VALUE_CMAP(i / max(1, x1 - x0 - 1))[:3])
            d.line([(x0 + i, y0), (x0 + i, y0 + 10)], fill=col)
        f = _font(11, bold=False)
        d.text((x0, y0 + 13), f"{lo:.1f}", font=f, fill=MUTED)
        d.text((x1, y0 + 13), f"{hi:.1f}", font=f, fill=MUTED, anchor="ra")
        d.text(((x0 + x1) / 2, y0 + 13), "value", font=f, fill=MUTED, anchor="ma")
    return np.asarray(img)
