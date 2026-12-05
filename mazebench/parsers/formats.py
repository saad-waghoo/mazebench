"""Parsers for the three supported maze formats.

Parsers are deliberately lenient about *content* (unknown symbols, ragged rows,
missing start...): they only turn bytes into a MazeSpec. All content problems are
collected and reported together by `validate.validate`.

TEXT  one row per line, symbols S G T # . ; symbols may optionally be separated
      by spaces. Blank lines and lines starting with ';' are ignored.
CSV   one row per line, one symbol per cell; '0' is accepted for '.' and '1' for '#'.
JSON  {"grid": [...], "rewards": {...}, "slip_prob": p, "max_steps": n, "gamma": g,
       "goal_rewards": [{"cell": [r, c], "reward": x}], "trap_rewards": [...],
       "costs": [[...]], "name": "..."}
      `grid` is a list of row strings, a list of lists of symbols, or one string
      with newlines. Only `grid` is required.
"""
from __future__ import annotations

import csv
import io
import json
import math
from pathlib import Path
from typing import Optional

import numpy as np

from ..spec import MazeSpec, Rewards
from .errors import MazeError

JSON_KEYS = {"name", "grid", "rewards", "slip_prob", "max_steps", "gamma",
             "goal_rewards", "trap_rewards", "costs"}
REWARD_KEYS = {"goal", "trap", "step", "wall"}
CSV_ALIASES = {"0": ".", "1": "#"}


def parse_text(content: str, name: str = "maze") -> MazeSpec:
    rows = []
    for raw in content.splitlines():
        line = raw.rstrip()
        if not line.strip() or line.lstrip().startswith(";"):
            continue
        tokens = line.split()
        if len(tokens) > 1 and all(len(t) == 1 for t in tokens):
            line = "".join(tokens)          # "S . # ." style
        else:
            line = line.strip()
        rows.append(line)
    if not rows:
        raise MazeError(["the file contains no maze rows"])
    return MazeSpec(grid=rows, name=name)


def parse_csv(content: str, name: str = "maze") -> MazeSpec:
    rows = []
    for rec in csv.reader(io.StringIO(content)):
        cells = [c.strip() for c in rec]
        while cells and cells[-1] == "":
            cells.pop()                      # tolerate trailing commas
        if not cells:
            continue
        rows.append("".join(CSV_ALIASES.get(c, c if len(c) == 1 else f"<{c}>") for c in cells))
    if not rows:
        raise MazeError(["the CSV file contains no maze rows"])
    return MazeSpec(grid=rows, name=name)


def _num(value, what: str, errors: list[str]) -> Optional[float]:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        errors.append(f"{what} must be a finite number, got {value!r}")
        return None
    return float(value)


def _cell_rewards(items, key: str, errors: list[str]) -> dict:
    out = {}
    if not isinstance(items, list):
        errors.append(f"'{key}' must be a list of {{\"cell\": [row, col], \"reward\": x}} objects")
        return out
    for i, it in enumerate(items):
        if not (isinstance(it, dict) and isinstance(it.get("cell"), list) and len(it["cell"]) == 2
                and all(isinstance(v, int) and not isinstance(v, bool) for v in it["cell"])):
            errors.append(f"'{key}'[{i}] must look like {{\"cell\": [row, col], \"reward\": x}}")
            continue
        r = _num(it.get("reward"), f"'{key}'[{i}].reward", errors)
        if r is not None:
            out[tuple(it["cell"])] = r
    return out


def parse_json(content: str, name: str = "maze") -> MazeSpec:
    try:
        data = json.loads(content)
    except json.JSONDecodeError as e:
        raise MazeError([f"not valid JSON: {e.msg} (line {e.lineno}, column {e.colno})"]) from None
    if not isinstance(data, dict):
        raise MazeError(["the JSON top level must be an object with at least a \"grid\" key"])
    errors: list[str] = []
    unknown = sorted(set(data) - JSON_KEYS)
    if unknown:
        errors.append(f"unknown key(s) {unknown}; allowed keys are {sorted(JSON_KEYS)}")

    grid = data.get("grid")
    rows: list[str] = []
    if grid is None:
        errors.append("missing required key \"grid\"")
    elif isinstance(grid, str):
        rows = [ln.strip() for ln in grid.splitlines() if ln.strip()]
    elif isinstance(grid, list) and all(isinstance(r, str) for r in grid):
        rows = [r.strip() for r in grid]
    elif isinstance(grid, list) and all(isinstance(r, list) and all(isinstance(c, str) for c in r) for r in grid):
        rows = ["".join(c.strip() if len(c.strip()) == 1 else f"<{c}>" for c in r) for r in grid]
    else:
        errors.append("\"grid\" must be a list of row strings, a list of lists of symbols, or one multi-line string")

    rewards = Rewards()
    if "rewards" in data:
        rw = data["rewards"]
        if not isinstance(rw, dict):
            errors.append("\"rewards\" must be an object like {\"goal\": 100, \"trap\": -50, \"step\": -1, \"wall\": -5}")
        else:
            bad = sorted(set(rw) - REWARD_KEYS)
            if bad:
                errors.append(f"unknown reward key(s) {bad}; allowed: {sorted(REWARD_KEYS)}")
            for k in REWARD_KEYS & set(rw):
                v = _num(rw[k], f"rewards.{k}", errors)
                if v is not None:
                    setattr(rewards, k, v)

    spec = MazeSpec(grid=rows, rewards=rewards, name=str(data.get("name", name)))
    if "slip_prob" in data:
        v = _num(data["slip_prob"], "slip_prob", errors)
        if v is not None:
            spec.slip_prob = v
    if "gamma" in data:
        v = _num(data["gamma"], "gamma", errors)
        if v is not None:
            spec.gamma = v
    if "max_steps" in data:
        v = data["max_steps"]
        if isinstance(v, bool) or not isinstance(v, int):
            errors.append(f"max_steps must be an integer, got {v!r}")
        else:
            spec.max_steps = v
    if "goal_rewards" in data:
        spec.goal_rewards = _cell_rewards(data["goal_rewards"], "goal_rewards", errors)
    if "trap_rewards" in data:
        spec.trap_rewards = _cell_rewards(data["trap_rewards"], "trap_rewards", errors)
    if "costs" in data:
        try:
            arr = np.asarray(data["costs"], dtype=float)
            if arr.ndim != 2:
                raise ValueError
            spec.costs = arr
        except (ValueError, TypeError):
            errors.append("\"costs\" must be a 2-D array of numbers with the same shape as the grid")
    if errors:
        if rows:  # also report content/range problems in the same message
            from .validate import validate
            errors += [e for e in validate(spec).errors if e not in errors]
        raise MazeError(errors)
    return spec


def sniff_format(content: str) -> str:
    s = content.lstrip()
    if s.startswith("{"):
        return "json"
    first = next((ln for ln in s.splitlines() if ln.strip() and not ln.lstrip().startswith(";")), "")
    return "csv" if "," in first else "text"


PARSERS = {"text": parse_text, "txt": parse_text, "csv": parse_csv, "json": parse_json}
EXT_FORMAT = {".txt": "text", ".maze": "text", ".csv": "csv", ".json": "json"}


def parse_maze(content: str, fmt: Optional[str] = None, name: str = "maze") -> MazeSpec:
    fmt = (fmt or sniff_format(content)).lower()
    if fmt not in PARSERS:
        raise MazeError([f"unknown format {fmt!r}; use one of text, csv, json"])
    return PARSERS[fmt](content, name=name)


def read_maze_file(path: str | Path) -> MazeSpec:
    p = Path(path)
    if not p.exists():
        raise MazeError([f"file not found: {p}"])
    try:
        content = p.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        raise MazeError([f"{p.name} is not a UTF-8 text file"]) from None
    return parse_maze(content, EXT_FORMAT.get(p.suffix.lower()), name=p.stem)
