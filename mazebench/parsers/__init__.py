"""Maze file parsing and validation.

    spec = load_maze("my_maze.txt")         # parse + validate, raises MazeError
    spec = load_maze_string(text, "json")
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from ..spec import MazeSpec
from .errors import MazeError
from .formats import parse_csv, parse_json, parse_maze, parse_text, read_maze_file
from .validate import ValidationReport, validate, validate_or_raise


def load_maze(path: str | Path) -> MazeSpec:
    spec = read_maze_file(path)
    validate_or_raise(spec)
    return spec


def load_maze_string(content: str, fmt: Optional[str] = None, name: str = "maze") -> MazeSpec:
    spec = parse_maze(content, fmt, name=name)
    validate_or_raise(spec)
    return spec


__all__ = ["MazeError", "ValidationReport", "load_maze", "load_maze_string", "parse_csv", "parse_json",
           "parse_maze", "parse_text", "read_maze_file", "validate", "validate_or_raise"]
