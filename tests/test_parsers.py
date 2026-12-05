from pathlib import Path

import numpy as np
import pytest

from mazebench.parsers import MazeError, load_maze, load_maze_string, parse_maze, validate
from mazebench.parsers.formats import sniff_format

EX = Path(__file__).resolve().parents[1] / "examples"


def errors_of(text, fmt=None):
    with pytest.raises(MazeError) as e:
        load_maze_string(text, fmt)
    return " | ".join(e.value.errors)


# ---------------------------------------------------------------- formats
def test_text_original_maze():
    spec = load_maze(EX / "original.txt")
    assert spec.shape == (10, 10)
    assert spec.start == (0, 0) and spec.goals == [(9, 9)] and spec.traps == [(8, 8)]
    assert len(spec.walls) == 38
    assert validate(spec).info["shortest_path_steps"] == 22


def test_text_space_separated_and_comments():
    spec = load_maze_string("; comment\n\nS . #\n. . G\n", "text")
    assert spec.grid == ["S.#", "..G"]


def test_csv_with_aliases_and_trailing_commas():
    spec = load_maze_string("S,0,1,\n0,0,G,\n", "csv")
    assert spec.grid == ["S.#", "..G"]


def test_csv_example_file():
    spec = load_maze(EX / "small.csv")
    assert spec.shape == (5, 5) and spec.traps == [(3, 3)]


def test_json_full_options():
    spec = load_maze(EX / "multi_goal.json")
    assert len(spec.goals) == 2
    assert spec.goal_reward((2, 9)) == 100 and spec.goal_reward((4, 0)) == 20
    spec = load_maze(EX / "mud_costs.json")
    assert spec.costs.shape == spec.shape and spec.step_reward((1, 1)) == -6
    spec = load_maze(EX / "original_slippery.json")
    assert spec.slip_prob == 0.1 and spec.gamma == 0.95


def test_json_grid_as_list_of_lists_and_multiline_string():
    assert load_maze_string('{"grid": [["S","."],[".","G"]]}').grid == ["S.", ".G"]
    assert load_maze_string('{"grid": "S.\\n.G"}').grid == ["S.", ".G"]


def test_sniff():
    assert sniff_format('  {"grid": []}') == "json"
    assert sniff_format("S,.,G") == "csv"
    assert sniff_format("S.G") == "text"


# ---------------------------------------------------------------- validator edge cases
def test_two_starts():
    msg = errors_of("S..\n..S\n..G")
    assert "2 start cells" in msg and "(0, 0)" in msg and "(1, 2)" in msg


def test_no_start_and_no_goal_reported_together():
    msg = errors_of("...\n...")
    assert "no start" in msg and "no goal" in msg


def test_ragged():
    assert "not rectangular" in errors_of("S...\n.#.\n...G") and "row 1 has 3" in errors_of("S...\n.#.\n...G")


def test_unknown_symbol_position():
    msg = errors_of("S.x\n..G")
    assert "'x' at (row 0, col 2)" in msg


def test_too_big():
    big = "\n".join(["S" + "." * 50] + ["." * 51] * 49 + ["." * 50 + "G"])
    assert "maximum size" in errors_of(big)


def test_unreachable_goal():
    assert "no goal is reachable" in errors_of("S#.\n##.\n..G")


def test_goal_only_through_trap():
    msg = errors_of("S.#\n.T.\n##G")
    assert "only reachable through a trap" in msg and "(1, 1)" in msg


def test_one_of_two_goals_unreachable_is_warning():
    spec = parse_maze("S.G\n###\n..G")
    rep = validate(spec)
    assert rep.ok and any("(2, 2)" in w for w in rep.warnings)


def test_max_steps_shorter_than_route():
    msg = errors_of('{"grid": ["S....G"], "max_steps": 3}')
    assert "shorter than the shortest route" in msg


def test_bad_json_reports_all_problems():
    msg = errors_of((EX / "invalid" / "bad_params.json").read_text())
    assert "colour" in msg and "slip_prob" in msg and "gamma" in msg and "max_steps" in msg


def test_invalid_json_syntax():
    assert "not valid JSON" in errors_of('{"grid": [', "json")


def test_costs_shape_and_sign():
    assert "shape" in errors_of('{"grid": ["S.G"], "costs": [[1, 1]]}')
    assert "positive" in errors_of('{"grid": ["S.G"], "costs": [[1, 0, 1]]}')


def test_goal_reward_override_must_be_goal_cell():
    assert "not a 'G' cell" in errors_of('{"grid": ["S.G"], "goal_rewards": [{"cell": [0, 1], "reward": 5}]}')


@pytest.mark.parametrize("name", ["two_starts.txt", "no_goal.txt", "ragged.txt", "unreachable.txt",
                                  "trap_blocked.txt", "bad_symbol.txt", "bad_params.json"])
def test_all_invalid_examples_rejected(name):
    with pytest.raises(MazeError):
        load_maze(EX / "invalid" / name)


def test_missing_file():
    with pytest.raises(MazeError, match="not found"):
        load_maze(EX / "nope.txt")


def test_to_dict_round_trip():
    import json
    spec = load_maze(EX / "mud_costs.json")
    again = load_maze_string(json.dumps(spec.to_dict()))
    assert again.grid == spec.grid and np.array_equal(again.costs, spec.costs)
