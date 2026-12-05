from pathlib import Path

from mazebench.cli import main

EX = Path(__file__).resolve().parents[1] / "examples"


def test_validate_ok_and_invalid(capsys):
    assert main(["validate", str(EX / "original.txt")]) == 0
    assert "shortest safe path 22 steps" in capsys.readouterr().out
    assert main(["validate", str(EX / "invalid" / "trap_blocked.txt")]) == 1
    assert "only reachable through a trap" in capsys.readouterr().err


def test_solve(capsys):
    assert main(["solve", str(EX / "mud_costs.json")]) == 0
    out = capsys.readouterr().out
    assert "10 steps, cost 10" in out


def test_generate_print_and_file(tmp_path, capsys):
    assert main(["generate", "--size", "7", "--seed", "3"]) == 0
    assert len(capsys.readouterr().out.strip().splitlines()) == 7
    out = tmp_path / "g.json"
    assert main(["generate", "--size", "9", "--seed", "1", "--traps", "2", "--out", str(out)]) == 0
    assert main(["validate", str(out)]) == 0


def test_run_small(tmp_path, capsys):
    maze = tmp_path / "m.txt"
    maze.write_text("S..\n.#.\nT.G\n")
    assert main(["run", "--env", str(maze), "--algos", "q_learning,sarsa", "--seeds", "2", "--env-steps", "3000",
                 "--no-tuned", "--out", str(tmp_path / "out")]) == 0
    assert (tmp_path / "out" / "summary.csv").exists() and (tmp_path / "out" / "best_policy.json").exists()
    assert "| 1 |" in capsys.readouterr().out
