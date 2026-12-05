from mazebench.eval.report import build_report, readme_results, update_readme


def test_missing_experiments_say_not_run(tmp_path):
    assert readme_results(tmp_path).count("**not run**") == 5
    rep = build_report(tmp_path).read_text()
    assert rep.count("\n**not run**\n") == 6


def test_update_readme_only_touches_marked_block(tmp_path):
    readme = tmp_path / "README.md"
    readme.write_text("intro\n<!-- RESULTS:START -->\nold\n<!-- RESULTS:END -->\noutro\n")
    update_readme(tmp_path, readme)
    s = readme.read_text()
    assert s.startswith("intro\n") and s.endswith("outro\n") and "old" not in s and "not run" in s
