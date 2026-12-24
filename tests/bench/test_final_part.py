from pathlib import Path

from bench.final.part import PartResult, load, result_path, save


def test_a_result_survives_the_round_trip(tmp_path: Path) -> None:
    result = PartResult("demo", "passed", "It works.", {"seconds": 1.5, "runs": [1, 2]})
    path = save(result, tmp_path / "new", "key")
    assert path == result_path(tmp_path / "new", "demo")
    assert load(tmp_path / "new", "demo", "key") == result
    assert [f.name for f in path.parent.iterdir()] == ["demo.json"]


def test_a_missing_damaged_or_foreign_result_is_not_used(tmp_path: Path) -> None:
    assert load(tmp_path, "demo", "key") is None
    save(PartResult("demo", "passed", "It works."), tmp_path, "other")
    assert load(tmp_path, "demo", "key") is None
    for damaged in ("{", "[]", '{"key": "key"}'):
        result_path(tmp_path, "demo").write_text(damaged)
        assert load(tmp_path, "demo", "key") is None
