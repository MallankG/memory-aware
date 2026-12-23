"""Every number here is made up to sit near a threshold. None is a measurement."""

import json
import math
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from fractions import Fraction
from pathlib import Path
from typing import Any

import pytest

from bench.results.m1.evaluate import (
    CriterionResult,
    GateReport,
    Verdict,
    evaluate,
    main,
    median,
    p95,
    render,
)
from bench.results.m1.reader import RecordError, parse_manifest, parse_run, read_result_set
from bench.results.m1.records import ResultSet

type Record = dict[str, Any]
type Key = tuple[str, int, str]
type Records = dict[Key, Record]

START = datetime(2000, 1, 1, tzinfo=UTC)
SYSTEMS = {
    "mixed": ("fifo", "engine", "mlx_lm"),
    "uniform": ("fifo", "engine", "mlx_lm"),
    "padding_heavy": ("fifo", "engine"),
}
FIRST_TEXT = {"engine": 900_000, "fifo": 2_000_000, "mlx_lm": 2_000_000}
PASS, FAIL, INCOMPLETE = Verdict.PASS, Verdict.FAIL, Verdict.INCOMPLETE


def request(index: int, first_text: int) -> Record:
    return {
        "id": f"q{index}",
        "class": "interactive",
        "review": False,
        "arrival_us": 0,
        "prompt_tokens": 512,
        "max_output_tokens": 10,
        "outcome": "completed",
        "first_text_us": first_text,
        "end_us": 10_000_000,
        "output_tokens": 10,
    }


def run(trace: str, pair: int, system: str) -> Record:
    order = SYSTEMS[trace] if pair % 2 else SYSTEMS[trace][::-1]
    position = list(SYSTEMS).index(trace) * 1000 + pair * 10 + order.index(system)
    requests = [request(index, FIRST_TEXT[system]) for index in range(100)]
    if trace == "mixed":
        requests.append(request(100, 1) | {"class": "background", "review": True})
    return {
        "format": 1,
        "trace": trace,
        "pair": pair,
        "system": system,
        "status": "completed",
        "status_reason": None,
        "started_at": (START + timedelta(minutes=position)).isoformat(),
        "environment": {
            "machine": "synthetic machine",
            "memory_bytes": 1,
            "os": "synthetic",
            "power_mode": "synthetic",
            "versions": {"engine": "0", "mlx": "0", "mlx_lm": "0", "python": "0"},
        },
        "model": "synthetic-model",
        "budget_bytes": None if system == "mlx_lm" else 1,
        "planned_requests": len(requests),
        "peak_gpu_bytes": 80 if system == "engine" else 100,
        "allocation_failures": 0,
        "requests": requests,
    }


def manifest() -> Record:
    return {
        "format": 1,
        "reference_machine": "synthetic machine",
        "default_model": "synthetic-model",
        "first_text_limit_us": 2_000_000,
        "limit_confirmed_by": "synthetic owner",
        "limit_confirmed_at": START.isoformat(),
    }


def complete_set(pairs: int = 5) -> Records:
    return {
        (trace, pair, system): run(trace, pair, system)
        for trace, systems in SYSTEMS.items()
        for pair in range(1, pairs + 1)
        for system in systems
    }


def check(records: Records, decisions: Record | None = None) -> GateReport:
    runs = tuple(parse_run(value, "/".join(map(str, key))) for key, value in records.items())
    return evaluate(ResultSet(parse_manifest(decisions or manifest(), "manifest"), runs))


def result(report: GateReport, name: str) -> CriterionResult:
    return next(item for item in report.criteria if item.id == name)


def verdicts(report: GateReport) -> dict[str, Verdict]:
    return {item.id: item.verdict for item in report.criteria}


def set_first_text(record: Record, value: int) -> None:
    for item in record["requests"]:
        if item["class"] == "interactive":
            item["first_text_us"] = value


def set_end(record: Record, value: int) -> None:
    """End of the review on the mixed trace, otherwise of the whole run."""
    for item in record["requests"]:
        if item["review"] or record["trace"] != "mixed":
            item["end_us"] = value


def set_peak(record: Record, value: int) -> None:
    record["peak_gpu_bytes"] = value


def lose(record: Record, count: int, outcome: str = "rejected") -> None:
    for item in record["requests"][:count]:
        item |= {"outcome": outcome, "first_text_us": None, "end_us": 0, "output_tokens": 0}


def each(
    records: Records, trace: str, system: str, change: Callable[[Record, int], None], value: int
) -> None:
    for (name, _, runner), record in records.items():
        if name == trace and runner == system:
            change(record, value)


# How values combine


@pytest.mark.parametrize(("count", "position"), [(1, 1), (20, 19), (100, 95), (101, 96)])
def test_p95_is_the_nearest_rank(count: int, position: int) -> None:
    assert p95(Fraction(value) for value in range(count, 0, -1)) == position


def test_median_of_odd_even_and_infinite_values() -> None:
    assert median([Fraction(3), Fraction(1), Fraction(2)]) == 2
    assert median([Fraction(1), Fraction(2)]) == Fraction(3, 2)
    assert median([Fraction(1), Fraction(2), math.inf]) == 2
    assert median([Fraction(1), math.inf]) == math.inf


def test_empty_values_are_refused() -> None:
    with pytest.raises(ValueError):
        p95([])
    with pytest.raises(ValueError):
        median([])


# Thresholds


def test_a_complete_set_inside_every_threshold_passes() -> None:
    report = check(complete_set())
    assert set(verdicts(report).values()) == {PASS}
    assert len(report.criteria) == 8
    assert report.verdict is PASS
    assert report.notes == ()


@pytest.mark.parametrize(
    ("name", "trace", "baseline", "change", "base", "inside", "limit", "outside"),
    [
        ("first_text_vs_fifo", "mixed", "fifo", set_first_text, 1000, 749, 750, 751),
        ("first_text_vs_mlx_lm", "mixed", "mlx_lm", set_first_text, 1000, 899, 900, 901),
        ("review_completion", "mixed", "mlx_lm", set_end, 1000, 1299, 1300, 1301),
        ("throughput_vs_fifo", "uniform", "fifo", set_end, 9500, 9999, 10000, 10001),
        ("throughput_vs_mlx_lm", "uniform", "mlx_lm", set_end, 9500, 9999, 10000, 10001),
        ("peak_memory", "padding_heavy", "fifo", set_peak, 1000, 849, 850, 851),
    ],
)
def test_ratio_thresholds(
    name: str,
    trace: str,
    baseline: str,
    change: Callable[[Record, int], None],
    base: int,
    inside: int,
    limit: int,
    outside: int,
) -> None:
    for value, expected in ((inside, PASS), (limit, PASS), (outside, FAIL)):
        records = complete_set()
        if change is set_end:  # Keep first text before the end.
            for system in SYSTEMS[trace]:
                each(records, trace, system, set_first_text, 1)
        each(records, trace, baseline, change, base)
        each(records, trace, "engine", change, value)
        report = check(records)
        assert result(report, name).verdict is expected, value
        if expected is FAIL:
            assert report.verdict is FAIL


@pytest.mark.parametrize(
    ("value", "expected"), [(1_999_999, PASS), (2_000_000, PASS), (2_000_001, FAIL)]
)
def test_absolute_threshold(value: int, expected: Verdict) -> None:
    records = complete_set()
    each(records, "mixed", "engine", set_first_text, value)
    assert result(check(records), "first_text_absolute").verdict is expected


def test_the_confirmed_limit_is_the_one_used() -> None:
    report = check(complete_set(), manifest() | {"first_text_limit_us": 899_999})
    assert result(report, "first_text_absolute").verdict is FAIL


@pytest.mark.parametrize("trace", list(SYSTEMS))
def test_one_engine_allocation_failure_fails(trace: str) -> None:
    records = complete_set()
    records[trace, 1, "engine"]["allocation_failures"] = 1
    report = check(records)
    assert result(report, "allocation_failures").verdict is FAIL
    assert report.verdict is FAIL


def test_an_observed_allocation_failure_fails_even_without_enough_data() -> None:
    record = run("mixed", 1, "engine") | {"allocation_failures": 1}
    assert check({("mixed", 1, "engine"): record}).verdict is FAIL


def test_a_baseline_allocation_failure_is_only_noted() -> None:
    records = complete_set()
    records["mixed", 1, "fifo"]["allocation_failures"] = 1
    report = check(records)
    assert report.verdict is PASS
    assert "allocation failures" in report.notes[0]


def test_time_to_first_text_starts_at_the_scheduled_arrival() -> None:
    records = complete_set()
    for (trace, _, _), record in records.items():
        if trace == "mixed":
            for item in record["requests"]:
                item["arrival_us"] = 100_000
                item["first_text_us"] += 100_000
    assert result(check(records), "first_text_absolute").value == Fraction(9, 10)


def test_background_requests_do_not_enter_the_first_text_criteria() -> None:
    records = complete_set()
    each(records, "mixed", "engine", lambda r, v: r["requests"][-1].update(first_text_us=v), 10**7)
    assert check(records).verdict is PASS


def test_the_median_pair_decides_and_every_pair_is_shown() -> None:
    records = complete_set()
    for pair in (1, 2):
        set_first_text(records["mixed", pair, "engine"], 9_000_000)
    found = result(check(records), "first_text_vs_fifo")
    assert found.verdict is PASS
    assert [number for number, _ in found.pairs] == [1, 2, 3, 4, 5]
    set_first_text(records["mixed", 3, "engine"], 9_000_000)
    assert result(check(records), "first_text_vs_fifo").verdict is FAIL


# Failures are never fast


@pytest.mark.parametrize("outcome", ["rejected", "failed", "canceled", "expired"])
@pytest.mark.parametrize(("lost", "expected"), [(5, PASS), (6, FAIL)])
def test_lost_engine_requests_count_as_infinitely_slow(
    outcome: str, lost: int, expected: Verdict
) -> None:
    records = complete_set()
    each(records, "mixed", "engine", lambda r, v: lose(r, v, outcome), lost)
    found = verdicts(check(records))
    for name in ("first_text_vs_fifo", "first_text_vs_mlx_lm", "first_text_absolute"):
        assert found[name] is expected


def test_a_request_that_failed_after_its_first_text_is_not_fast() -> None:
    records = complete_set()

    def fail_late(record: Record, count: int) -> None:
        for item in record["requests"][:count]:
            item |= {"outcome": "failed", "first_text_us": 1}

    each(records, "mixed", "engine", fail_late, 6)
    assert result(check(records), "first_text_absolute").verdict is FAIL


def test_a_completed_reply_without_text_is_not_fast() -> None:
    records = complete_set()

    def no_text(record: Record, count: int) -> None:
        for item in record["requests"][:count]:
            item["first_text_us"] = None

    each(records, "mixed", "engine", no_text, 6)
    assert result(check(records), "first_text_absolute").verdict is FAIL


def test_a_lost_engine_review_fails() -> None:
    records = complete_set()
    each(records, "mixed", "engine", lambda r, _: r["requests"][-1].update(outcome="failed"), 0)
    assert result(check(records), "review_completion").verdict is FAIL


def test_lost_engine_requests_lower_throughput() -> None:
    records = complete_set()
    each(records, "uniform", "engine", lose, 5)
    assert result(check(records), "throughput_vs_fifo").verdict is PASS
    each(records, "uniform", "engine", lose, 6)
    assert result(check(records), "throughput_vs_fifo").verdict is FAIL


def test_refusing_work_is_not_a_memory_saving() -> None:
    records = complete_set()
    each(records, "padding_heavy", "engine", lose, 1)
    assert result(check(records), "peak_memory").verdict is FAIL


def test_baseline_failures_alone_cannot_give_a_pass() -> None:
    records = complete_set()
    each(records, "mixed", "fifo", set_first_text, 1_000_000)
    each(records, "mixed", "fifo", lose, 6)
    found = result(check(records), "first_text_vs_fifo")
    assert found.verdict is INCOMPLETE
    assert "holds only because fifo requests failed" in found.reasons


def test_a_result_that_holds_without_the_baseline_failures_passes() -> None:
    records = complete_set()
    each(records, "mixed", "fifo", lose, 6)
    assert result(check(records), "first_text_vs_fifo").verdict is PASS


def test_a_failed_engine_run_counts_against_the_engine_and_stays_listed() -> None:
    records = complete_set(pairs=6)
    failed = records["mixed", 1, "engine"]
    failed |= {"status": "failed", "status_reason": "crashed", "requests": []}
    report = check(records)
    found = result(report, "first_text_vs_fifo")
    assert found.pairs[0] == (1, math.inf)
    assert found.verdict is PASS
    assert any("crashed" in note for note in report.notes)
    for pair in (2, 3):
        records["mixed", pair, "engine"] |= failed | {
            "pair": pair,
            "started_at": records["mixed", pair, "engine"]["started_at"],
        }
    assert result(check(records), "first_text_vs_fifo").verdict is FAIL


def test_five_pairs_with_one_failed_engine_run_are_incomplete() -> None:
    records = complete_set()
    records["mixed", 1, "engine"] |= {"status": "failed", "status_reason": "crashed"}
    assert result(check(records), "first_text_vs_fifo").verdict is INCOMPLETE


# Incomplete data


def aborted(records: Records) -> None:
    records["mixed", 1, "engine"] |= {"status": "aborted", "status_reason": "power cut"}


def failed_baseline(records: Records) -> None:
    records["mixed", 1, "fifo"] |= {"status": "failed", "status_reason": "crashed"}


def drop(*key: Any) -> Callable[[Records], None]:
    def change(records: Records) -> None:
        for name in [name for name in records if name[: len(key)] == key]:
            del records[name]

    return change


def put(key: Key, **values: object) -> Callable[[Records], None]:
    return lambda records: records[key].update(values)


def same_order(records: Records) -> None:
    first, second = (records["mixed", 2, name] for name in ("fifo", "mlx_lm"))
    first["started_at"], second["started_at"] = second["started_at"], first["started_at"]


def out_of_order(records: Records) -> None:
    for system in SYSTEMS["mixed"]:
        first, second = (records["mixed", pair, system] for pair in (1, 2))
        first["started_at"], second["started_at"] = second["started_at"], first["started_at"]


def same_start(records: Records) -> None:
    records["mixed", 1, "fifo"]["started_at"] = records["mixed", 1, "engine"]["started_at"]


def too_few_interactive(records: Records) -> None:
    for system in SYSTEMS["mixed"]:
        records["mixed", 1, system]["requests"][0]["class"] = "normal"


def truncated(records: Records) -> None:
    for system in SYSTEMS["mixed"]:
        records["mixed", 1, system]["requests"].pop(0)


def different_requests(records: Records) -> None:
    records["mixed", 1, "fifo"]["requests"][0]["prompt_tokens"] = 1


def baseline_answers_nothing(records: Records) -> None:
    lose(records["mixed", 1, "fifo"], 100)


def instant_baseline(records: Records) -> None:
    set_first_text(records["mixed", 1, "fifo"], 0)


@pytest.mark.parametrize(
    ("damage", "reason"),
    [
        (drop("mixed"), "mixed: no runs"),
        (drop("mixed", 5), "4 usable pairs"),
        (drop("mixed", 1), "Failed runs must be kept"),
        (drop("mixed", 1, "engine"), "engine run is missing"),
        (drop("mixed", 1, "fifo"), "fifo run is missing"),
        (aborted, "engine run was aborted"),
        (failed_baseline, "fifo run failed"),
        (same_order, "in the same order"),
        (out_of_order, "overlap or are out of order"),
        (same_start, "same start time"),
        (too_few_interactive, "99 interactive requests"),
        (truncated, "recorded 100 of 101 requests"),
        (different_requests, "did not replay the same requests"),
        (baseline_answers_nothing, "answered no interactive request"),
        (instant_baseline, "baseline value is zero"),
        (put(("mixed", 1, "fifo"), model="other"), "different models"),
        (put(("mixed", 1, "fifo"), budget_bytes=2), "equal memory budget"),
        (put(("mixed", 1, "fifo"), budget_bytes=None), "equal memory budget"),
    ],
)
def test_incomplete_first_text_data(damage: Callable[[Records], None], reason: str) -> None:
    records = complete_set()
    damage(records)
    report = check(records)
    found = result(report, "first_text_vs_fifo")
    assert found.verdict is INCOMPLETE
    assert any(reason in item for item in found.reasons), found.reasons
    assert report.verdict is INCOMPLETE


@pytest.mark.parametrize("field", ["machine", "os", "power_mode", "memory_bytes", "versions"])
def test_a_changed_environment_makes_everything_incomplete(field: str) -> None:
    records = complete_set()
    environment = records["mixed", 1, "fifo"]["environment"]
    changed: dict[str, object] = {
        "memory_bytes": 2,
        "versions": {**environment["versions"], "mlx": "1"},
    }
    environment[field] = changed.get(field, "other")
    assert set(verdicts(check(records)).values()) == {INCOMPLETE}


def test_the_same_run_twice_is_incomplete() -> None:
    records = complete_set()
    records["mixed", 99, "fifo"] = records["mixed", 1, "fifo"]
    found = result(check(records), "first_text_vs_fifo")
    assert found.verdict is INCOMPLETE
    assert any("appear twice" in reason for reason in found.reasons)


def test_order_is_checked_only_between_pairs_that_ran_every_system() -> None:
    records = complete_set(pairs=6)
    del records["mixed", 6, "mlx_lm"]
    assert result(check(records), "first_text_vs_fifo").verdict is PASS


@pytest.mark.parametrize(
    ("name", "key", "values", "reason"),
    [
        ("review_completion", ("mixed", 1, "mlx_lm"), "review", "did not complete every review"),
        ("throughput_vs_fifo", ("uniform", 1, "fifo"), "all", "did not complete every request"),
        ("throughput_vs_mlx_lm", ("uniform", 1, "mlx_lm"), "all", "did not complete every request"),
        ("peak_memory", ("padding_heavy", 1, "fifo"), "all", "did not complete every request"),
        ("peak_memory", ("padding_heavy", 1, "fifo"), "peak", "was not measured"),
        ("peak_memory", ("padding_heavy", 1, "engine"), "peak", "was not measured"),
    ],
)
def test_incomplete_other_data(name: str, key: Key, values: str, reason: str) -> None:
    records = complete_set()
    if values == "peak":
        records[key]["peak_gpu_bytes"] = None
    else:
        records[key]["requests"][-1 if values == "review" else 0]["outcome"] = "failed"
    found = result(check(records), name)
    assert found.verdict is INCOMPLETE
    assert any(reason in item for item in found.reasons)


def test_a_mixed_trace_without_a_review_is_incomplete() -> None:
    records = complete_set()
    for (trace, _, _), record in records.items():
        if trace == "mixed":
            record["requests"][-1]["review"] = False
    assert result(check(records), "review_completion").verdict is INCOMPLETE


def test_unrecorded_allocation_failures_are_incomplete() -> None:
    records = complete_set()
    records["uniform", 1, "engine"]["allocation_failures"] = None
    assert result(check(records), "allocation_failures").verdict is INCOMPLETE


@pytest.mark.parametrize("trace", list(SYSTEMS))
def test_allocation_check_needs_every_trace(trace: str) -> None:
    records = complete_set()
    del records[trace, 5, "engine"]
    assert result(check(records), "allocation_failures").verdict is INCOMPLETE


@pytest.mark.parametrize(
    "change",
    [
        {"limit_confirmed_by": None, "limit_confirmed_at": None},
        {"limit_confirmed_at": (START + timedelta(days=1)).isoformat()},
        {"reference_machine": "another machine"},
        {"default_model": "another model"},
    ],
)
def test_the_absolute_limit_needs_confirmation_machine_and_model(change: Record) -> None:
    report = check(complete_set(), manifest() | change)
    assert result(report, "first_text_absolute").verdict is INCOMPLETE
    assert result(report, "first_text_vs_fifo").verdict is PASS
    assert report.verdict is INCOMPLETE


def test_no_data_at_all_is_incomplete() -> None:
    assert set(verdicts(evaluate(ResultSet(None, ()))).values()) == {INCOMPLETE}


# Files


def write(folder: Path, records: Records, decisions: Record | None = None) -> None:
    (folder / "runs").mkdir()
    (folder / "manifest.json").write_text(json.dumps(decisions or manifest()), encoding="utf-8")
    for key, record in records.items():
        name = "-".join(map(str, key))
        (folder / "runs" / f"{name}.json").write_text(json.dumps(record), encoding="utf-8")


def test_command_reports_a_pass(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    write(tmp_path, complete_set())
    (tmp_path / "runs" / ".DS_Store").write_bytes(b"\0")
    assert main([str(tmp_path)]) == 0
    assert "G1 check: PASS" in capsys.readouterr().out


def test_command_reports_a_failure(tmp_path: Path) -> None:
    records = complete_set()
    each(records, "padding_heavy", "engine", set_peak, 100)
    write(tmp_path, records)
    assert main([str(tmp_path)]) == 1


def test_command_without_data_is_incomplete(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main([str(tmp_path)]) == 2
    assert main([]) == 2
    assert "manifest.json is missing" in capsys.readouterr().out


@pytest.mark.parametrize("content", [b"{", b"\xff", b"[]", b"{}"])
@pytest.mark.parametrize("name", ["manifest.json", "runs/extra.json", "runs/extra.txt"])
def test_an_unreadable_file_keeps_everything_incomplete(
    tmp_path: Path, name: str, content: bytes
) -> None:
    write(tmp_path, complete_set())
    (tmp_path / name).write_bytes(content)
    results = read_result_set(tmp_path)
    assert len(results.problems) == 1
    assert set(verdicts(evaluate(results)).values()) == {INCOMPLETE}


@pytest.mark.parametrize("field", list(run("mixed", 1, "engine")))
def test_every_run_field_is_required(field: str) -> None:
    record = run("mixed", 1, "engine")
    if field == "status_reason":
        record["status"] = "failed"
    del record[field]
    with pytest.raises(RecordError, match=field):
        parse_run(record, "run")


@pytest.mark.parametrize("field", list(request(0, 1)))
def test_every_request_field_is_required(field: str) -> None:
    record = run("mixed", 1, "engine")
    del record["requests"][0][field]
    with pytest.raises(RecordError, match=field):
        parse_run(record, "run")


@pytest.mark.parametrize("field", ["machine", "memory_bytes", "os", "power_mode", "versions"])
def test_every_environment_field_is_required(field: str) -> None:
    record = run("mixed", 1, "engine")
    del record["environment"][field]
    with pytest.raises(RecordError, match=field):
        parse_run(record, "run")


@pytest.mark.parametrize("name", ["engine", "mlx", "mlx_lm", "python"])
def test_every_version_is_required(name: str) -> None:
    record = run("mixed", 1, "engine")
    del record["environment"]["versions"][name]
    with pytest.raises(RecordError, match=name):
        parse_run(record, "run")


@pytest.mark.parametrize("field", list(manifest()))
def test_every_manifest_field_is_required(field: str) -> None:
    record = manifest()
    del record[field]
    with pytest.raises(RecordError, match=field):
        parse_manifest(record, "manifest")


@pytest.mark.parametrize(
    "change",
    [
        {"format": 2},
        {"trace": "overload"},
        {"pair": 0},
        {"pair": True},
        {"planned_requests": 1.5},
        {"started_at": "2000-01-01T00:00:00"},
        {"started_at": "yesterday"},
        {"model": " "},
        {"requests": {}},
        {"requests": [request(0, 1), request(0, 1)]},
        {"requests": [request(0, 1) | {"outcome": "queued"}]},
        {"requests": [request(0, 1) | {"review": 0}]},
        {"requests": [request(0, 1) | {"arrival_us": 2}]},
        {"requests": [request(0, 1) | {"end_us": 0}]},
        {"requests": [request(0, 1) | {"first_text_us": None, "arrival_us": 5, "end_us": 4}]},
    ],
)
def test_bad_run_values_are_refused(change: Record) -> None:
    with pytest.raises(RecordError):
        parse_run(run("mixed", 1, "engine") | change, "run")


def test_the_report_shows_reasons_and_says_it_is_not_the_decision() -> None:
    records = complete_set()
    aborted(records)
    text = render(check(records))
    assert "G1 check: INCOMPLETE" in text
    assert "pair 1 not used: engine run was aborted" in text
    assert "power cut" in text
    assert "not the decision" in text
