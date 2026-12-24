import getpass
import importlib
import json
import os
import platform
import shutil
import subprocess
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import pytest
import typer
from typer.testing import CliRunner

import bench
from bench.builtin import BUILTIN
from bench.compare import drift
from bench.environment import code_version, condition, machine, parse_pmset
from bench.report import comparable, dump, load, markdown, write
from bench.runner import benchmark, order, replay, run_in_process
from bench.targets import SetupError, Spec
from bench.timing import VirtualClock
from bench.trace import Trace, save
from bench.trace import load as load_trace
from engine_app.cli.main import build_app
from engine_app.contracts.requests import Limits

FAKE = Spec("fifo")


def test_bench_is_the_top_level_package() -> None:
    assert bench.__file__ is not None
    assert Path(bench.__file__).parent == Path(__file__).parents[2] / "bench"


@pytest.mark.parametrize("name", ["mixed", "overload"])
def test_two_replays_give_the_same_report(name: str) -> None:
    first, second = (benchmark(BUILTIN[name](5, 1.0), ["fifo"], FAKE, 2) for _ in range(2))
    assert comparable(first) == comparable(second)
    assert first.runs[0].requests == first.runs[1].requests


def test_report_survives_writing_and_never_replaces_another(tmp_path: Path) -> None:
    report = benchmark(BUILTIN["padding-heavy"](0, 1.0), ["fifo"], FAKE, 1)
    raw, summary = write(report, tmp_path)
    again, _ = write(report, tmp_path)
    assert (raw.name, again.name) == (
        "simulated-padding-heavy-1.json",
        "simulated-padding-heavy-2.json",
    )
    assert load(raw) == report
    assert report.trace_digest == report.trace.digest
    assert "SIMULATED" in summary.read_text(encoding="utf-8")
    assert "SIMULATED" in raw.read_text(encoding="utf-8")


def test_report_names_no_host_user_or_folder() -> None:
    report = benchmark(BUILTIN["padding-heavy"](0, 1.0), ["fifo"], FAKE, 1)
    text = dump(report) + markdown(report)
    private = [platform.node(), str(Path.home()), str(Path.cwd())]
    if len(user := getpass.getuser()) > 4:
        private.append(user)
    for value in private:
        if len(value) > 4:
            assert value not in text


def test_order_alternates() -> None:
    assert order(["a", "b"], 3) == [(0, "a"), (0, "b"), (1, "b"), (1, "a"), (2, "a"), (2, "b")]


class Broken:
    prompt_digest = ""

    def prepare(self, trace: Trace) -> None:
        raise OSError("/home/someone/secret")

    def settings(self) -> dict[str, Any]:
        return {}

    def run(self, clock: object, recorder: object) -> None: ...

    def close(self) -> None:
        raise RuntimeError


def test_a_crash_is_kept_without_its_message() -> None:
    result = replay(Broken(), BUILTIN["uniform"](0, 1.0), VirtualClock(), "x", 0)
    assert result.error == "OSError"
    assert {r.outcome for r in result.requests} == {"missing"}


class Killer:
    """Ends the process that unpickles it."""

    def __reduce__(self) -> tuple[Any, ...]:
        return os._exit, (3,)


def test_a_dead_process_becomes_a_failed_run() -> None:
    spec = Spec("fifo", limits=cast(Limits, Killer()))
    result = run_in_process(spec, BUILTIN["uniform"](0, 1.0), 4)
    assert (result.run, result.error) == (4, "process died")
    assert {r.outcome for r in result.requests} == {"missing"}


def test_setup_mistakes_are_explained() -> None:
    trace = BUILTIN["uniform"](0, 1.0)
    for targets, spec in [
        (["fifo", "fifo"], FAKE),
        (["nothing"], FAKE),
        (["mlx_lm"], FAKE),
        (["fifo"], Spec("fifo", backend="nothing")),
    ]:
        with pytest.raises(SetupError):
            benchmark(trace, targets, spec, 1)


def test_environment_is_readable_here() -> None:
    facts = machine()
    assert facts.memory_bytes > 0 and facts.system == platform.system()
    assert condition().power_mode


def test_code_version_names_the_commit_and_changes(tmp_path: Path) -> None:
    assert code_version(tmp_path) == "unknown"
    git = shutil.which("git")
    if git is None:
        pytest.skip("needs git")

    def run(*arguments: str) -> None:
        options = ["user.name=x", "user.email=x@example.com", "commit.gpgsign=false"]
        settings = [part for option in options for part in ("-c", option)]
        subprocess.run([git, "-C", str(tmp_path), *settings, *arguments], check=True)

    run("init", "-q")
    file = tmp_path / "file"
    file.write_text("1", encoding="utf-8")
    run("add", "file")
    run("commit", "-qm", "x")
    commit = code_version(tmp_path)
    assert len(commit) == 40
    (tmp_path / "report.json").write_text("untracked", encoding="utf-8")
    assert code_version(tmp_path) == commit
    file.write_text("changed", encoding="utf-8")
    assert code_version(tmp_path) == f"{commit}-dirty"


def test_older_reports_without_new_fields_still_load(tmp_path: Path) -> None:
    data = json.loads(dump(benchmark(BUILTIN["uniform"](0, 1.0), ["fifo"], FAKE, 1)))
    del data["environment"]["code"], data["environment"]["pause_s"]
    (tmp_path / "old.json").write_text(json.dumps(data), encoding="utf-8")
    environment = load(tmp_path / "old.json").environment
    assert (environment.code, environment.pause_s) == ("unknown", 0.0)


def test_every_run_gets_the_same_pause(monkeypatch: pytest.MonkeyPatch) -> None:
    happened: list[object] = []
    monkeypatch.setattr(time, "sleep", happened.append)
    report = benchmark(
        BUILTIN["uniform"](0, 1.0), ["fifo"], FAKE, 3, progress=happened.append, pause_s=7
    )
    # Waiting for a child process, such as git, also sleeps for a moment.
    happened = [h for h in happened if h == 7 or isinstance(h, str)]
    assert happened.count(7) == 3
    assert happened[:3] == ["pausing for 7 s", 7, "run 1 of 3: fifo"]
    assert report.environment.pause_s == 7
    assert "Pause before every run: 7 s" in markdown(report)


def test_drift_compares_early_and_late_runs() -> None:
    report = benchmark(BUILTIN["uniform"](0, 1.0), ["fifo"], FAKE, 5)
    assert set(drift(report.runs, "fifo").values()) == {1.0}
    slower = [
        replace(r, requests=tuple(replace(q, ended_s=(q.ended_s or 0) * 2) for q in r.requests))
        if r.run >= 3
        else r
        for r in report.runs
    ]
    assert drift(slower, "fifo")["output_tokens_per_s"] == pytest.approx(0.5)
    assert "## Drift" in markdown(report)
    assert drift(report.runs[:1], "fifo") == {}


def test_the_speed_check_is_one_question_alone() -> None:
    path = Path(__file__).parents[2] / "bench" / "results" / "m1" / "speed-check.json"
    trace = load_trace(path)
    assert trace.name not in BUILTIN
    (question,) = trace.requests
    assert (question.prompt_tokens, question.max_output_tokens) == (512, 64)
    (run,) = benchmark(trace, ["fifo"], FAKE, 1).runs
    assert run.requests[0].outcome == "finished"


def test_pmset_output_is_understood() -> None:
    settings = " lowpowermode         1\n sleep 0\n"
    assert parse_pmset(settings, "CPU_Speed_Limit \t= 80\n") == ("low power", "CPU speed limit 80%")
    quiet = "Note: No thermal warning level has been recorded\n"
    assert parse_pmset(" powermode 2\n", quiet) == ("high power", "no warning")
    assert parse_pmset("", "") == ("unknown", "unknown")


def test_command_lists_and_runs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    runner, app = CliRunner(), build_app()
    listed = runner.invoke(app, ["bench", "--list"])
    assert all(name in listed.stdout for name in BUILTIN)
    save(BUILTIN["padding-heavy"](0, 1.0), tmp_path / "mine.json")
    for trace in ("padding-heavy", str(tmp_path / "mine.json")):
        done = runner.invoke(app, ["bench", trace, "--runs", "1", "--out", str(tmp_path / "out")])
        assert done.exit_code == 0, done.output
        assert "SIMULATED" in done.stdout
    assert len(list((tmp_path / "out").iterdir())) == 4
    assert runner.invoke(app, ["bench", "nothing"]).exit_code == 2
    assert runner.invoke(app, ["bench", "mixed", "--backend", "mlx"]).exit_code == 2


def test_command_explains_a_missing_bench(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("importlib.util.find_spec", lambda name: None)
    result = CliRunner().invoke(build_app_without_discovery(), ["--list"])
    assert result.exit_code == 2
    assert "source checkout" in result.output


def build_app_without_discovery() -> Any:
    module = importlib.import_module("engine_app.cli.bench")
    app = typer.Typer()
    module.register(app)
    return app
