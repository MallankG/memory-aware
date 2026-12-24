from dataclasses import replace
from datetime import UTC, datetime
from functools import partial
from pathlib import Path

import pytest

from bench import runner
from bench.builtin import BUILTIN
from bench.environment import Condition
from bench.final import g1_proof
from bench.final.g1_proof import check_entry, prove
from bench.final.settings import G1Settings, load_settings
from bench.gate import Criterion, GateResult, Verdict
from bench.journal import Entry
from bench.metrics import RunResult
from bench.target import RequestRecord
from bench.targets import Spec
from bench.trace import Trace
from engine_app.contracts.enums import ServiceClass

CONFIRMED = datetime(2000, 1, 1, tzinfo=UTC)
G1 = G1Settings(5, 0.0, 5.0, CONFIRMED, gap_s=1.0)
GOOD = Condition("normal", "mains", "no warning")
RECORD = RequestRecord("a", ServiceClass.INTERACTIVE, 8, 8, 0.0, outcome="finished")


def entry(
    target: str = "engine", run: int = 0, outcome: str = "finished", error: str = ""
) -> Entry:
    request = replace(RECORD, outcome=outcome)  # type: ignore[arg-type]
    return Entry(GOOD, GOOD, 0.0, RunResult(target, run, False, (request,), error=error))


@pytest.fixture(autouse=True)
def simulated(monkeypatch: pytest.MonkeyPatch) -> None:
    """The fake backend in place of all three systems, with short traces."""
    monkeypatch.setattr(g1_proof, "BASELINES", ("fifo",))
    monkeypatch.setattr(g1_proof, "TARGETS", ("fifo", "engine"))
    monkeypatch.setattr(g1_proof, "TRACES", ("uniform", "padding-heavy"))
    monkeypatch.setattr(g1_proof, "BUILTIN", {n: partial(short, n) for n in BUILTIN})


def short(name: str, seed: int, gap_s: float) -> Trace:
    trace = BUILTIN[name](seed, gap_s)
    return replace(trace, requests=trace.requests[-2:])


def test_simulated_runs_never_pass(tmp_path: Path) -> None:
    result = prove(tmp_path, Spec(""), G1, quick=False)
    assert result.status == "not_tested" and result.measurements["gate"] == "not evaluable"
    assert "simulated results cannot pass or fail a gate" in result.reason
    assert len(list(tmp_path.glob("simulated-*.json"))) == 2


def test_a_stop_costs_one_round_and_the_next_start_continues(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runs: list[tuple[str, int]] = []
    original = runner.run_here

    def run_here(spec: Spec, trace: Trace, run: int) -> RunResult:
        runs.append((trace.name, run))
        return original(spec, trace, run)

    states = iter([GOOD] * 14 + [Condition("normal", "battery")])
    monkeypatch.setattr(runner, "run_here", run_here)
    monkeypatch.setattr(runner, "condition", lambda: next(states, GOOD))
    first = prove(tmp_path, Spec(""), G1, quick=False)
    assert first.status == "not_tested" and "Connect it to power" in first.reason
    assert runs == [("uniform", n // 2) for n in range(8)]

    runs.clear()
    second = prove(tmp_path, Spec(""), G1, quick=False)
    assert runs[:2] == [("uniform", 3), ("uniform", 3)], "rounds 0 to 2 are kept"
    assert runs[4:] == [("padding-heavy", n // 2) for n in range(10)]
    lost = second.measurements["rounds_not_used"]
    assert isinstance(lost, list) and len(lost) == 1
    assert lost[0].startswith("uniform, round-03-try-01: 1 of 2 runs were done. The Mac ran on")

    runs.clear()
    prove(tmp_path, Spec(""), G1, quick=False)
    assert runs == [], "finished reports are not repeated"


def test_a_missing_gap_and_a_quick_run_test_nothing(tmp_path: Path) -> None:
    result = prove(tmp_path, Spec(""), replace(G1, gap_s=None), quick=False)
    assert result.status == "not_tested" and "gap" in result.reason
    result = prove(tmp_path, Spec(""), replace(G1, gap_s=None), quick=True)
    assert result.status == "not_tested" and "Quick run" in result.reason


@pytest.mark.parametrize(
    ("verdict", "status"), [(Verdict.PASS, "passed"), (Verdict.FAIL, "failed")]
)
def test_the_gate_decides(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, verdict: Verdict, status: str
) -> None:
    gate = GateResult(verdict, (Criterion("speed", verdict, "0.8, must be <= 0.9"),))
    monkeypatch.setattr(g1_proof, "evaluate_g1", lambda reports, options: gate)
    assert prove(tmp_path, Spec(""), G1, quick=False).status == status


def test_only_outside_reasons_stop_a_round() -> None:
    battery, low = Condition("normal", "battery"), Condition("low power", "mains")
    assert check_entry(entry()) == ""
    assert "slept" in check_entry(replace(entry(), slept_s=60.0))
    assert "battery" in check_entry(replace(entry(), after=battery))
    assert "power mode" in check_entry(replace(entry(), after=low))
    for outcome, error in (("expired", ""), ("finished", "process died")):
        assert "longer gap" in check_entry(entry("fifo", 0, outcome, error)), "no engine run yet"
        assert check_entry(entry("fifo", 1, outcome, error)) == ""
        assert check_entry(entry("engine", 0, outcome, error)) == "", "a bad run is a result"


def test_the_committed_settings_keep_the_rules_of_the_gate(tmp_path: Path) -> None:
    g1 = load_settings().g1
    assert g1.pairs >= 5 and g1.first_text_limit_s == 5.0
    assert g1.limit_confirmed_at == datetime(2026, 12, 23, 22, 48, tzinfo=UTC)
    assert len(BUILTIN["mixed"](0, 1.0).requests) == 101
    text = "[g1]\npause_s = 1\nfirst_text_limit_s = 5\nlimit_confirmed_at = 2000-01-01T00:00:00Z\n"
    for wrong in ("pairs = 4\n", "pairs = 5\ngap_s = 0\n", "pairs = 5\nspeed = 1\n", ""):
        file = tmp_path / "settings.toml"
        file.write_text(text + wrong)
        with pytest.raises(ValueError, match=r"settings\.toml"):
            load_settings(file)
