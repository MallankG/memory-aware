"""The self test of the package, run against this checkout."""

import importlib
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from e2e import fake_engine

selftest: Any = importlib.import_module("selftest")


@pytest.mark.parametrize("check", ["check_catalog", "check_measuring_process", "check_service"])
def test_plt_04_the_self_test_passes(check: str) -> None:
    assert getattr(selftest, check)()


def test_the_checkout_is_not_taken_for_a_package() -> None:
    with pytest.raises(AssertionError, match="is outside"):
        selftest.check_program_folder()


def test_plt_04_the_service_answers_with_an_installed_model(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    engine = [sys.executable, str(Path(fake_engine.__file__).resolve())]
    monkeypatch.setattr(selftest, "ENGINE", engine)
    monkeypatch.setenv(fake_engine.ROOT, str(tmp_path))
    (tmp_path / fake_engine.PRESSURE_FILE).write_text("normal")
    subprocess.run([*engine, "calibrate", fake_engine.ALIAS], check=True)
    assert "answered" in selftest.check_real_model(fake_engine.ALIAS)
