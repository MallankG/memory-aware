"""Runs browser/checks.cjs, one check per test, against recorded answers.

Set UI_SCREENSHOTS to a folder to keep pictures of the page.
"""

import re
import shutil
import subprocess
from pathlib import Path

import pytest
from ui.recorded import Service, serve

SCRIPT = Path(__file__).parent / "browser" / "checks.cjs"
CHECKS = re.findall(r"^  async (ui_\w+)\(", SCRIPT.read_text(encoding="utf-8"), re.MULTILINE)


@pytest.fixture(scope="session")
def node() -> str:
    path = shutil.which("node")
    if path is None:
        pytest.skip("Node.js is not installed, so the page cannot be checked in a browser")
    probe = subprocess.run([path, str(SCRIPT), "--probe"], capture_output=True, timeout=60)
    if probe.returncode != 0:
        pytest.skip("Playwright for Node or its Chromium is not installed")
    return path


def test_ui_03_browser_checks_were_found() -> None:
    assert len(CHECKS) > 10


@pytest.mark.parametrize("check", CHECKS)
def test_browser(node: str, check: str) -> None:
    with serve(Service().app()) as address:
        run = subprocess.run(
            [node, str(SCRIPT), check, address],
            capture_output=True,
            encoding="utf-8",
            timeout=60,
        )
    assert run.returncode == 0, run.stdout + run.stderr
