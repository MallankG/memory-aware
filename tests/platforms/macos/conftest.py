import shutil
import subprocess
import sys
from pathlib import Path

import pytest

BUILD = Path(__file__).parents[3] / "native" / "macos" / "build.sh"


@pytest.fixture(scope="session")
def native_helper(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The real helper, compiled once. A compile error is a failure, not a skip."""
    if sys.platform != "darwin":
        pytest.skip("needs macOS")
    if shutil.which("swiftc") is None:
        pytest.skip("swiftc is not installed")
    output = tmp_path_factory.mktemp("helper") / "engine-pressure-helper"
    built = subprocess.run(
        ["/bin/sh", str(BUILD), str(output)], capture_output=True, text=True, timeout=300
    )
    assert built.returncode == 0, built.stderr
    return output
