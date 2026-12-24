from pathlib import Path

import pytest
from platforms.linux.recorded import Machine


@pytest.fixture
def machine(tmp_path: Path) -> Machine:
    return Machine(tmp_path / "machine")
