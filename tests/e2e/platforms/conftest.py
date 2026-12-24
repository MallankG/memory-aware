"""The harness of the whole-service tests, on the real platform of this computer.

uv run --no-sync pytest tests/e2e/platforms                                    # tiny model
ENGINE_E2E_MODEL=coder-1.5b uv run --no-sync pytest tests/e2e/platforms -v -s  # installed one
"""

import importlib.util
import sys
from collections.abc import Iterator, Mapping
from pathlib import Path

import pytest
from e2e import fake_engine
from e2e.platforms import real_engine
from e2e.service import REAL_MODEL, Installation


class RealInstallation(Installation):
    script = Path(real_engine.__file__)
    models: Path | None = None

    def share_models(self, models: Path) -> None:
        """Needs no link, which Windows allows only to some users."""
        self.models = models

    def environment(self, extra: Mapping[str, str] | None = None) -> dict[str, str]:
        env = super().environment()
        env[fake_engine.ROOT] = str(self.home)
        if self.models is not None:
            env |= {"ENGINE_E2E_MODEL": str(REAL_MODEL), real_engine.MODELS: str(self.models)}
        if sys.platform == "darwin":
            # Real macOS code reads it. The native helper itself is tested in tests/platforms.
            env["ENGINE_PRESSURE_HELPER"] = str(self.helper())
        return {**env, **(extra or {})}


def check_free_memory() -> None:
    """With too little free memory, the service rightly waits, and every test would time out."""
    platform = real_engine.real_platform().create()
    (pool,) = platform.pools()
    percent = 100 * platform.read_memory().available[pool.id] // pool.total
    marks = platform.pressure_marks()
    if percent < marks.recover:
        pytest.fail(
            f"only {percent}% of the memory is available and the service needs {marks.recover}%. "
            "Close other programs"
        )


@pytest.fixture(scope="session")
def installation(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Installation]:
    if REAL_MODEL is None and importlib.util.find_spec("llama_cpp") is None:
        pytest.skip("llama-cpp-python is not installed (uv sync --extra llamacpp)")
    check_free_memory()
    installation = RealInstallation(tmp_path_factory.mktemp("e2e-real"))
    try:
        print(installation.calibrate())
        yield installation
    finally:
        installation.close()


# Defined again, because pytest keeps one value per definition. With those of the parent folder,
# a full run would use keys here that were created for the simulated machine.


@pytest.fixture(scope="session")
def editor(installation: Installation) -> str:
    return installation.create_key("interactive")


@pytest.fixture(scope="session")
def chat(installation: Installation) -> str:
    return installation.create_key("normal")


@pytest.fixture(scope="session")
def review(installation: Installation) -> str:
    return installation.create_key("background")


@pytest.fixture(scope="session")
def operator(installation: Installation) -> str:
    return installation.operator_key()
