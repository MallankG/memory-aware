from collections.abc import Iterator
from typing import Any

import pytest
from e2e.service import Installation, Service, StartService


@pytest.fixture(scope="session")
def installation(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Installation]:
    """Folders, keys and measurements that all tests share. The model is measured once."""
    installation = Installation(tmp_path_factory.mktemp("e2e"))
    try:
        print(installation.calibrate())
        yield installation
    finally:
        installation.close()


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


@pytest.fixture(scope="module")
def service(installation: Installation) -> Iterator[Service]:
    """One running service with default settings for all tests of a module."""
    installation.set_pressure("normal")
    service = Service(installation)
    try:
        service.wait_ready()
        yield service
    finally:
        service.close()


@pytest.fixture
def launch(installation: Installation) -> Iterator[StartService]:
    """Starts services that may fail to start, and ends them whatever happens."""
    started: list[Service] = []

    def launch(settings: dict[str, Any] | None = None, *options: str, **more: Any) -> Service:
        installation.set_pressure("normal")
        started.append(Service(installation, settings, *options, **more))
        return started[-1]

    try:
        yield launch
    finally:
        for service in started:
            service.close()


@pytest.fixture
def start(launch: StartService) -> StartService:
    """Starts services and waits until they are ready."""

    def start(settings: dict[str, Any] | None = None, *options: str, **more: Any) -> Service:
        service = launch(settings, *options, **more)
        service.wait_ready()
        return service

    return start
