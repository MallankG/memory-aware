"""Interrupted, damaged, oversized and simultaneous downloads never expose a partial model."""

import errno
import io
import os
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from catalog import support
from catalog.support import CONTENT, MIB, REVISION, Hub, local, model

from engine_app.catalog import CatalogError, ModelCatalog, download, store
from engine_app.contracts.errors import ApiError, ErrorCode

WEIGHTS = "model.safetensors"
SIZE = len(CONTENT[WEIGHTS])


class Setup:
    def __init__(self, hub: Hub, models: Path) -> None:
        self.hub, self.models = hub, models
        self.catalog = ModelCatalog(models, [model()], local(hub.server_port))

    def hidden(self) -> bool:
        """No model can be loaded and none is visible in the models folder."""
        with pytest.raises(ApiError) as caught:
            self.catalog.resolve("tiny", "mlx")
        assert caught.value.code is ErrorCode.MODEL_NOT_FOUND
        visible = [p.name for p in self.models.iterdir()] if self.models.exists() else []
        return set(visible) <= {".work"}

    def pull(self) -> None:
        """Pull while checking that nothing shows up before the end."""

        def progress(done: int, total: int) -> None:
            assert self.hidden()

        self.catalog.pull("tiny", "mlx", progress)
        self.complete()

    def fail(self, text: str) -> None:
        with pytest.raises(CatalogError, match=text) as caught:
            self.pull()
        assert str(self.models) not in str(caught.value)
        assert self.hidden()

    def complete(self) -> None:
        ref = self.catalog.resolve("tiny", "mlx")
        found = {p.name: p.read_bytes() for p in ref.path.iterdir() if p.name != store.MANIFEST}
        assert found == CONTENT
        assert [p for p in (self.models / ".work").iterdir() if p.suffix != ".lock"] == []


@pytest.fixture
def setup(hub: Hub, tmp_path: Path) -> Setup:
    return Setup(hub, tmp_path / "models")


def test_mod_01_pull_installs_a_verified_model(setup: Setup) -> None:
    setup.pull()
    assert sorted(name for name, _ in setup.hub.requests) == sorted(CONTENT)
    ref = setup.catalog.resolve("tiny", "mlx")
    assert (ref.alias, ref.backend, ref.revision) == ("tiny", "mlx", REVISION)
    if sys.platform != "win32":
        assert ref.path.stat().st_mode & 0o077 == 0


def test_mod_01_progress_ends_at_the_total(setup: Setup) -> None:
    seen: list[tuple[int, int]] = []
    setup.catalog.pull("tiny", "mlx", lambda done, total: seen.append((done, total)))
    total = sum(map(len, CONTENT.values()))
    assert seen == sorted(seen) and seen[-1] == (total, total)


def test_mod_01_truncated_download_continues(setup: Setup) -> None:
    setup.hub.cut_after[WEIGHTS] = 2 * MIB
    setup.fail("interrupted")
    setup.pull()
    assert setup.hub.asked_for(WEIGHTS) == [None, f"bytes={2 * MIB}-"]
    assert setup.hub.asked_for("config.json") == [None]


def test_mod_01_truncated_without_a_length_is_noticed(setup: Setup) -> None:
    setup.hub.send_length = False
    setup.hub.cut_after[WEIGHTS] = 2 * MIB
    setup.fail("interrupted")
    setup.pull()


def test_mod_01_server_without_ranges_starts_again(setup: Setup) -> None:
    setup.hub.cut_after[WEIGHTS] = 2 * MIB
    setup.fail("interrupted")
    setup.hub.ranges = False
    setup.pull()


def test_mod_01_stopping_by_hand_keeps_what_arrived(setup: Setup) -> None:
    def stop(done: int, total: int) -> None:
        if done > 2 * MIB:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        setup.catalog.pull("tiny", "mlx", stop)
    assert setup.hidden()
    setup.pull()
    assert setup.hub.asked_for(WEIGHTS)[1] is not None


@pytest.mark.parametrize("name", list(CONTENT))
def test_mod_01_damaged_download_is_dropped(setup: Setup, name: str) -> None:
    good = CONTENT[name]
    setup.hub.content[name] = good[:-1] + bytes([good[-1] ^ 1])
    setup.fail("content is not what")
    assert list(setup.models.rglob(f"{name}*")) == []
    setup.hub.content[name] = good
    setup.pull()


def test_mod_01_damaged_part_is_replaced_in_the_same_run(setup: Setup) -> None:
    setup.hub.cut_after[WEIGHTS] = 2 * MIB
    setup.fail("interrupted")
    (part,) = setup.models.rglob(f"{WEIGHTS}.part")
    part.write_bytes(b"x" * MIB)
    setup.pull()
    assert setup.hub.asked_for(WEIGHTS) == [None, f"bytes={MIB}-", None]


def test_mod_01_part_that_is_too_long_is_replaced(setup: Setup) -> None:
    setup.hub.cut_after[WEIGHTS] = 2 * MIB
    setup.fail("interrupted")
    (part,) = setup.models.rglob(f"{WEIGHTS}.part")
    part.write_bytes(CONTENT[WEIGHTS] + b"x")
    setup.pull()


def test_mod_01_announced_wrong_size_is_refused(setup: Setup) -> None:
    setup.hub.content[WEIGHTS] = CONTENT[WEIGHTS] + b"x"
    setup.fail("another size")


def test_mod_01_oversized_download_stops_at_once(
    setup: Setup, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The server sends far more than expected and does not say how much."""
    setup.hub.send_length = False
    setup.hub.content[WEIGHTS] = CONTENT[WEIGHTS] + bytes(40 * MIB)
    received = 0
    opened = setup.catalog._open_url

    def counting(url: str, headers: Any) -> Any:
        response = opened(url, headers)
        read = response.read

        def count(size: int) -> bytes:
            nonlocal received
            data = read(size)
            received += len(data) if url.endswith(WEIGHTS) else 0
            return data

        monkeypatch.setattr(response, "read", count)
        return response

    setup.catalog._open_url = counting
    setup.fail("larger than expected")
    assert received <= SIZE + MIB
    assert list(setup.models.rglob(f"{WEIGHTS}*")) == []


def test_mod_01_redirect_to_plain_http_is_refused(setup: Setup) -> None:
    setup.hub.redirect_to = "http://example.org/file"
    setup.fail("not HTTPS")
    with pytest.raises(CatalogError, match="HTTPS"):
        download.open_https("http://example.org/file", {})


@pytest.mark.parametrize(("status", "text"), [(404, "404"), (429, "busy"), (503, "503")])
def test_mod_01_server_errors_are_explained(setup: Setup, status: int, text: str) -> None:
    setup.hub.status = status
    setup.fail(text)


def test_mod_01_too_little_space_downloads_nothing(
    setup: Setup, monkeypatch: pytest.MonkeyPatch
) -> None:
    usage = type("Usage", (), {"free": SIZE})
    monkeypatch.setattr(shutil, "disk_usage", lambda path: usage)
    setup.fail("Not enough free disk space")
    assert setup.hub.requests == []


def test_mod_01_disk_that_fills_up_is_explained(
    setup: Setup, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Full(io.BufferedRandom):
        def write(self, data: Any, /) -> int:
            raise OSError(errno.ENOSPC, "No space left on device", str(setup.models))

    with monkeypatch.context() as patch:
        real: Callable[[Path], Any] = download.open_part

        def full(path: Path) -> Any:
            real(path).close()
            return Full(io.FileIO(path, "r+b"))

        patch.setattr(download, "open_part", full)
        setup.fail("disk is full")
    setup.pull()


def child(setup: Setup) -> subprocess.Popen[str]:
    source = Path(support.__file__)
    return subprocess.Popen(
        [sys.executable, "-m", "catalog.support", str(setup.models), str(setup.hub.server_port)],
        stdout=subprocess.PIPE,
        text=True,
        env={**os.environ, "PYTHONPATH": str(source.parents[1])},
    )


def said(process: subprocess.Popen[str]) -> str:
    assert process.stdout is not None
    return process.stdout.readline().strip()


def test_mod_01_killed_download_exposes_nothing(setup: Setup) -> None:
    setup.hub.hold_after[WEIGHTS] = 2 * MIB + 100
    with child(setup) as process:
        assert said(process) == "progress"
        assert setup.hidden()
        process.kill()
    assert setup.hidden()
    setup.hub.hold_after.clear()
    setup.pull()
    assert setup.hub.asked_for(WEIGHTS)[1] is not None


def test_mod_01_two_processes_pull_the_same_model_once(setup: Setup) -> None:
    setup.hub.hold_after[WEIGHTS] = 2 * MIB + 100
    with child(setup) as first:
        assert said(first) == "progress"
        with child(setup) as second:
            assert said(second) == "waiting"
            assert setup.hidden()
            with pytest.raises(CatalogError, match="being downloaded"):
                setup.catalog.remove("tiny")
            setup.hub.release.set()
            assert said(first) == "done"
            assert [said(second), said(second)] == ["progress", "done"]
    assert (first.returncode, second.returncode) == (0, 0)
    assert sorted(name for name, _ in setup.hub.requests) == sorted(CONTENT)
    setup.complete()
