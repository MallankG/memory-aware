import asyncio
import os
import stat
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import platformdirs
import psutil
import pytest

from engine_app.platforms.common.directories import standard_paths
from engine_app.platforms.common.posix_files import is_private, write_private
from engine_app.platforms.common.processes import stop_process
from engine_app.platforms.common.system_clock import SystemClock

posix = pytest.mark.skipif(sys.platform == "win32", reason="POSIX only")


def mode(path: Path) -> int:
    return stat.S_IMODE(path.lstat().st_mode)


@pytest.fixture(params=[0o000, 0o022, 0o777], ids=lambda mask: f"umask-{mask:03o}")
def umask(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[None]:
    # tmp_path comes first, or the temporary folder itself would get the odd mode.
    before = os.umask(request.param)
    yield
    os.umask(before)


@posix
class TestPrivateFiles:
    @pytest.mark.usefixtures("umask")
    def test_modes_do_not_depend_on_the_umask(self, tmp_path: Path) -> None:
        target = tmp_path / "a" / "b" / "secret"
        write_private(target, b"x")
        assert mode(target) == 0o600
        assert mode(tmp_path / "a") == mode(tmp_path / "a" / "b") == 0o700
        assert is_private(target) and is_private(target.parent)

    def test_replacing_an_open_file_makes_it_private(self, tmp_path: Path) -> None:
        target = tmp_path / "secret"
        target.write_bytes(b"old")
        target.chmod(0o644)
        write_private(target, b"new")
        assert target.read_bytes() == b"new" and mode(target) == 0o600

    def test_existing_folder_keeps_its_mode(self, tmp_path: Path) -> None:
        folder = tmp_path / "shared"
        folder.mkdir()
        folder.chmod(0o755)
        write_private(folder / "secret", b"x")
        assert mode(folder) == 0o755

    @pytest.mark.parametrize("dangling", [False, True])
    def test_linked_folder_is_refused(self, tmp_path: Path, dangling: bool) -> None:
        real, link = tmp_path / "real", tmp_path / "link"
        if not dangling:
            real.mkdir()
        link.symlink_to(real)
        with pytest.raises(PermissionError):
            write_private(link / "secret", b"x")
        assert not dangling or not real.exists()
        assert dangling or not list(real.iterdir())

    @pytest.mark.parametrize("step", ["fsync", "replace"])
    def test_failure_keeps_the_old_file(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, step: str
    ) -> None:
        target = tmp_path / "secret"
        write_private(target, b"old")

        def fail(*args: object, **kwargs: object) -> None:
            raise OSError("disk full")

        monkeypatch.setattr(os, step, fail)
        with pytest.raises(OSError, match="disk full"):
            write_private(target, b"new")
        assert target.read_bytes() == b"old"
        assert [p.name for p in tmp_path.iterdir()] == ["secret"]

    def test_readers_never_see_a_partial_file(self, tmp_path: Path) -> None:
        target, stop, seen = tmp_path / "secret", threading.Event(), set[bytes]()
        contents = [b"a" * 100_000, b"b" * 100_000]
        write_private(target, contents[0])

        def read() -> None:
            while not stop.is_set():
                seen.add(target.read_bytes())

        reader = threading.Thread(target=read)
        reader.start()
        for i in range(50):
            write_private(target, contents[i % 2])
        stop.set()
        reader.join()
        assert seen <= set(contents)

    def test_what_is_not_private(self, tmp_path: Path) -> None:
        secret, link = tmp_path / "secret", tmp_path / "link"
        write_private(secret, b"x")
        link.symlink_to(secret)
        assert not is_private(link)
        assert not is_private(tmp_path / "missing")
        for readable in (0o640, 0o604, 0o602):
            secret.chmod(readable)
            assert not is_private(secret)


def start(program: str) -> subprocess.Popen[bytes]:
    child = subprocess.Popen(
        [sys.executable, "-c", program + "; print('up', flush=True); import time; time.sleep(60)"],
        stdout=subprocess.PIPE,
    )
    assert child.stdout is not None
    child.stdout.readline()
    return child


@posix
class TestStopProcess:
    def test_exit_status_is_left_for_the_owner(self) -> None:
        with start("pass") as child:
            stop_process(child.pid, grace_s=5)
            assert child.wait(5) == -15

    def test_stubborn_child_is_killed_after_the_grace(self) -> None:
        with start("import signal; signal.signal(signal.SIGTERM, signal.SIG_IGN)") as child:
            began = time.monotonic()
            stop_process(child.pid, grace_s=0.3)
            assert 0.3 <= time.monotonic() - began < 3
            assert child.wait(5) == -9

    def test_uncollected_child_returns_at_once(self) -> None:
        with start("pass") as child:
            child.kill()
            time.sleep(0.2)
            began = time.monotonic()
            stop_process(child.pid, grace_s=5)
            assert time.monotonic() - began < 1

    def test_custom_request(self) -> None:
        with start("pass") as child:
            stop_process(child.pid, grace_s=5, ask=psutil.Process.kill)
            assert child.wait(5) == -9

    def test_forbidden_process_is_an_error(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def refuse(process: psutil.Process) -> None:
            raise psutil.AccessDenied(process.pid)

        with start("pass") as child:
            with pytest.raises(PermissionError):
                stop_process(child.pid, grace_s=1, ask=refuse)
            child.kill()


def test_stopping_a_gone_process_is_fine() -> None:
    child = subprocess.Popen([sys.executable, "-c", ""])
    child.wait()
    stop_process(child.pid, grace_s=1)


@pytest.mark.parametrize("shared", [True, False], ids=["one-folder", "separate"])
def test_paths_are_distinct(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, shared: bool) -> None:
    class Dirs:
        user_config_path = tmp_path / "config"
        user_data_path = tmp_path / ("config" if shared else "data")
        user_log_path = tmp_path / "logs"

    monkeypatch.setattr(platformdirs, "PlatformDirs", lambda *args, **kwargs: Dirs)
    paths = standard_paths()
    assert len({paths.config, paths.data, paths.models, paths.logs}) == 4
    assert not (tmp_path / "config").exists(), "asking for paths must not create them"


async def test_system_clock_moves() -> None:
    clock = SystemClock()
    before = clock.monotonic()
    await asyncio.wait_for(clock.sleep(0.05), timeout=5)
    assert clock.monotonic() - before >= 0.03  # Windows timers are coarse.
