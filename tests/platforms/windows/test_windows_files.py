import ctypes
import os
import secrets
import subprocess
import sys
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from ctypes import wintypes
from pathlib import Path

import pytest
from platforms.windows.standin import USER, StandInWindows

from engine_app.platforms.windows import files
from engine_app.platforms.windows.files import is_private, write_private
from engine_app.platforms.windows.system import AccessEntry, Security, WindowsSystem, load

windows_only = pytest.mark.skipif(sys.platform != "win32", reason="needs Windows")
elsewhere = pytest.mark.skipif(sys.platform == "win32", reason="the stand-in needs POSIX files")

EVERYONE, USERS, AUTHENTICATED = "S-1-1-0", "S-1-5-32-545", "S-1-5-11"
SYSTEM, ADMINISTRATORS = "S-1-5-18", "S-1-5-32-544"
OWNER_RIGHTS, CREATOR_OWNER = "S-1-3-4", "S-1-3-0"


def allow(account: str, inherit_only: bool = False) -> AccessEntry:
    return AccessEntry("allow", account, inherit_only)


@elsewhere
class TestLogic:
    @pytest.fixture
    def windows(self) -> StandInWindows:
        return StandInWindows()

    @pytest.mark.parametrize(
        ("owner", "entries", "expected"),
        [
            (USER, (allow(USER),), True),
            (USER, (allow(USER), allow(SYSTEM), allow(ADMINISTRATORS)), True),
            (USER, (allow(OWNER_RIGHTS),), True),
            (USER, (allow(USER), allow(CREATOR_OWNER, inherit_only=True)), True),
            (USER, (AccessEntry("deny", EVERYONE), allow(USER)), True),
            (USER, (), True),
            (USER, None, False),
            (USER, (allow(USER), allow(EVERYONE)), False),
            (USER, (allow(USER), allow(USERS)), False),
            (USER, (allow(USER), allow(AUTHENTICATED)), False),
            (USER, (allow(USER), allow(USER + "9")), False),
            (USER, (allow(USER), allow(USERS, inherit_only=True)), False),
            (USER, (allow(USER), AccessEntry("unknown", "")), False),
            ("S-1-5-21-1-2-3-1002", (allow(USER),), False),
            (ADMINISTRATORS, (allow(USER),), False),
        ],
    )
    def test_who_counts(
        self,
        windows: StandInWindows,
        tmp_path: Path,
        owner: str,
        entries: tuple[AccessEntry, ...] | None,
        expected: bool,
    ) -> None:
        target = tmp_path / "secret"
        target.write_bytes(b"x")
        windows.lists[target.stat().st_ino] = Security(owner, entries)
        assert is_private(windows, target) == expected

    def test_access_list_is_checked_before_the_data(
        self, windows: StandInWindows, tmp_path: Path
    ) -> None:
        write_private(windows, tmp_path / "secret", b"data")
        assert windows.sizes_when_checked == [0]
        assert not windows.open_handles

    def test_disk_without_access_lists_is_refused(
        self, windows: StandInWindows, tmp_path: Path
    ) -> None:
        target = tmp_path / "secret"
        target.write_bytes(b"old")
        windows.keeps_lists = False
        with pytest.raises(PermissionError, match="cannot keep a file private"):
            write_private(windows, target, b"new")
        assert target.read_bytes() == b"old"
        assert [p.name for p in tmp_path.iterdir()] == ["secret"]
        assert not windows.open_handles

    def test_failed_replace_is_tried_again(
        self, windows: StandInWindows, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        replace, tries = os.replace, []

        def busy_twice(source: Path, target: Path) -> None:
            tries.append(target)
            if len(tries) < 3:
                raise PermissionError("in use")
            replace(source, target)

        monkeypatch.setattr(os, "replace", busy_twice)
        write_private(windows, tmp_path / "secret", b"x")
        assert len(tries) == 3 and (tmp_path / "secret").read_bytes() == b"x"

    def test_failure_keeps_the_old_file(
        self, windows: StandInWindows, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def fail(*args: object) -> None:
            raise OSError("disk full")

        write_private(windows, tmp_path / "secret", b"old")
        monkeypatch.setattr(windows, "write", fail)
        with pytest.raises(OSError, match="disk full"):
            write_private(windows, tmp_path / "secret", b"new")
        assert (tmp_path / "secret").read_bytes() == b"old"
        assert [p.name for p in tmp_path.iterdir()] == ["secret"]
        assert not windows.open_handles


def icacls(path: Path, *change: str) -> None:
    done = subprocess.run(["icacls", str(path), *change], capture_output=True, text=True)
    assert done.returncode == 0, done.stdout + done.stderr


@windows_only
class TestAccessLists:
    @pytest.fixture
    def windows(self) -> WindowsSystem:
        return WindowsSystem()

    @pytest.fixture
    def open_folder(self, tmp_path: Path) -> Path:
        """Whatever is made here in the ordinary way is open to everyone."""
        folder = tmp_path / "open"
        folder.mkdir()
        icacls(folder, "/grant", f"*{EVERYONE}:(OI)(CI)F")
        return folder

    def test_list_names_only_the_user(self, windows: WindowsSystem, open_folder: Path) -> None:
        user = windows.user_sid()
        write_private(windows, open_folder / "new" / "secret", b"x")
        only_user = Security(user, (AccessEntry("allow", user),))
        assert windows.security(open_folder / "new" / "secret") == only_user
        assert windows.security(open_folder / "new") == only_user
        assert is_private(windows, open_folder / "new")

    def test_files_made_later_in_a_private_folder(
        self, windows: WindowsSystem, tmp_path: Path
    ) -> None:
        write_private(windows, tmp_path / "new" / "secret", b"x")
        (tmp_path / "new" / "log").write_bytes(b"x")
        entries = windows.security(tmp_path / "new" / "log").entries
        assert entries == (AccessEntry("allow", windows.user_sid()),)

    def test_inherited_access_is_seen_and_removed(
        self, windows: WindowsSystem, open_folder: Path
    ) -> None:
        target = open_folder / "secret"
        target.write_bytes(b"old")
        assert AccessEntry("allow", EVERYONE) in (windows.security(target).entries or ())
        assert not is_private(windows, target)
        write_private(windows, target, b"new")
        assert is_private(windows, target) and target.read_bytes() == b"new"
        assert not is_private(windows, open_folder)

    @pytest.mark.parametrize("account", [EVERYONE, USERS, AUTHENTICATED])
    def test_wider_access_is_seen(
        self, windows: WindowsSystem, tmp_path: Path, account: str
    ) -> None:
        target = tmp_path / "secret"
        write_private(windows, target, b"x")
        icacls(target, "/grant", f"*{account}:R")
        assert not is_private(windows, target)

    def test_system_and_administrators_do_not_count(
        self, windows: WindowsSystem, tmp_path: Path
    ) -> None:
        target = tmp_path / "secret"
        write_private(windows, target, b"x")
        icacls(target, "/grant", f"*{SYSTEM}:F", f"*{ADMINISTRATORS}:F")
        assert len(windows.security(target).entries or ()) == 3
        assert is_private(windows, target)

    @pytest.mark.skipif("CI" not in os.environ, reason="needs administrator rights")
    def test_other_owner_is_seen(self, windows: WindowsSystem, tmp_path: Path) -> None:
        target = tmp_path / "secret"
        write_private(windows, target, b"x")
        icacls(target, "/setowner", f"*{ADMINISTRATORS}")
        assert windows.security(target).owner == ADMINISTRATORS
        assert not is_private(windows, target)

    def test_missing_file_is_not_private(self, windows: WindowsSystem, tmp_path: Path) -> None:
        assert not is_private(windows, tmp_path / "missing")

    @pytest.mark.parametrize("kind", ["/J", "/D"], ids=["junction", "link"])
    def test_linked_folder_is_refused(
        self, windows: WindowsSystem, tmp_path: Path, kind: str
    ) -> None:
        real, link = tmp_path / "real", tmp_path / "link"
        real.mkdir()
        made = subprocess.run(
            ["cmd", "/c", "mklink", kind, str(link), str(real)], capture_output=True
        )
        if made.returncode != 0 and kind == "/D":
            pytest.skip("links are not allowed for this user")
        assert made.returncode == 0
        with pytest.raises(PermissionError, match="link"):
            write_private(windows, link / "secret", b"x")
        assert not list(real.iterdir())
        assert not is_private(windows, link)

    def test_held_folder_cannot_be_swapped(self, windows: WindowsSystem, tmp_path: Path) -> None:
        folder = tmp_path / "folder"
        folder.mkdir()
        handle = windows.hold_folder(folder)
        with pytest.raises(PermissionError):
            folder.rename(tmp_path / "moved")
        windows.close(handle)
        folder.rename(tmp_path / "moved")

    def test_replacing_waits_for_a_reader(self, windows: WindowsSystem, tmp_path: Path) -> None:
        target = tmp_path / "secret"
        write_private(windows, target, b"old")
        with target.open("rb") as reader:
            later = threading.Timer(0.3, reader.close)
            later.start()
            write_private(windows, target, b"new")
            later.join()
        assert target.read_bytes() == b"new"

    def test_file_that_stays_open_is_an_error(
        self, windows: WindowsSystem, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(files, "REPLACE_WAIT_S", 0.1)
        target = tmp_path / "secret"
        write_private(windows, target, b"old")
        with target.open("rb") as reader:
            with pytest.raises(PermissionError):
                write_private(windows, target, b"new")
            assert reader.read() == b"old"
        assert [p.name for p in tmp_path.iterdir()] == ["secret"]

    def test_large_file(self, windows: WindowsSystem, tmp_path: Path) -> None:
        data = os.urandom(3 * 2**20 + 1)
        write_private(windows, tmp_path / "secret", data)
        assert (tmp_path / "secret").read_bytes() == data


@contextmanager
def acting_as_new_user() -> Iterator[Callable[[Callable[[], object]], object]]:
    """Creates a local user, gives a function that runs code as that user, then removes it."""
    # The name of a real account can never match. The password has 14 characters, because
    # "net user" asks a question about longer ones.
    name, password = f"wp18-{secrets.token_hex(4)}", f"Aa1!{secrets.token_hex(5)}"
    made = subprocess.run(["net", "user", name, password, "/add"], capture_output=True, text=True)
    assert made.returncode == 0, made.stderr
    try:
        security, kernel, token = load("advapi32"), load("kernel32"), wintypes.HANDLE()
        security.LogonUserW.argtypes = [
            *(wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.LPCWSTR),
            *(wintypes.DWORD, wintypes.DWORD, ctypes.POINTER(wintypes.HANDLE)),
        ]
        security.ImpersonateLoggedOnUser.argtypes = [wintypes.HANDLE]
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        network_logon, default_provider = 3, 0
        assert security.LogonUserW(
            name, ".", password, network_logon, default_provider, ctypes.byref(token)
        )

        def run(work: Callable[[], object]) -> object:
            assert security.ImpersonateLoggedOnUser(token)
            try:
                return work()
            finally:
                assert security.RevertToSelf()

        try:
            yield run
        finally:
            kernel.CloseHandle(token)
    finally:
        gone = subprocess.run(["net", "user", name, "/delete"], capture_output=True, text=True)
        assert gone.returncode == 0, gone.stderr


@windows_only
@pytest.mark.skipif(
    os.environ.get("GITHUB_ACTIONS") != "true",
    reason="creates a local user, which is only allowed on a throwaway CI machine",
)
def test_another_local_user_cannot_read_the_key_file(tmp_path: Path) -> None:
    """Windows itself decides here, with the real account of another user."""
    windows, folder = WindowsSystem(), tmp_path / "open"
    folder.mkdir()
    icacls(folder, "/grant", f"*{EVERYONE}:(OI)(CI)F")
    ordinary, keys, nested = folder / "ordinary", folder / "keys", folder / "new" / "keys"
    ordinary.write_bytes(b"open")
    write_private(windows, keys, b"secret")
    write_private(windows, nested, b"secret")
    with acting_as_new_user() as run:
        # Without this, a user who can read nothing at all would pass the test.
        assert run(ordinary.read_bytes) == b"open"
        for path in (keys, nested):
            for attempt in (path.read_bytes, lambda p=path: p.open("ab")):
                with pytest.raises(PermissionError):
                    run(attempt)
        with pytest.raises(PermissionError):
            run(lambda: list(nested.parent.iterdir()))
    assert keys.read_bytes() == nested.read_bytes() == b"secret"
