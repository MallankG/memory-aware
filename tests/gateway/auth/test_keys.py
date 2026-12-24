import hashlib
import json
import os
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from config.private_platform import PrivatePlatform

from engine_app.config.private_files import locked
from engine_app.contracts.enums import ServiceClass
from engine_app.contracts.errors import ApiError, ErrorCode
from engine_app.contracts.gateway import Principal
from engine_app.gateway.auth import authenticator
from engine_app.gateway.auth.authenticator import KeyAuthenticator
from engine_app.gateway.auth.store import KeyStore, KeyStoreError

TESTS = Path(__file__).parents[2]
NORMAL = ServiceClass.NORMAL


@pytest.fixture
def platform(tmp_path: Path) -> PrivatePlatform:
    return PrivatePlatform(tmp_path / "root")


@pytest.fixture
def store(platform: PrivatePlatform) -> KeyStore:
    return KeyStore(platform)


def key_process(platform: PrivatePlatform, *arguments: str) -> "subprocess.Popen[bytes]":
    return subprocess.Popen(
        [sys.executable, "-m", "gateway.auth.key_process", str(platform.root), *arguments],
        env={**os.environ, "PYTHONPATH": str(TESTS)},
    )


def refused(keys: KeyAuthenticator, token: str | None) -> ErrorCode:
    with pytest.raises(ApiError) as caught:
        keys.authenticate(token)
    return caught.value.code


def test_sec_02_each_key_has_its_own_client_and_class(store: KeyStore) -> None:
    keys = KeyAuthenticator(store)
    review = store.create("review", ServiceClass.BACKGROUND)
    editor = store.create("editor", ServiceClass.INTERACTIVE)
    admin = store.create_admin()
    assert len({review, editor, admin}) == 3
    assert keys.authenticate(review) == Principal("review", ServiceClass.BACKGROUND)
    assert keys.authenticate(editor) == Principal("editor", ServiceClass.INTERACTIVE)
    operator = keys.authenticate(admin)
    assert operator.is_operator and keys.is_active(operator.client_id)


def test_sec_02_wrong_keys_are_refused(store: KeyStore) -> None:
    keys = KeyAuthenticator(store)
    assert refused(keys, "anything") is ErrorCode.INVALID_KEY  # No file yet.
    key = store.create("editor", NORMAL)
    verifier = json.loads(store.path.read_bytes())["keys"]["editor"]["verifier"]
    for token in (None, "", key[:-1], key + "x", key.upper(), "editor", verifier, "\xff", "\ud800"):
        assert refused(keys, token) is ErrorCode.INVALID_KEY
    store.revoke("editor")
    assert refused(keys, "") is ErrorCode.INVALID_KEY


def test_sec_03_only_verifiers_are_stored(platform: PrivatePlatform, store: KeyStore) -> None:
    keys = [store.create("editor", NORMAL), store.create_admin() or "", store.reset_admin()]
    every = b"".join(p.read_bytes() for p in platform.root.rglob("*") if p.is_file())
    for key in keys:
        assert len(key) > 43 and key[4:].encode() not in every
    assert hashlib.sha256(keys[0].encode()).hexdigest().encode() in every
    assert "verifier" not in repr(store.read())


def test_sec_03_files_are_private(platform: PrivatePlatform, store: KeyStore) -> None:
    store.create("editor", NORMAL)
    assert platform.is_private(store.path) and platform.is_private(store.path.parent)
    if sys.platform != "win32":
        assert [p.name for p in store.path.parent.iterdir() if p.stat().st_mode & 0o077] == []


def test_sec_03_revoking_ends_one_client_only(store: KeyStore) -> None:
    keys = KeyAuthenticator(store)
    first, second = store.create("a", NORMAL), store.create("b", NORMAL)
    keys.authenticate(first)
    store.revoke("a")
    assert refused(keys, first) is ErrorCode.INVALID_KEY and not keys.is_active("a")
    assert keys.is_active("b") and keys.authenticate(second).client_id == "b"
    assert not keys.is_active("never")


def test_sec_03_revoked_by_another_process(platform: PrivatePlatform, store: KeyStore) -> None:
    keys = KeyAuthenticator(store)
    key = store.create("editor", NORMAL)
    assert keys.authenticate(key).client_id == "editor"
    assert key_process(platform, "revoke", "editor").wait(30) == 0
    assert not keys.is_active("editor") and refused(keys, key) is ErrorCode.INVALID_KEY


def test_sec_03_a_new_key_does_not_revive_the_old_ones_work(store: KeyStore) -> None:
    keys = KeyAuthenticator(store)
    old = keys.authenticate(store.create("editor", NORMAL)).client_id
    store.revoke("editor")
    new = keys.authenticate(store.create("editor", NORMAL)).client_id
    assert keys.is_active(new) and not keys.is_active(old)


def test_sec_03_resetting_the_operator_key(store: KeyStore) -> None:
    keys = KeyAuthenticator(store)
    first = store.create_admin()
    assert first is not None and store.create_admin() is None
    old = keys.authenticate(first)
    second = store.reset_admin()
    assert refused(keys, first) is ErrorCode.INVALID_KEY and not keys.is_active(old.client_id)
    assert keys.authenticate(second).is_operator


def test_simultaneous_commands_lose_nothing(platform: PrivatePlatform, store: KeyStore) -> None:
    names = [[f"p{p}-{n}" for n in range(5)] for p in range(4)]
    processes = [key_process(platform, "create", *mine) for mine in names]
    assert [p.wait(60) for p in processes] == [0] * 4
    assert set(store.read()) == {name for mine in names for name in mine}


def test_only_one_of_many_gets_the_first_operator_key(store: KeyStore) -> None:
    with ThreadPoolExecutor(8) as pool:
        found = list(pool.map(lambda _: store.create_admin(), range(8)))
    assert sum(key is not None for key in found) == 1


def test_reading_while_others_write(store: KeyStore) -> None:
    keys = KeyAuthenticator(store)
    steady = store.create("steady", NORMAL)
    stop = threading.Event()

    def read() -> int:
        count = 0
        while not stop.is_set():
            assert keys.authenticate(steady).client_id == "steady" and keys.is_active("steady")
            count += 1
        return count

    with ThreadPoolExecutor(3) as pool:
        readers = [pool.submit(read) for _ in range(3)]
        try:
            for index in range(20):
                store.create(f"n{index}", NORMAL)
        finally:
            stop.set()
        assert all(reader.result() for reader in readers)


def test_sec_03_many_threads_meet_a_changed_file(store: KeyStore) -> None:
    """FastAPI calls authenticate() from a thread pool."""
    keys, threads = KeyAuthenticator(store), 16
    together = threading.Barrier(threads)

    def check(old: str, old_client: str, new: str) -> str:
        together.wait(30)
        assert refused(keys, old) is ErrorCode.INVALID_KEY and not keys.is_active(old_client)
        client = keys.authenticate(new).client_id
        assert keys.is_active(client)
        return client

    old = store.create("editor", NORMAL)
    old_client = keys.authenticate(old).client_id
    with ThreadPoolExecutor(threads) as pool:
        for _ in range(10):
            store.revoke("editor")
            new = store.create("editor", NORMAL)
            found = [pool.submit(check, old, old_client, new) for _ in range(threads)]
            (new_client,) = {each.result() for each in found}
            old, old_client = new, new_client


@pytest.mark.parametrize(
    "name", ["", "a b", "a#2", "../x", "x" * 65, "-x", "mek_" + "a" * 43, "operator", "Operator"]
)
def test_bad_names_are_refused_without_repeating_a_key(store: KeyStore, name: str) -> None:
    for action in (lambda: store.create(name, NORMAL), lambda: store.revoke(name)):
        with pytest.raises(KeyStoreError) as caught:
            action()
        assert "aaaa" not in str(caught.value)
    assert not store.path.exists()


def test_a_name_has_one_key_at_a_time(store: KeyStore) -> None:
    store.create("editor", NORMAL)
    before = store.path.read_bytes()
    with pytest.raises(KeyStoreError, match="already exists"):
        store.create("editor", NORMAL)
    with pytest.raises(KeyStoreError, match="no active key"):
        store.revoke("chat")
    assert store.path.read_bytes() == before


@pytest.mark.parametrize(
    "text",
    ["", "{}", "[]", "null", '{"version": 2, "keys": {}}', '{"version": 1, "keys": {"a": 1}}']
    + [
        json.dumps({"version": 1, "keys": {"a": {"class": c, "serial": s, "verifier": v}}})
        for c, s, v in [("x", 1, None), ("normal", "1", None), ("normal", 1, ""), ("normal", 1, 5)]
    ],
)
def test_a_damaged_file_lets_nobody_in_and_is_kept(
    platform: PrivatePlatform, store: KeyStore, text: str
) -> None:
    keys = KeyAuthenticator(store)
    key = store.create("editor", NORMAL)
    keys.authenticate(key)
    platform.write_private(store.path, text.encode())
    assert refused(keys, key) is ErrorCode.ENGINE_ERROR
    assert keys.is_active("editor")  # A read problem does not cancel running work.
    with pytest.raises(KeyStoreError, match="damaged"):
        store.create("chat", NORMAL)
    assert store.path.read_bytes() == text.encode()


def test_deleting_the_file_revokes_everything(store: KeyStore) -> None:
    keys = KeyAuthenticator(store)
    key = store.create("editor", NORMAL)
    keys.authenticate(key)
    store.path.unlink()
    assert refused(keys, key) is ErrorCode.INVALID_KEY and not keys.is_active("editor")


def test_a_held_lock_refuses_and_then_recovers(
    platform: PrivatePlatform, store: KeyStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(authenticator, "_READ_TIMEOUT_S", 0.05)
    keys = KeyAuthenticator(store)
    key = store.create("editor", NORMAL)
    with locked(platform, store.path), ThreadPoolExecutor(1) as pool:
        assert pool.submit(refused, keys, key).result() is ErrorCode.ENGINE_ERROR
    assert keys.authenticate(key).client_id == "editor"


@pytest.mark.skipif(sys.platform == "win32", reason="no Windows access lists until WP-18")
def test_sec_03_a_key_file_open_to_others_is_not_trusted(store: KeyStore) -> None:
    key = store.create("editor", NORMAL)
    store.path.chmod(0o644)
    assert refused(KeyAuthenticator(store), key) is ErrorCode.ENGINE_ERROR
    with pytest.raises(KeyStoreError, match="only you"):
        store.create("chat", NORMAL)


@pytest.mark.skipif(sys.platform == "win32", reason="making links needs a special right")
def test_a_linked_key_file_is_not_followed(store: KeyStore, tmp_path: Path) -> None:
    target = tmp_path / "elsewhere"
    store.path.parent.mkdir(parents=True)
    store.path.symlink_to(target)
    with pytest.raises(KeyStoreError, match="not a link") as caught:
        store.create("editor", NORMAL)
    assert str(tmp_path) not in str(caught.value) and not target.exists()
