from pathlib import Path

import pytest
from config.private_platform import PrivatePlatform
from typer.testing import CliRunner, Result

from engine_app import discovery
from engine_app.cli.main import build_app
from engine_app.contracts.backend import Availability
from engine_app.contracts.enums import ServiceClass
from engine_app.contracts.errors import ApiError
from engine_app.contracts.gateway import Principal
from engine_app.contracts.platform import PlatformPlugin
from engine_app.gateway.auth.authenticator import KeyAuthenticator
from engine_app.gateway.auth.store import KeyStore


@pytest.fixture
def keys(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> KeyAuthenticator:
    """The keys as a running gateway sees them."""
    root = tmp_path / "root"

    def create(*, separate_gpu: bool = False) -> PrivatePlatform:
        return PrivatePlatform(root)

    plugin = PlatformPlugin("test", lambda: Availability(True), create)
    monkeypatch.setattr(discovery, "platforms", lambda: {"test": plugin})
    return KeyAuthenticator(KeyStore(PrivatePlatform(root)))


def engine(*arguments: str) -> Result:
    return CliRunner().invoke(build_app(), ["key", *arguments])


def test_sec_02_create_shows_the_key_once_and_alone(keys: KeyAuthenticator) -> None:
    result = engine("create", "review", "--class", "background")
    assert result.exit_code == 0 and result.stdout.count("\n") == 1
    key = result.stdout.strip()
    assert keys.authenticate(key) == Principal("review", ServiceClass.BACKGROUND)
    assert key not in result.stderr and "only now" in result.stderr
    again = engine("create", "review", "--class", "background")
    assert again.exit_code == 1 and again.stdout == "" and "already exists" in again.stderr


def test_sec_03_revoke(keys: KeyAuthenticator) -> None:
    key = engine("create", "editor", "--class", "interactive").stdout.strip()
    keys.authenticate(key)
    assert engine("revoke", "editor").exit_code == 0
    assert not keys.is_active("editor")
    with pytest.raises(ApiError):
        keys.authenticate(key)
    assert engine("revoke", "editor").exit_code == 1


def test_sec_03_the_operator_key_is_shown_once(keys: KeyAuthenticator) -> None:
    first = engine("show-admin")
    assert first.exit_code == 0 and keys.authenticate(first.stdout.strip()).is_operator
    second = engine("show-admin")
    assert second.exit_code == 1 and second.stdout == "" and "reset-admin" in second.stderr
    third = engine("reset-admin")
    assert third.exit_code == 0 and keys.authenticate(third.stdout.strip()).is_operator
    with pytest.raises(ApiError):
        keys.authenticate(first.stdout.strip())


def test_a_pasted_key_is_not_repeated(keys: KeyAuthenticator) -> None:
    key = engine("create", "editor", "--class", "normal").stdout.strip()
    result = engine("revoke", key)
    assert result.exit_code == 1 and key not in result.output


def test_class_is_required_and_checked(keys: KeyAuthenticator) -> None:
    assert engine("create", "editor").exit_code == 2
    assert engine("create", "editor", "--class", "urgent").exit_code == 2


def test_an_unsupported_system_is_explained(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = discovery.platforms()["fake"]
    other = PlatformPlugin("other", lambda: Availability(False, "needs a moon"), fake.create)
    monkeypatch.setattr(discovery, "platforms", lambda: {"fake": fake, "other": other})
    result = engine("show-admin")
    assert result.exit_code == 1 and "other: needs a moon" in result.stderr
