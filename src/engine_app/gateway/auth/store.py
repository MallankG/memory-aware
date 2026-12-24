"""The key file. It holds verifiers, never keys."""

import hashlib
import json
import re
import secrets
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path

from engine_app.config.private_files import locked
from engine_app.config.secret_text import KEY_PREFIX
from engine_app.contracts.enums import ServiceClass
from engine_app.contracts.platform import Platform

ADMIN = "operator"
"""Name of the operator's entry. No client may use it."""

_VERSION = 1
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")
_VERIFIER = re.compile(r"[0-9a-f]{64}")


class KeyStoreError(Exception):
    """Safe to show. Holds no key and no path."""


@dataclass(frozen=True, slots=True)
class Entry:
    service_class: ServiceClass
    serial: int
    """Counts the keys this name has had. A revoked name stays in the file for this."""
    verifier: str | None = field(repr=False)
    """None once revoked."""


type Entries = dict[str, Entry]


def make_verifier(key: str) -> str:
    # Keys are 256 random bits, so nothing is gained from a slow hash.
    return hashlib.sha256(key.encode("utf-8", "surrogatepass")).hexdigest()


def client_id_of(name: str, entry: Entry) -> str:
    """Differs for every key a name has had.

    Otherwise a quick revoke and create would leave the work of the old key running,
    because the gateway would still see an active client.
    """
    return name if entry.serial == 1 else f"{name}#{entry.serial}"


class KeyStore:
    def __init__(self, platform: Platform) -> None:
        self._platform = platform
        self.path: Path = platform.paths().data / "keys.json"

    def read(self, timeout_s: float = 10.0) -> Entries:
        """Raises KeyStoreError. A file that does not exist holds no keys."""
        try:
            if not self.path.parent.is_dir():
                return {}
            with locked(self._platform, self.path, timeout_s):
                return self._load()
        except OSError as error:
            raise KeyStoreError(f"The key file cannot be read ({type(error).__name__}).") from None

    def create(self, name: str, service_class: ServiceClass) -> str:
        """Return the new key. It cannot be read again later."""
        _check_name(name)

        def add(entries: Entries) -> str:
            old = entries.get(name)
            if old is not None and old.verifier is not None:
                raise KeyStoreError(f"A key named {name} already exists. Revoke it first.")
            return _issue(entries, name, service_class)

        return self._change(add)

    def revoke(self, name: str) -> None:
        _check_name(name)

        def remove(entries: Entries) -> None:
            old = entries.get(name)
            if old is None or old.verifier is None:
                raise KeyStoreError(f"There is no active key named {name}.")
            entries[name] = replace(old, verifier=None)

        self._change(remove)

    def create_admin(self) -> str | None:
        """Return a new operator key, or None if there already is one."""

        def add(entries: Entries) -> str | None:
            return None if ADMIN in entries else _issue(entries, ADMIN, ServiceClass.INTERACTIVE)

        return self._change(add)

    def reset_admin(self) -> str:
        """Replace the operator key. The old one stops working."""
        return self._change(lambda entries: _issue(entries, ADMIN, ServiceClass.INTERACTIVE))

    def _change[T](self, change: Callable[[Entries], T]) -> T:
        try:
            with locked(self._platform, self.path):
                entries = self._load()
                before = dict(entries)
                result = change(entries)
                if entries != before:
                    self._platform.write_private(self.path, _encode(entries))
                return result
        except OSError as error:
            raise KeyStoreError(
                f"The key file cannot be changed ({type(error).__name__}). It must be a normal "
                "file, not a link, and no other command may be holding it."
            ) from None

    def _load(self) -> Entries:
        try:
            data = self.path.read_bytes()
        except FileNotFoundError:
            return {}
        # Someone who can write this file can give themselves access.
        if not self._platform.is_private(self.path):
            raise KeyStoreError("The key file must be a normal file that only you can open.")
        return _decode(data)


def _check_name(name: str) -> None:
    # The name is not repeated, because it may be a key pasted by mistake.
    if not _NAME.fullmatch(name) or name.startswith(KEY_PREFIX):
        raise KeyStoreError(
            "A name is 1 to 64 letters, digits, dots, dashes or underscores. It is not the key."
        )
    if name.lower() == ADMIN:
        raise KeyStoreError(f"The name {ADMIN} is reserved. See `engine key reset-admin`.")


def _issue(entries: Entries, name: str, service_class: ServiceClass) -> str:
    old = entries.get(name)
    key = KEY_PREFIX + secrets.token_urlsafe(32)
    entries[name] = Entry(service_class, old.serial + 1 if old else 1, make_verifier(key))
    return key


def _encode(entries: Entries) -> bytes:
    keys = {
        name: {"class": e.service_class.value, "serial": e.serial, "verifier": e.verifier}
        for name, e in sorted(entries.items())
    }
    return json.dumps({"version": _VERSION, "keys": keys}, indent=2).encode()


def _decode(data: bytes) -> Entries:
    try:
        document = json.loads(data)
        if document["version"] != _VERSION:
            raise ValueError
        entries = {}
        for name, item in document["keys"].items():
            serial, verifier = item["serial"], item["verifier"]
            if not _NAME.fullmatch(name) or type(serial) is not int or serial < 1:
                raise ValueError
            if verifier is not None and not _VERIFIER.fullmatch(verifier):
                raise ValueError
            entries[name] = Entry(ServiceClass(item["class"]), serial, verifier)
        return entries
    except (ValueError, KeyError, TypeError, AttributeError, RecursionError):
        raise KeyStoreError("The key file is damaged or from a newer version.") from None
