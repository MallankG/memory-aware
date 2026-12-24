"""Checks bearer keys against the key file, which other processes may change."""

import hmac
import threading

from engine_app.contracts.errors import ApiError, ErrorCode
from engine_app.contracts.gateway import Principal

from .store import ADMIN, Entries, KeyStore, KeyStoreError, client_id_of, make_verifier

_READ_TIMEOUT_S = 0.5
"""Short, because the gateway may answer nobody else meanwhile."""

type _Stamp = tuple[int, int, int] | None


class KeyAuthenticator:
    """The Authenticator of the gateway. Safe to use from several threads."""

    def __init__(self, store: KeyStore) -> None:
        self._store = store
        self._known: tuple[_Stamp, Entries] = (None, {})
        """Replaced as one value, so no thread sees a new stamp with old entries."""
        self._reloading = threading.Lock()

    def authenticate(self, token: str | None) -> Principal:
        if not token:
            raise _refused()
        try:
            entries = self._current()
        except KeyStoreError:
            raise ApiError(
                ErrorCode.ENGINE_ERROR,
                "The service cannot read its key file. `engine key show-admin` says why.",
            ) from None
        given = make_verifier(token)
        found = None
        for name, entry in entries.items():  # Always all of them, so time reveals nothing.
            if hmac.compare_digest(entry.verifier or "", given):
                found = Principal(client_id_of(name, entry), entry.service_class, name == ADMIN)
        if found is None:
            raise _refused()
        return found

    def is_active(self, client_id: str) -> bool:
        """If the file cannot be read, the last known answer stands.

        A short read problem must not cancel everyone's work. No new request is let in
        meanwhile, because authenticate() refuses.
        """
        try:
            entries = self._current()
        except KeyStoreError:
            _, entries = self._known
        return any(
            entry.verifier is not None and client_id_of(name, entry) == client_id
            for name, entry in entries.items()
        )

    def _current(self) -> Entries:
        stamp, entries = self._known
        if self._stamp() == stamp:
            return entries
        # One thread reloads. The others wait for it instead of queuing for the file.
        if not self._reloading.acquire(timeout=_READ_TIMEOUT_S):
            raise KeyStoreError("The key file is busy.")
        try:
            stamp, entries = self._known
            now = self._stamp()
            if now != stamp:
                # Taken before reading, so a change in between is noticed the next time.
                entries = self._store.read(_READ_TIMEOUT_S)
                self._known = (now, entries)
            return entries
        finally:
            self._reloading.release()

    def _stamp(self) -> _Stamp:
        """Changes whenever the file is replaced."""
        try:
            info = self._store.path.stat()
        except FileNotFoundError:
            return None
        except OSError as error:
            raise KeyStoreError(f"The key file cannot be read ({type(error).__name__}).") from None
        return info.st_ino, info.st_mtime_ns, info.st_size


def _refused() -> ApiError:
    return ApiError(ErrorCode.INVALID_KEY, "The key is missing or not valid.")
