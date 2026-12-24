"""Fetches one file and accepts it only if size and digest are right."""

import hashlib
import os
import stat
import sys
import urllib.error
import urllib.request
from collections.abc import Callable, Iterator, Mapping
from contextlib import closing, contextmanager
from http.client import HTTPException, HTTPMessage
from pathlib import Path
from typing import IO, Any, BinaryIO, Protocol

from .entries import CatalogFile
from .errors import CatalogError

_CHUNK = 1024 * 1024
_TIMEOUT_S = 30.0
"""For connecting, and for each wait for more data."""


class Response(Protocol):
    status: int

    @property
    def headers(self) -> HTTPMessage: ...

    def read(self, size: int, /) -> bytes: ...

    def close(self) -> None: ...


type OpenUrl = Callable[[str, Mapping[str, str]], Response]
"""Raises OSError or HTTPException. An HTTP error status is a urllib HTTPError."""


class HttpsRedirects(urllib.request.HTTPRedirectHandler):
    """The Hub redirects large files to another host. Never follow that to plain HTTP."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: IO[bytes],
        code: int,
        msg: str,
        headers: HTTPMessage,
        newurl: str,
    ) -> urllib.request.Request | None:
        if not newurl.lower().startswith("https://"):
            raise CatalogError("The server redirected to an address that is not HTTPS.")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def open_https(url: str, headers: Mapping[str, str]) -> Response:
    if not url.startswith("https://"):
        raise CatalogError("Downloads need HTTPS.")
    request = urllib.request.Request(  # noqa: S310
        url, headers={"User-Agent": "memory-aware-engine", **headers}
    )
    opener = urllib.request.build_opener(HttpsRedirects)
    response: Response = opener.open(request, timeout=_TIMEOUT_S)
    return response


class _Unusable(Exception):
    """What was received cannot become the expected file."""


def fetch(
    open_url: OpenUrl, url: str, file: CatalogFile, part: Path, progress: Callable[[int], None]
) -> None:
    """Complete `part`, continuing from what it already holds.

    After a normal return it is the expected file and is on disk. After an interruption it
    keeps what arrived. `progress` gets the number of bytes of this file so far.
    """
    while True:
        resumed = part.exists() and part.stat().st_size > 0
        try:
            _attempt(open_url, url, file, part, progress)
            return
        except _Unusable as error:
            part.unlink()
            # The old part may be to blame, so a file started from zero gets one chance.
            if not resumed:
                raise CatalogError(f"{file.name} was rejected: {error}.") from None


def _attempt(
    open_url: OpenUrl, url: str, file: CatalogFile, part: Path, progress: Callable[[int], None]
) -> None:
    with open_part(part) as out:
        if os.fstat(out.fileno()).st_size > file.size:
            raise _Unusable("it is larger than expected")
        digest, done = hashlib.sha256(), 0
        while chunk := out.read(_CHUNK):
            digest.update(chunk)
            done += len(chunk)
            progress(done)
        if done < file.size:
            with _network(file, resumed=done > 0):
                response = open_url(url, {"Range": f"bytes={done}-"} if done else {})
            with closing(response):
                if done and response.status != 206:  # The server sends the whole file again.
                    out.seek(0)
                    out.truncate()
                    digest, done = hashlib.sha256(), 0
                _check_headers(response, file, done)
                while True:
                    with _network(file):
                        chunk = response.read(_CHUNK)
                    if not chunk:
                        break
                    if done + len(chunk) > file.size:
                        raise _Unusable("it is larger than expected")
                    out.write(chunk)
                    digest.update(chunk)
                    done += len(chunk)
                    progress(done)
            if done < file.size:
                raise _interrupted(file)
        if digest.hexdigest() != file.sha256:
            raise _Unusable("its content is not what the catalog expects")
        flush_to_disk(out)


def _check_headers(response: Response, file: CatalogFile, done: int) -> None:
    if done:
        span = f"bytes {done}-{file.size - 1}/{file.size}"
        if response.headers.get("Content-Range", "").strip() != span:
            raise _Unusable("the server sent another part than requested")
    length = response.headers.get("Content-Length")
    if length is not None and length.strip() != str(file.size - done):
        raise _Unusable("the server offers a file of another size")


@contextmanager
def _network(file: CatalogFile, resumed: bool = False) -> Iterator[None]:
    try:
        yield
    except urllib.error.HTTPError as error:
        error.close()
        if error.code == 416 and resumed:
            raise _Unusable("the server cannot continue it") from None
        if error.code == 429:
            raise CatalogError("The server is busy (status 429). Try again later.") from None
        raise CatalogError(f"The server refused {file.name} (status {error.code}).") from None
    except (OSError, HTTPException):
        raise _interrupted(file) from None


def _interrupted(file: CatalogFile) -> CatalogError:
    return CatalogError(
        f"The download of {file.name} was interrupted. Run the same command again to continue."
    )


def open_part(path: Path) -> BinaryIO:
    """Open for reading and adding, creating a private file if there is none."""
    flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
    out = os.fdopen(os.open(path, flags, 0o600), "r+b")
    if not stat.S_ISREG(os.fstat(out.fileno()).st_mode):
        out.close()
        raise CatalogError("The download folder holds something that is not a file.")
    return out


def flush_to_disk(file: IO[Any]) -> None:
    file.flush()
    if sys.platform == "darwin":
        import fcntl

        try:  # On macOS, fsync leaves data in the drive's own cache.
            fcntl.fcntl(file.fileno(), fcntl.F_FULLFSYNC)
            return
        except OSError:  # Not every file system can do this.
            pass
    os.fsync(file.fileno())


def has_digest(path: Path, file: CatalogFile, progress: Callable[[int], None]) -> bool:
    """Read a whole file and compare it."""
    if path.stat().st_size != file.size:
        return False
    digest, done = hashlib.sha256(), 0
    with path.open("rb") as source:
        while chunk := source.read(_CHUNK):
            digest.update(chunk)
            done += len(chunk)
            progress(done)
    return digest.hexdigest() == file.sha256
