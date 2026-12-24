"""The status page: fixed files, no data. The page fetches data with a key the user types."""

from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import Response

_FOLDER = Path(__file__).parent / "static"
_FILES = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/ui/style.css": ("style.css", "text/css; charset=utf-8"),
    "/ui/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/ui/dom.js": ("dom.js", "text/javascript; charset=utf-8"),
    "/ui/playground.js": ("playground.js", "text/javascript; charset=utf-8"),
    "/ui/poller.js": ("poller.js", "text/javascript; charset=utf-8"),
    "/ui/sse.js": ("sse.js", "text/javascript; charset=utf-8"),
    "/ui/status.js": ("status.js", "text/javascript; charset=utf-8"),
    "/ui/icon.svg": ("icon.svg", "image/svg+xml"),
}
HEADERS = {
    "Content-Security-Policy": "; ".join(
        (
            "default-src 'none'",
            "script-src 'self'",
            "style-src 'self'",
            "img-src 'self'",
            "connect-src 'self'",
            "base-uri 'none'",
            "form-action 'none'",
            "frame-ancestors 'none'",
            # The browser itself then refuses text used as HTML.
            "require-trusted-types-for 'script'",
            "trusted-types 'none'",
        )
    ),
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    # An updated service must not run with an older script from the browser cache.
    "Cache-Control": "no-cache",
}


def register(app: FastAPI) -> None:
    for path, (name, media_type) in _FILES.items():
        _serve(app, path, (_FOLDER / name).read_bytes(), media_type)


def _serve(app: FastAPI, path: str, body: bytes, media_type: str) -> None:
    # One route per file, so a request can never choose a path on disk.
    @app.get(path, include_in_schema=False)
    async def static_file() -> Response:
        return Response(body, headers={**HEADERS, "Content-Type": media_type})
