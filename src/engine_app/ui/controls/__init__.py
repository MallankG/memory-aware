"""Live controls for the status page: a script and a style sheet. See controls.js.

The files hold no data, so they need no key. The routes behind the buttons do.
"""

from importlib.resources import files

from fastapi import FastAPI, Response

from engine_app.ui.routes import HEADERS

PREFIX = "/ui/controls"
_TYPES = {
    "controls.js": "text/javascript; charset=utf-8",
    "controls.css": "text/css; charset=utf-8",
}


def register(app: FastAPI) -> None:
    """Called with the control routes, so the files are there whenever the routes are."""

    def serve(name: str, kind: str) -> None:
        body = files(__name__).joinpath(name).read_bytes()

        @app.get(f"{PREFIX}/{name}")
        async def asset() -> Response:
            return Response(body, headers={**HEADERS, "Content-Type": kind})

    for name, kind in _TYPES.items():
        serve(name, kind)
