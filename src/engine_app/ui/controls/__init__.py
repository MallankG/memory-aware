"""Live controls for the status page: a script and a style sheet. See controls.js.

The files hold no data, so they need no key. The routes behind the buttons do.
"""

from importlib.resources import files

from fastapi import FastAPI, Response

PREFIX = "/ui/controls"
_TYPES = {"controls.js": "text/javascript", "controls.css": "text/css"}


def register(app: FastAPI) -> None:
    """Called with the control routes, so the files are there whenever the routes are."""

    def serve(name: str, kind: str) -> None:
        body = files(__name__).joinpath(name).read_bytes()

        @app.get(f"{PREFIX}/{name}")
        async def asset() -> Response:
            return Response(
                body,
                media_type=kind,
                headers={"X-Content-Type-Options": "nosniff", "Cache-Control": "no-cache"},
            )

    for name, kind in _TYPES.items():
        serve(name, kind)
