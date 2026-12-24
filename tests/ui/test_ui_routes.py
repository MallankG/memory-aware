import re
from collections.abc import AsyncIterator
from importlib import resources
from pathlib import Path

import httpx
import pytest

from engine_app.contracts.requests import ModelRef
from engine_app.gateway.factory import create_app
from engine_app.gateway.fake import fake_context
from engine_app.platforms.fake.clock import FakeClock

STATIC = resources.files("engine_app.ui") / "static"
CONTROLS = resources.files("engine_app.ui.controls")
TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".svg": "image/svg+xml",
}


@pytest.fixture
async def client() -> AsyncIterator[httpx.AsyncClient]:
    app = create_app(fake_context(FakeClock(), ModelRef("coder", "fake", Path("x"), "0")))
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:9000") as http:
        yield http


def paths() -> dict[str, str]:
    """Every file in the folder and the address it must have."""
    names = [item.name for item in STATIC.iterdir()]
    page = {name: "/" if name == "index.html" else f"/ui/{name}" for name in names}
    controls = [item.name for item in CONTROLS.iterdir() if item.name.endswith((".js", ".css"))]
    assert not set(controls) & set(page)
    return page | {name: f"/ui/controls/{name}" for name in controls}


def content(name: str) -> bytes:
    return (CONTROLS if name.startswith("controls.") else STATIC).joinpath(name).read_bytes()


async def test_ui_01_every_file_is_served_without_a_key(client: httpx.AsyncClient) -> None:
    assert "index.html" in paths()
    for name, path in paths().items():
        response = await client.get(path)
        assert response.status_code == 200, path
        assert response.content == content(name)
        assert response.headers["content-type"] == TYPES[Path(name).suffix]


async def test_ui_01_security_headers_on_every_file(client: httpx.AsyncClient) -> None:
    for path in paths().values():
        headers = (await client.get(path)).headers
        policy = headers["content-security-policy"].split("; ")
        assert "default-src 'none'" in policy
        assert "script-src 'self'" in policy
        assert "style-src 'self'" in policy
        assert "frame-ancestors 'none'" in policy
        assert "form-action 'none'" in policy
        assert "unsafe" not in headers["content-security-policy"]
        assert headers["x-content-type-options"] == "nosniff"
        assert headers["referrer-policy"] == "no-referrer"
        assert headers["cache-control"] == "no-cache"


@pytest.mark.parametrize(
    "path",
    [
        "/ui/",
        "/ui/routes.py",
        "/ui/index.html",
        "/ui/../routes.py",
        "/ui/%2e%2e/routes.py",
        "/ui/..%2froutes.py",
        "/ui/..%5croutes.py",
        "/ui//etc/passwd",
        "/ui/static/app.js",
    ],
)
async def test_ui_01_only_fixed_names_are_served(client: httpx.AsyncClient, path: str) -> None:
    assert (await client.get(path)).status_code == 404


async def test_ui_01_page_uses_nothing_external_and_nothing_inline(
    client: httpx.AsyncClient,
) -> None:
    html = (await client.get("/")).text
    links = re.findall(r'(?:src|href)="([^"#]+)"', html)
    assert links and set(links) <= set(paths().values())
    assert not re.search(r"<style|\sstyle=|\son\w+=|<script(?![^>]*\ssrc=)", html)
    for name, path in paths().items():
        text = (await client.get(path)).text
        if name.endswith(".js"):
            assert set(re.findall(r'from "\./([^"]+)"', text)) <= set(paths())
            assert set(re.findall(r'from "(/[^"]+)"', text)) <= set(paths().values())
            assert "http" not in text
        if name.endswith(".css"):
            assert "url(" not in text and "@import" not in text


async def test_ui_01_keys_cannot_reach_an_address_or_storage(client: httpx.AsyncClient) -> None:
    html = (await client.get("/")).text
    assert not re.search(r"<(?:input|textarea|button|form)[^>]*\s(?:name|action|method)=", html)
    for path in paths().values():
        text = (await client.get(path)).text
        for word in ("localStorage", "sessionStorage", "indexedDB", "cookie", "console."):
            assert word not in text
        for sink in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write"):
            assert sink not in text
