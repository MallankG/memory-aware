import socket

import pytest
from typer.testing import CliRunner

from engine_app.cli import wiring
from engine_app.cli.main import build_app
from engine_app.cli.serve import port_is_free


def test_options_pass_through(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[wiring.ServeOptions] = []

    def serve(options: wiring.ServeOptions) -> None:
        seen.append(options)

    monkeypatch.setattr(wiring, "serve", serve)
    result = CliRunner().invoke(build_app(), ["serve", "coder", "--port", "9100"])
    assert result.exit_code == 0
    assert seen == [wiring.ServeOptions("coder", port=9100)]


def test_a_setup_problem_is_shown_without_a_traceback(monkeypatch: pytest.MonkeyPatch) -> None:
    def serve(options: wiring.ServeOptions) -> None:
        raise wiring.SetupProblem("Port 9000 is in use. Choose another with --port.")

    monkeypatch.setattr(wiring, "serve", serve)
    result = CliRunner().invoke(build_app(), ["serve", "coder"])
    assert result.exit_code == 2 and result.stderr.startswith("Port 9000 is in use")


def test_a_listener_on_all_addresses_blocks_the_port() -> None:
    with socket.socket() as server:
        server.bind(("0.0.0.0", 0))
        server.listen()
        port = server.getsockname()[1]
        assert not port_is_free(port)
    assert port_is_free(port)
