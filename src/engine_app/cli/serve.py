"""`engine serve ALIAS`: run the service in the foreground."""

import socket
import sys
from pathlib import Path
from typing import Annotated

import typer

from engine_app.cli import wiring

LOOPBACK = "127.0.0.1"


def port_is_free(port: int) -> bool:
    """True if a server could listen on this loopback port now."""
    with socket.socket() as probe:
        probe.settimeout(1)
        # Another program may listen on all addresses, which binding does not always notice.
        if probe.connect_ex((LOOPBACK, port)) == 0:
            return False
    with socket.socket() as probe:
        if sys.platform == "win32":
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        else:
            # Connections of an earlier run may linger. They do not stop a server either.
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind((LOOPBACK, port))
        except OSError:
            return False
    return True


def register(app: typer.Typer) -> None:
    @app.command()
    def serve(
        alias: Annotated[
            str | None,
            typer.Argument(help="Model to serve. Default: the models in the settings."),
        ] = None,
        port: Annotated[int | None, typer.Option(min=1, max=65535, help="Default: 9000.")] = None,
        budget: Annotated[
            str | None, typer.Option(help="Memory budget: auto or whole MiB.")
        ] = None,
        config: Annotated[Path | None, typer.Option(help="Settings file to use.")] = None,
        backend: Annotated[
            str | None, typer.Option(help="mlx or llamacpp. Default: what this computer uses.")
        ] = None,
    ) -> None:
        """Run the service in the foreground. Stop it with Ctrl-C."""
        options = wiring.ServeOptions(alias, port, budget, config, backend)
        try:
            wiring.serve(options)
        except wiring.SetupProblem as problem:
            typer.echo(str(problem), err=True)
            raise typer.Exit(2) from None
