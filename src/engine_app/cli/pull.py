"""`engine pull ALIAS`."""

import sys
from typing import Annotated

import typer

from engine_app.catalog import default_backend

from .catalog import open_catalog, plain_errors


def register(app: typer.Typer) -> None:
    @app.command()
    def pull(
        alias: Annotated[str, typer.Argument(help="Name from engine catalog.")],
        backend: Annotated[
            str, typer.Option(help="mlx or llamacpp. Default: what this computer uses.")
        ] = "",
    ) -> None:
        """Download and verify a model. Checks and repairs one that is installed."""
        with plain_errors(), typer.progressbar(length=1, file=sys.stderr) as bar:

            def progress(done: int, total: int) -> None:
                bar.length = total
                bar.update(done - bar.pos)

            def waiting() -> None:
                typer.echo("Another process is busy with this model. Waiting.", err=True)

            model = open_catalog().pull(alias, backend or default_backend(), progress, waiting)
        typer.echo(f"{model.alias} is ready for {model.backend}.")
