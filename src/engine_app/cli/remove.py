"""`engine remove ALIAS`."""

from typing import Annotated

import typer

from .catalog import open_catalog, plain_errors


def register(app: typer.Typer) -> None:
    @app.command()
    def remove(
        alias: Annotated[str, typer.Argument(help="Name from engine list.")],
        backend: Annotated[
            str, typer.Option(help="mlx or llamacpp. Default: every installed copy.")
        ] = "",
    ) -> None:
        """Delete a model and its unfinished downloads."""
        with plain_errors():
            removed = open_catalog().remove(alias, backend or None)
        if not removed:
            typer.echo(f"{alias} is not installed.", err=True)
            raise typer.Exit(1)
        typer.echo(f"Removed {alias} ({', '.join(removed)}).")
