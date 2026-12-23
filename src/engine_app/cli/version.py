"""`engine version`."""

import typer

from engine_app import __version__


def register(app: typer.Typer) -> None:
    @app.command()
    def version() -> None:
        """Print the installed version."""
        typer.echo(__version__)
