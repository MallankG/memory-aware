"""`engine list`."""

import typer

from .catalog import mib, open_catalog


def register(app: typer.Typer) -> None:
    @app.command("list")
    def list_models() -> None:
        """List the installed models."""
        found = open_catalog().installed()
        if not found:
            typer.echo("No model is installed. See: engine catalog")
            return
        for copy in found:
            state = "ready" if copy.ready else "changed or out of date, run engine pull to repair"
            typer.echo(f"{copy.alias:12} {copy.backend:9} {mib(copy.size):>9}  {state}")
