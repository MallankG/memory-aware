"""Entry point of the `engine` command."""

import typer

from engine_app.discovery import command_registrars


def build_app() -> typer.Typer:
    app = typer.Typer(name="engine", no_args_is_help=True, add_completion=False)

    @app.callback()
    def root() -> None:
        """Memory-aware local inference service."""

    for register in command_registrars():
        register(app)
    return app


def main() -> None:
    build_app()()
