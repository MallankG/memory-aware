"""`engine catalog`, and what the other model commands share."""

from collections.abc import Iterator
from contextlib import contextmanager

import typer

from engine_app.catalog import CatalogError, ModelCatalog, default_backend
from engine_app.contracts.errors import ApiError
from engine_app.platforms.common.directories import standard_paths


def open_catalog() -> ModelCatalog:
    return ModelCatalog(standard_paths().models)


@contextmanager
def plain_errors() -> Iterator[None]:
    try:
        yield
    except (ApiError, CatalogError) as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(1) from None


def mib(size: int) -> str:
    return f"{size / 1024**2:,.0f} MiB"


def register(app: typer.Typer) -> None:
    @app.command()
    def catalog() -> None:
        """List the models that can be downloaded."""
        typer.echo(
            f"{'ALIAS':12} {'BACKEND':9} {'DOWNLOAD':>9}  {'FORMAT':12} {'LICENSE':11} MODEL"
        )
        for entry in open_catalog().entries:
            for backend, artifact in entry.artifacts.items():
                typer.echo(
                    f"{entry.alias:12} {backend:9} {mib(artifact.size):>9}  "
                    f"{artifact.format:12} {artifact.license:11} {entry.title}"
                )
        for entry in open_catalog().entries:
            for name in entry.other_names:
                typer.echo(f"\n{name} is another name for {entry.alias}.")
        typer.echo(
            f"This computer uses {default_backend()} unless you choose another backend.\n"
            "The formats use different 4-bit methods, so answers can differ slightly between them."
        )
