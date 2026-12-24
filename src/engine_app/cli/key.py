"""`engine key`: who may use the service. Keys go to standard output, all else to error."""

from collections.abc import Callable
from typing import Annotated

import typer

from engine_app import discovery
from engine_app.contracts.enums import ServiceClass
from engine_app.gateway.auth.store import KeyStore, KeyStoreError

_ONCE = "This key is shown only now. Store it in a safe place."


def _store() -> KeyStore:
    problems = []
    for name, plugin in discovery.platforms().items():
        if name == "fake":
            continue
        found = plugin.probe()
        if found.ok:
            return KeyStore(plugin.create())
        problems.append(f"{name}: {found.reason}")
    raise KeyStoreError(f"This system is not supported ({'; '.join(problems) or 'none found'}).")


def _run[T](action: Callable[[KeyStore], T]) -> T:
    try:
        return action(_store())
    except KeyStoreError as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(1) from None


def register(app: typer.Typer) -> None:
    keys = typer.Typer(no_args_is_help=True, help="Manage access keys.")
    app.add_typer(keys, name="key")

    @keys.command()
    def create(
        name: Annotated[str, typer.Argument(help="Name of the client.")],
        service_class: Annotated[ServiceClass, typer.Option("--class", help="Urgency.")],
    ) -> None:
        """Create a key for one client and show it once."""
        typer.echo(_run(lambda store: store.create(name, service_class)))
        typer.echo(_ONCE, err=True)

    @keys.command()
    def revoke(name: Annotated[str, typer.Argument(help="Name of the client.")]) -> None:
        """Revoke a key. A running service stops its work too."""
        _run(lambda store: store.revoke(name))
        typer.echo(f"The key {name} is revoked.", err=True)

    @keys.command("show-admin")
    def show_admin() -> None:
        """Create the operator key and show it, the first time only."""
        key = _run(lambda store: store.create_admin())
        if key is None:
            typer.echo(
                "The operator key was already shown. Only a verifier is stored, so it cannot "
                "be shown again. If you lost it, run `engine key reset-admin`.",
                err=True,
            )
            raise typer.Exit(1)
        typer.echo(key)
        typer.echo(_ONCE, err=True)

    @keys.command("reset-admin")
    def reset_admin() -> None:
        """Replace the operator key and show the new one once."""
        typer.echo(_run(lambda store: store.reset_admin()))
        typer.echo(f"{_ONCE} The old operator key no longer works.", err=True)
