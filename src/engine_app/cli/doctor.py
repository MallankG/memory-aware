"""`engine doctor`: check this machine and say what to do about each problem."""

import asyncio
import http.client
import json
import secrets
import shutil
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal

import typer

from engine_app import discovery
from engine_app.catalog import ModelCatalog
from engine_app.cli import wiring
from engine_app.cli.serve import LOOPBACK, port_is_free
from engine_app.config.errors import SettingsError
from engine_app.config.settings import load_settings, settings_path
from engine_app.contracts.backend import BackendPlugin
from engine_app.contracts.enums import PressureLevel
from engine_app.contracts.memory import MIB
from engine_app.contracts.platform import Platform, PlatformPlugin, PressureEvent
from engine_app.contracts.requests import Settings
from engine_app.gateway.auth.store import ADMIN, KeyStore, KeyStoreError
from engine_app.worker.calibration import CalibrationStore, calibration_source, device_of

GIB = 1024 * MIB
DISK_LOW = 10 * GIB
"""Room for the default model, which is about 4 GiB, while an older copy still exists."""
DISK_FULL = 2 * GIB
"""Less than the smallest model needs while it downloads."""
FIRST_SIGNAL_S = 5.0
PROBE_FILE = ".doctor-"

type Outcome = Literal["ok", "warning", "problem"]


@dataclass(frozen=True, slots=True)
class Result:
    outcome: Outcome
    found: str
    advice: str = ""
    """What to do. Required unless the outcome is ok."""


type Check = tuple[str, Callable[[], Result]]


def check_system(plugins: Mapping[str, PlatformPlugin]) -> Result:
    reasons = []
    for name, plugin in plugins.items():
        if name == "fake":
            continue
        probe = plugin.probe()
        if probe.ok:
            return Result("ok", f"{name} is supported")
        reasons.append(f"{name}: {probe.reason}")
    return Result(
        "problem",
        "; ".join(reasons) or "no adapter for this system is installed",
        "Use a supported system: macOS 15 or newer on Apple silicon, or 64-bit Linux or Windows 11.",
    )


def check_backends(plugins: Mapping[str, BackendPlugin]) -> Result:
    refused = []
    for name, plugin in plugins.items():
        if name == "fake":
            continue
        probe = plugin.probe()
        if probe.ok and probe.reason:
            return Result(
                "warning",
                f"{name} works, but {probe.reason}",
                "Fine for development. Use a machine with a supported GPU for real work.",
            )
        if probe.ok:
            return Result("ok", f"{name} is ready")
        refused.append(f"{name}: {probe.reason}")
    return Result(
        "problem",
        "; ".join(refused) or "no model library is installed",
        "Install the program again. In a source checkout, run uv sync with --extra mlx on a Mac, "
        "or with --extra llamacpp on Linux and Windows.",
    )


def check_memory(platform: Platform) -> Result:
    reading = platform.read_memory()
    parts, low, missing = [], False, reading.process_bytes is None
    for pool in platform.pools():
        available = reading.available.get(pool.id)
        if available is None:
            missing = True
            parts.append(f"{pool.id}: {pool.total // MIB:,} MiB in total, available unknown")
            continue
        low |= available * 100 < pool.total * platform.pressure_marks().low
        parts.append(f"{pool.id}: {available // MIB:,} of {pool.total // MIB:,} MiB are available")
    found = "; ".join(parts)
    if missing:
        return Result(
            "warning",
            f"{found}. Some memory readings are missing",
            "The service will be careful and slow down. Restart the machine if this stays.",
        )
    if low:
        return Result("warning", found, "Close other programs before you start the service.")
    return Result("ok", found)


def check_pressure(platform: Platform, timeout_s: float = FIRST_SIGNAL_S) -> Result:
    if platform.pressure_source == "estimated":
        return Result(
            "warning",
            "there is no pressure signal, so pressure is estimated from available memory",
            "The service works without it. In a source checkout on a Mac, build the helper: "
            "native/macos/build.sh",
        )
    level = asyncio.run(_first_level(platform, timeout_s))
    if level is None:
        return Result(
            "warning",
            "the pressure helper is installed but gives no signal",
            "Install the program again, or in a source checkout run native/macos/build.sh. Until "
            "then the service slows down.",
        )
    if level is not PressureLevel.NORMAL:
        return Result(
            "warning",
            f"the system reports {level} memory pressure",
            "Close other programs before you start the service.",
        )
    return Result("ok", "the system reports normal memory pressure")


async def _first_level(platform: Platform, timeout_s: float) -> PressureLevel | None:
    async def first() -> PressureEvent | None:
        return await anext(aiter(platform.pressure_events()), None)

    try:
        event = await asyncio.wait_for(first(), timeout_s)
    except TimeoutError:
        return None
    finally:
        # Ends the helper process, which would otherwise wait for its next reader.
        await asyncio.get_running_loop().shutdown_asyncgens()
    return None if event is None else event.level


def check_private_files(platform: Platform) -> Result:
    """Write, check and delete one empty file where the service keeps its data."""
    file = platform.paths().data / f"{PROBE_FILE}{secrets.token_hex(8)}"
    advice = "Check that your user owns the data folder of the service and may write to it."
    try:
        platform.write_private(file, b"")
        private = platform.is_private(file)
    except OSError as error:
        return Result("problem", f"cannot write a private file ({type(error).__name__})", advice)
    finally:
        with suppress(OSError):
            file.unlink(missing_ok=True)
    if not private:
        return Result(
            "problem",
            "other users of this machine could read the files of the service",
            "Move your user folder to a disk that supports file permissions.",
        )
    return Result("ok", "files are readable by you only")


def check_disk(
    models: Path, free_bytes: Callable[[Path], int] = lambda path: shutil.disk_usage(path).free
) -> Result:
    folder = next(p for p in (models, *models.parents) if p.exists())
    free = free_bytes(folder)
    found = f"{free / GIB:,.1f} GiB are free for models"
    advice = "Free some space. The default model needs about 4 GiB."
    if free < DISK_FULL:
        return Result("problem", found, advice)
    return Result("warning", found, advice) if free < DISK_LOW else Result("ok", found)


def check_port(port: int) -> Result:
    if port_is_free(port):
        return Result("ok", f"port {port} is free")
    if _is_engine(port):
        return Result("ok", f"a service of this program is running on port {port}")
    return Result(
        "problem",
        f"another program uses port {port}",
        "Stop that program, or choose another port in the settings or with --port.",
    )


def _is_engine(port: int) -> bool:
    connection = http.client.HTTPConnection(LOOPBACK, port, timeout=2)
    try:
        connection.request("GET", "/healthz")
        response = connection.getresponse()
        return response.status == 200 and json.loads(response.read(1000)) == {"status": "ok"}
    except (OSError, http.client.HTTPException, ValueError):
        return False
    finally:
        connection.close()


def check_settings(platform: Platform) -> Result:
    try:
        # A file without a model is fine, because `engine serve` names one.
        _settings(platform)
    except SettingsError as error:
        return Result("problem", str(error), "Correct the settings file or the environment.")
    return Result("ok", "the settings are valid")


def _settings(platform: Platform) -> Settings:
    return load_settings(settings_path(platform), platform.pools(), overrides={"model": "any"})


def check_keys(store: KeyStore) -> Result:
    try:
        entries = store.read()
    except KeyStoreError as error:
        return Result("problem", str(error), "Restore the file, or delete it and make new keys.")
    active = [name for name, entry in entries.items() if entry.verifier and name != ADMIN]
    if not active:
        return Result(
            "warning",
            "no client has a key",
            "Create one: engine key create NAME --class interactive",
        )
    return Result("ok", f"{len(active)} active client key{'s' if len(active) > 1 else ''}")


def check_models(
    catalog: ModelCatalog, tables: CalibrationStore, backends: Mapping[str, BackendPlugin]
) -> Result:
    """Installed, unchanged and measured on this machine."""
    installed = [copy for copy in catalog.installed() if copy.backend in backends]
    if not installed:
        return Result("warning", "no model is installed", "Download one: engine pull coder")
    unusable, unmeasured = [], []
    for copy in installed:
        if not copy.ready:
            unusable.append(copy.alias)
            continue
        model = catalog.resolve(copy.alias, copy.backend)
        device = device_of(backends[copy.backend].probe())
        if tables.find(model, calibration_source(model, device)) is None:
            unmeasured.append(copy.alias)
    if unusable:
        names = ", ".join(unusable)
        return Result(
            "warning", f"changed or out of date: {names}", f"Repair: engine pull {unusable[0]}"
        )
    if unmeasured:
        return Result(
            "warning",
            f"no valid measurements for this machine: {', '.join(unmeasured)}",
            f"Before serving it, run: engine calibrate {unmeasured[0]} --fresh",
        )
    return Result("ok", f"ready to serve: {', '.join(copy.alias for copy in installed)}")


def configured_port(platform: Platform) -> int:
    try:
        return _settings(platform).port
    except SettingsError:
        return Settings(model="").port  # check_settings says what is wrong.


def machine_checks(port: int | None) -> Sequence[Check]:
    checks: list[Check] = [
        ("System", lambda: check_system(discovery.platforms())),
        ("Model library", lambda: check_backends(discovery.backends())),
    ]
    try:
        platform = wiring.platform()
    except wiring.SetupProblem:
        return checks  # The first check already says why, and the rest need an adapter.
    chosen = port or configured_port(platform)
    return [
        *checks,
        ("Memory", lambda: check_memory(platform)),
        ("Memory pressure", lambda: check_pressure(platform)),
        ("Private files", lambda: check_private_files(platform)),
        ("Disk space", lambda: check_disk(platform.paths().models)),
        ("Settings", lambda: check_settings(platform)),
        ("Port", lambda: check_port(chosen)),
        ("Keys", lambda: check_keys(KeyStore(platform))),
        (
            "Models",
            lambda: check_models(
                wiring.catalog(platform), CalibrationStore(platform), discovery.backends()
            ),
        ),
    ]


def run_check(check: Callable[[], object]) -> Result:
    """A check that breaks is a problem of its own and never stops the others."""
    try:
        result = check()
        assert isinstance(result, Result)
        return result
    except Exception as error:
        # The message may hold a path or a secret, so only the type is shown.
        return Result(
            "problem", f"this check failed ({type(error).__name__})", "Report it as a bug."
        )


def without_home(text: str, home: Path | None = None) -> str:
    """Messages of libraries may name files in the user's folder."""
    return text.replace(str(home or Path.home()), "~")


def register(app: typer.Typer) -> None:
    @app.command()
    def doctor(
        port: Annotated[
            int | None, typer.Option(min=1, max=65535, help="Default: from the settings.")
        ] = None,
    ) -> None:
        """Check system, model library, memory, disk, permissions, settings, keys and models."""
        worst = 0
        for name, check in machine_checks(port):
            result = run_check(check)
            typer.echo(without_home(f"{result.outcome:8} {name}: {result.found}"))
            if result.outcome != "ok":
                typer.echo(without_home(f"{'':8} -> {result.advice}"))
            worst += result.outcome == "problem"
        if worst:
            typer.echo(f"\n{worst} problem{'s' if worst > 1 else ''} found.")
            raise typer.Exit(1)
        typer.echo("\nNo problems found.")
