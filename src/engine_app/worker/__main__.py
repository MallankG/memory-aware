"""`python -m engine_app.worker`: one engine behind standard input and output."""

import argparse
import logging.config
import os
import sys
from collections.abc import Callable, Mapping, Sequence
from functools import partial
from pathlib import Path
from typing import cast

from engine_app import discovery
from engine_app.config.logs import log_config
from engine_app.contracts.backend import BackendPlugin
from engine_app.contracts.enums import WorkerState
from engine_app.contracts.messages import Hello, State, encode
from engine_app.contracts.platform import Platform, PlatformFactory
from engine_app.platforms.common.system_clock import SystemClock
from engine_app.platforms.fake.platform import FakePlatform

from .host import Host
from .late_platform import LatePlatform
from .protocol import EXIT_REFUSED

_log = logging.getLogger(__name__)
FAKE = "fake"


def claim_pipes() -> tuple[int, int]:
    """Take standard input and output away from everything else in this process.

    Libraries that print, also from C, then write to standard error, and child processes do
    not hold the pipes open.
    """
    source, sink = os.dup(0), os.dup(1)
    if sys.platform == "win32":
        import msvcrt

        msvcrt.setmode(source, os.O_BINARY)
        msvcrt.setmode(sink, os.O_BINARY)
    nothing = os.open(os.devnull, os.O_RDONLY)
    os.dup2(nothing, 0)
    os.close(nothing)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    return source, sink


def find_platform(name: str | None) -> PlatformFactory:
    """Raise LookupError with a readable reason if no platform fits."""
    if name == FAKE:
        # Memory is simulated, but time is real, or nothing would ever expire.
        return partial(
            FakePlatform,
            root=Path("fake-platform"),
            clock=SystemClock(),
            pressure_source="estimated",
        )
    reasons = []
    for found, plugin in discovery.platforms().items():
        if found == FAKE or name not in (None, found):
            continue
        if (available := plugin.probe()).ok:
            return plugin.create
        reasons.append(f"{found}: {available.reason}")
    raise LookupError("; ".join(reasons) or f"there is no platform named {name!r}")


def serve(
    find: Callable[[], PlatformFactory],
    plugins: Mapping[str, BackendPlugin] | None = None,
) -> int:
    """Run until the gateway is done with this process.

    `find` raises LookupError if no platform fits, which the gateway hears at once. The platform
    itself is created after the backend.
    """
    source, sink = claim_pipes()
    logging.config.dictConfig(log_config("warning"))
    try:
        create = find()
    except LookupError as error:
        reason = f"This system is not supported. {error}."
        _log.error(reason)
        os.write(sink, encode(Hello()) + encode(State(state=WorkerState.FAILED, reason=reason)))
        return EXIT_REFUSED
    host = Host(
        source=source,
        sink=sink,
        platform=cast(Platform, LatePlatform(create)),
        clock=SystemClock(),
        plugins=discovery.backends() if plugins is None else plugins,
        leave=os._exit,
    )
    return host.run()


def main(arguments: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m engine_app.worker")
    parser.add_argument("--platform", help="default: the one that fits this system")
    name: str | None = parser.parse_args(arguments).platform
    return serve(lambda: find_platform(name))


if __name__ == "__main__":
    # Skips the exit handlers of model libraries, which may hang after a lost device.
    os._exit(main())
