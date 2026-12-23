"""Runs the native pressure helper and turns its lines into events.

The helper prints the current level twice a second and at every change. Its source and the
line format are in native/macos/main.swift.
"""

import asyncio
import os
from collections.abc import AsyncGenerator, Mapping
from contextlib import suppress
from pathlib import Path

from engine_app.contracts.enums import PressureLevel
from engine_app.contracts.platform import Clock, PressureEvent

HELPER_NAME = "engine-pressure-helper"
OVERRIDE = "ENGINE_PRESSURE_HELPER"
START_TIMEOUT_S = 4.0
"""macOS may check a new program before its first run."""
SILENCE_LIMIT_S = 1.75
"""A silent helper counts as stopped. Must stay below the 2 seconds promised in the PRD."""

_LEVELS = {
    b"normal\n": PressureLevel.NORMAL,
    b"warning\n": PressureLevel.CONSTRAINED,
    b"critical\n": PressureLevel.CRITICAL,
}


def parse_line(line: bytes) -> PressureLevel | None:
    """None for anything but a complete, known line."""
    return _LEVELS.get(line)


def find_helper(environment: Mapping[str, str] = os.environ) -> Path | None:
    """The override if set, then the packaged helper, then one built in this checkout."""
    if override := environment.get(OVERRIDE):
        candidates = [Path(override)]
    else:
        here = Path(__file__).resolve()
        candidates = [
            here.parent / "bin" / HELPER_NAME,
            here.parents[4] / "native" / "macos" / "build" / HELPER_NAME,
        ]
    return next((p for p in candidates if p.is_file() and os.access(p, os.X_OK)), None)


async def helper_events(helper: Path | None, clock: Clock) -> AsyncGenerator[PressureEvent]:
    """Ends when the helper stops, goes silent or prints something unexpected."""
    if helper is None:
        return
    try:
        process = await asyncio.create_subprocess_exec(
            helper,
            stdin=asyncio.subprocess.PIPE,  # Held open: the helper exits when it closes.
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )
    except OSError:
        return
    assert process.stdout is not None
    try:
        limit = START_TIMEOUT_S
        while True:
            try:
                async with asyncio.timeout(limit):
                    line = await process.stdout.readline()
            except (TimeoutError, ValueError):  # ValueError: a line without an end.
                return
            level = parse_line(line)
            if level is None:
                return
            yield PressureEvent(clock.monotonic(), level)
            limit = SILENCE_LIMIT_S
    finally:
        with suppress(ProcessLookupError):
            process.kill()
        # Unlike wait(), this also drains output that would keep the process entry open.
        await process.communicate()
