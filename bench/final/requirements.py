"""What must be true before the test starts, and what to do if it is not."""

import shutil
from collections.abc import Collection
from dataclasses import dataclass
from pathlib import Path

import psutil

from engine_app.contracts.errors import ApiError

from ..environment import UNKNOWN, Condition, Machine, code_version, condition, machine
from . import real
from .settings import FinalSettings

GIB = 1024**3
REFERENCE = "Mac16,13", "Apple M4", 16 * GIB
"""The MacBook Air M4 with 16 GB that the owner chose. The speed check in bench/results/m1 ran on
it and recorded these values."""
ON_THE_MAC = frozenset({"correctness", "g1_proof", "g2_service", "memory", "pressure"})
"""These need the default model on Apple silicon. Other parts check their own needs."""
FREE_DISK = 10 * GIB
"""Room for reports and for swapped-out memory. The model itself is already there."""


@dataclass(frozen=True, slots=True)
class State:
    """Everything the checks look at."""

    machine: Machine
    condition: Condition
    code: str
    free_disk: int
    free_memory: int
    model_problem: str
    device_problem: str
    can_build_helper: bool


@dataclass(frozen=True, slots=True)
class Finding:
    blocks: bool
    text: str
    """What is wrong and how to fix it."""


def is_mac(m: Machine) -> bool:
    return (m.system, m.architecture) == ("Darwin", "arm64")


def is_reference(m: Machine) -> bool:
    return is_mac(m) and (m.model, m.processor, m.memory_bytes) == REFERENCE


def on_reference_mac() -> bool:
    return is_reference(machine())


def look(out: Path) -> State:
    here = machine()
    model = device = ""
    if is_mac(here):
        device = real.device_problem()
        try:
            real.installed_model()
        except ApiError as error:
            model = str(error)
    folder = next(p for p in (out.resolve(), *out.resolve().parents) if p.exists())
    return State(
        machine=here,
        condition=condition(),
        code=code_version(),
        free_disk=shutil.disk_usage(folder).free,
        free_memory=psutil.virtual_memory().available,
        model_problem=model,
        device_problem=device,
        can_build_helper=shutil.which("swiftc") is not None,
    )


def check(
    state: State, settings: FinalSettings, parts: Collection[str], quick: bool
) -> list[Finding]:
    """A quick run proves nothing, so it only insists on what it needs to run at all."""
    found: list[Finding] = []

    def need(ok: bool, text: str, always: bool = False) -> None:
        if not ok:
            found.append(Finding(always or not quick, text))

    def advise(ok: bool, text: str) -> None:
        if not ok:
            found.append(Finding(False, text))

    need(
        state.code != UNKNOWN and not state.code.endswith("-dirty"),
        "The code is not a clean commit. Commit or undo your changes. See: git status",
    )
    need(
        state.free_disk >= FREE_DISK,
        f"Only {state.free_disk / GIB:.1f} GiB of disk space are free. "
        f"Free some until there are {FREE_DISK // GIB} GiB.",
    )
    mac_parts = [part for part in parts if part in ON_THE_MAC]
    if not mac_parts:
        return found
    if not is_mac(state.machine):
        names = ", ".join(mac_parts)
        need(
            False,
            f"These parts need a Mac with Apple silicon: {names}. Run them there, or choose "
            "others with --parts.",
            always=True,
        )
        return found
    need(not state.model_problem, state.model_problem, always=True)
    need(
        not state.device_problem,
        f"The model cannot run on the GPU: {state.device_problem}. Run: uv sync --extra mlx",
        always=True,
    )
    need(
        state.condition.power_source != "battery",
        "The Mac runs on battery. Connect it to power.",
    )
    mode = state.condition.power_mode
    if mode == UNKNOWN:
        need(False, "The power mode cannot be read. Check the output of: pmset -g")
    else:
        need(
            mode == "normal",
            f"The power mode is {mode}. In System Settings, Battery, set Low Power Mode to Never.",
        )
    if "g1_proof" in parts:
        need(
            settings.g1.gap_s is not None,
            "The gap of the mixed trace has not been chosen. Read 'The gap conflict' in "
            "bench/results/m1/README.md, set gap_s in bench/final/settings.toml, record it in "
            "docs/adr/0010-g1-decision.md and commit both. To run the rest now, leave the part "
            "out: --skip g1_proof",
        )
        advise(
            is_reference(state.machine),
            "This is not the reference Mac (MacBook Air M4, 16 GB), so gate G1 cannot pass here.",
        )
    advise(
        state.free_memory * 2 >= state.machine.memory_bytes,
        f"Only {state.free_memory / GIB:.1f} GiB of memory are available. Close other programs.",
    )
    advise(
        state.can_build_helper,
        "The Swift compiler is missing, so the pressure signal of macOS cannot be tested. "
        "Run: xcode-select --install",
    )
    return found
