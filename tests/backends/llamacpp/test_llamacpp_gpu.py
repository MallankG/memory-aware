"""GPU memory readings against a stand-in for NVML. No real GPU has run this code.

These run on every system, with or without llama.cpp.
"""

import os
import sys
from dataclasses import dataclass, field
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

from engine_app.backends.llamacpp.gpu import GpuMemory, GpuReading, NvmlReader
from engine_app.contracts.errors import BackendError
from engine_app.contracts.memory import MIB


class FakeNvml(ModuleType):
    """TEST ONLY. One device with the calls that the reader uses."""

    class NVMLError(Exception):
        pass

    def __init__(self) -> None:
        super().__init__("pynvml")
        self.used = 3000 * MIB
        self.processes: list[Any] = []
        self.failing: set[str] = set()

    def _check(self, name: str) -> None:
        if name in self.failing:
            raise self.NVMLError(name)

    def nvmlInit(self) -> None:
        self._check("init")

    def nvmlDeviceGetHandleByPciBusId(self, address: str) -> str:
        self._check("handle")
        return address

    def nvmlDeviceGetMemoryInfo(self, handle: str) -> Any:
        self._check("memory")
        assert handle == "0000:01:00.0"
        return SimpleNamespace(total=24_000 * MIB, used=self.used)

    def nvmlDeviceGetComputeRunningProcesses(self, handle: str) -> list[Any]:
        self._check("processes")
        return self.processes


@pytest.fixture
def nvml(monkeypatch: pytest.MonkeyPatch) -> FakeNvml:
    fake = FakeNvml()
    monkeypatch.setitem(sys.modules, "pynvml", fake)
    return fake


def process(pid: int, used: int | None) -> Any:
    return SimpleNamespace(pid=pid, usedGpuMemory=used)


def test_the_reader_finds_this_process(nvml: FakeNvml) -> None:
    nvml.processes = [process(1, 500 * MIB), process(os.getpid(), 2000 * MIB)]
    reading = NvmlReader("0000:01:00.0")()
    assert reading == GpuReading(24_000 * MIB, 3000 * MIB, 2000 * MIB)


def test_a_process_size_can_be_unknown(nvml: FakeNvml) -> None:
    read = NvmlReader("0000:01:00.0")
    assert read().own is None  # not in the list, as in a container
    nvml.processes = [process(os.getpid(), None)]  # hidden by the Windows driver
    assert read().own is None
    nvml.failing = {"processes"}
    assert read().own is None


@pytest.mark.parametrize("call", ["init", "handle"])
def test_without_nvml_the_reader_cannot_be_created(nvml: FakeNvml, call: str) -> None:
    nvml.failing = {call}
    with pytest.raises(OSError, match="NVML"):
        NvmlReader("0000:01:00.0")


def test_a_later_failure_is_a_contract_error(nvml: FakeNvml) -> None:
    read = NvmlReader("0000:01:00.0")
    nvml.failing = {"memory"}
    with pytest.raises(BackendError, match="NVML"):
        read()


@dataclass
class Device:
    """TEST ONLY. A device whose readings the test sets."""

    used: int = 1000 * MIB
    own: int | None = None
    total: int = field(default=24_000 * MIB)

    def __call__(self) -> GpuReading:
        return GpuReading(self.total, self.used, self.own)


def test_capacity_leaves_out_memory_of_this_process() -> None:
    assert GpuMemory(Device(own=300 * MIB)).capacity() == (24_000 * MIB, 700 * MIB)
    assert GpuMemory(Device()).capacity() == (24_000 * MIB, 1000 * MIB)


def test_the_size_of_the_process_is_preferred() -> None:
    device = Device()
    memory = GpuMemory(device)
    memory.loading()
    memory.loaded(5000 * MIB)
    device.own = 5400 * MIB
    assert memory.in_use(5000 * MIB) == 5400 * MIB
    device.own = 100 * MIB  # the driver is behind
    assert memory.in_use(5000 * MIB) == 5000 * MIB


def test_without_a_process_size_the_share_of_the_driver_is_added() -> None:
    device = Device()
    memory = GpuMemory(device)
    memory.loading()
    device.used += 5300 * MIB
    memory.loaded(5000 * MIB)
    device.used += 9000 * MIB  # another program, which must not count
    assert memory.in_use(5000 * MIB) == 5300 * MIB
