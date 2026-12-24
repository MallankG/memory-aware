"""Memory of an NVIDIA GPU, which only a backend can see.

Two sources are combined. NVML counts everything on the device, including what the CUDA driver
adds for this process. The buffer sizes that llama.cpp reports are always known, but leave the
driver's share out.
"""

import importlib
import os
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from engine_app.contracts.errors import BackendError


@dataclass(frozen=True, slots=True)
class GpuReading:
    total: int
    used: int
    """By all programs."""
    own: int | None
    """By this process. None if the system does not say, as on most Windows machines."""


class NvmlReader:
    """The constructor raises OSError if this system has no working NVML."""

    def __init__(self, pci_id: str) -> None:
        try:
            self._nvml: Any = importlib.import_module("pynvml")
        except ImportError as error:
            raise OSError("nvidia-ml-py is not installed") from error
        try:
            self._nvml.nvmlInit()
            # The CUDA index can differ from the NVML index, so the bus address is used.
            self._handle = self._nvml.nvmlDeviceGetHandleByPciBusId(pci_id)
        except self._nvml.NVMLError as error:
            raise OSError(f"NVML cannot read the GPU: {error}") from error

    def __call__(self) -> GpuReading:
        nvml = self._nvml
        try:
            memory = nvml.nvmlDeviceGetMemoryInfo(self._handle)
        except nvml.NVMLError as error:
            raise BackendError(f"NVML cannot read the GPU: {error}") from error
        return GpuReading(int(memory.total), int(memory.used), self._own())

    def _own(self) -> int | None:
        nvml = self._nvml
        try:
            processes = nvml.nvmlDeviceGetComputeRunningProcesses(self._handle)
        except nvml.NVMLError:
            return None
        # In a container the process IDs can be those of the host, and then none matches.
        sizes = [p.usedGpuMemory for p in processes if p.pid == os.getpid()]
        return int(sizes[0]) if sizes and sizes[0] is not None else None


class GpuMemory:
    """What this process uses on the device, from the best source at hand."""

    def __init__(self, read: Callable[[], GpuReading]) -> None:
        self._read = read
        self._before = 0
        self._overhead = 0

    def capacity(self) -> tuple[int, int]:
        """Total bytes, and those used by other programs."""
        reading = self._read()
        return reading.total, max(0, reading.used - (reading.own or 0))

    def loading(self) -> None:
        """Call before the first buffer is created."""
        self._before = self._read().used

    def loaded(self, buffers: int) -> None:
        """Call after the last buffer is created.

        What the device lost beyond the buffers is the driver's share. It is measured once,
        because later on other programs can change the total.
        """
        self._overhead = max(0, self._read().used - self._before - buffers)

    def in_use(self, buffers: int) -> int:
        own = self._read().own
        # The driver can report less than the buffers right after they are created.
        return max(own, buffers) if own is not None else buffers + self._overhead
