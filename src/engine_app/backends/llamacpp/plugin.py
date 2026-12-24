import importlib
import importlib.util

from engine_app.contracts.backend import Availability, BackendPlugin, ModelBackend
from engine_app.contracts.memory import MIB


def probe() -> Availability:
    if importlib.util.find_spec("llama_cpp") is None:
        return Availability(
            False,
            "llama-cpp-python is not installed. With a C++ compiler, run: uv sync --extra llamacpp",
        )
    try:
        # A missing CUDA runtime shows up here, as one of several error types.
        native = importlib.import_module("engine_app.backends.llamacpp.native")
        device = native.cuda_device()
    except (ImportError, OSError, RuntimeError, AttributeError) as error:
        return Availability(False, f"llama.cpp cannot start on this system: {error}")
    if device is None:
        return Availability(
            True,
            "no NVIDIA GPU, or llama.cpp was built without CUDA, so it uses the CPU and is slow",
        )
    return Availability(True, device=f"{device.model}, {device.total // MIB:,} MiB")


def create() -> ModelBackend:
    from .backend import LlamaCppBackend

    return LlamaCppBackend()


PLUGIN = BackendPlugin(name="llamacpp", probe=probe, create=create)
