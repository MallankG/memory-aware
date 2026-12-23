import importlib
import importlib.util
import platform
import sys

from engine_app.contracts.backend import Availability, BackendPlugin, ModelBackend


def probe() -> Availability:
    machine = platform.machine()
    if sys.platform not in ("darwin", "linux"):
        return Availability(False, "MLX-LM runs on macOS and Linux only")
    if sys.platform == "darwin" and machine != "arm64":
        return Availability(False, "MLX needs a Mac with Apple silicon")
    if importlib.util.find_spec("mlx_lm") is None:
        return Availability(False, "MLX-LM is not installed. Run: uv sync --extra mlx")
    try:
        mx = importlib.import_module("mlx.core")
    except ImportError as error:
        return Availability(False, f"MLX cannot start on this system: {error}")
    if mx.default_device() != mx.gpu:
        return Availability(True, "no supported GPU, so MLX uses the CPU and is slow")
    return Availability(True)


def create() -> ModelBackend:
    from .backend import MlxBackend

    return MlxBackend()


PLUGIN = BackendPlugin(name="mlx", probe=probe, create=create)
