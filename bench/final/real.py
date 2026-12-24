"""The model and the environment that every part uses. Always the default model on Metal."""

from collections.abc import Mapping

from engine_app import discovery
from engine_app.cli import wiring
from engine_app.contracts.requests import ModelRef

from ..runner import model_revision
from ..targets import Spec

MODEL = "coder-7b"
BACKEND = "mlx"
SERVICE_TESTS: Mapping[str, str] = {"ENGINE_E2E_MODEL": MODEL}
"""Makes tests/e2e use the installed model instead of the simulated one."""


def installed_model() -> ModelRef:
    """Raises ApiError, whose message names the `engine pull` command."""
    return wiring.catalog(wiring.platform()).resolve(MODEL, BACKEND)


def spec() -> Spec:
    path = installed_model().path
    return Spec("", BACKEND, path, MODEL, model_revision(path))


def device_problem() -> str:
    """Why the model would not run on the GPU of this machine, or nothing."""
    plugin = discovery.backends().get(BACKEND)
    if plugin is None:
        return "the MLX backend is missing"
    # An available backend with a reason runs on the CPU.
    return plugin.probe().reason
