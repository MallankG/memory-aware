"""A platform that is created only after the backend.

Only the backend knows whether a model runs on a separate GPU, and only then is system memory
the pool "host". The backend is known when the gateway names a model, but the worker already
talks to the gateway before that.
"""

from typing import Any

from engine_app.contracts.platform import Platform, PlatformFactory


class LatePlatform:
    """Has everything a Platform has, and forwards it."""

    def __init__(self, create: PlatformFactory) -> None:
        self._create = create
        self._settled: Platform | None = None
        self._early: Platform | None = None

    def settle(self, separate_gpu: bool) -> Platform:
        """Call once, with the answer of the backend. The engine must use the result."""
        self._settled = self._create(separate_gpu=separate_gpu)
        return self._settled

    def __getattr__(self, name: str) -> Any:
        if self._settled is not None:
            return getattr(self._settled, name)
        # A status request before the model is named asks for the kind of pressure signal,
        # which does not depend on the GPU. Memory is never read here.
        if self._early is None:
            self._early = self._create()
        return getattr(self._early, name)
