"""Unmodified MLX-LM: its own BatchGenerator decides everything.

It has no queue limits, no memory budget and no idea of pressure, so the adapter only hands over
requests and reports what comes back. Pressure events are ignored. Requests beyond the model's
context are rejected, because MLX-LM would run them and give meaningless output.
"""

import importlib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from engine_app.contracts.backend import BackendMemory
from engine_app.contracts.enums import ReasonCode
from engine_app.contracts.memory import UNIFIED, GroupShape, RowShape
from engine_app.contracts.requests import ChatMessage, Limits

from ..target import Recorder, Schedule, Setting, build_prompt, digest_prompts
from ..timing import BenchClock
from ..trace import Trace, TraceEvent, TraceRequest

BLOCK_TOKENS = 256
"""Growth step of the MLX-LM 0.32.2 cache, see PRD section 7."""


class MlxLmTarget:
    def __init__(
        self, path: Path, limits: Limits | None = None, prefill_step_tokens: int | None = None
    ) -> None:
        self._path = path
        self._concurrency = (limits or Limits()).max_active
        self._prefill_step = prefill_step_tokens
        """None keeps the MLX-LM default."""

    def prepare(self, trace: Trace) -> None:
        self._mx: Any = importlib.import_module("mlx.core")
        self._lib: Any = importlib.import_module("mlx_lm.generate")
        utils: Any = importlib.import_module("mlx_lm.utils")
        self._model, self._tokenizer = utils.load(str(self._path))
        self._schedule = Schedule(trace)
        self._requests = {r.id: r for r in trace.requests}
        self._prompts = {r.id: build_prompt(r, self._render) for r in trace.requests}
        self._digest = digest_prompts(self._prompts)
        self._generator = self._new_generator()
        self._generator.insert([list(next(iter(self._prompts.values()))[:64])], [4])
        while self._generator.next_generated():
            pass
        self._mx.clear_cache()
        self._mx.reset_peak_memory()

    def _render(self, messages: Sequence[ChatMessage]) -> list[int]:
        plain = [{"role": m.role, "content": m.content} for m in messages]
        return list(self._tokenizer.apply_chat_template(plain, add_generation_prompt=True))

    def _new_generator(self) -> Any:
        options: dict[str, int] = {
            "completion_batch_size": self._concurrency,
            # The library raises the first number to this one, whose default is 8.
            "prefill_batch_size": min(8, self._concurrency),
        }
        if self._prefill_step is not None:
            options["prefill_step_size"] = self._prefill_step
        # No stop tokens: every system writes the full reply, so the work is equal.
        return self._lib.BatchGenerator(self._model, **options)

    @property
    def prompt_digest(self) -> str:
        return self._digest

    def settings(self) -> Mapping[str, Setting]:
        return {
            "max_active": self._concurrency,
            "chunk_tokens": self._generator.prefill_step_size,
        }

    def run(self, clock: BenchClock, recorder: Recorder) -> None:
        self._recorder = recorder
        self._uids: dict[int, str] = {}
        self._text: dict[int, Any] = {}
        self._reading: dict[int, RowShape] = {}
        self._writing: dict[int, RowShape] = {}
        self._sample()
        while True:
            for item in self._schedule.due(clock.now()):
                if isinstance(item, TraceEvent):
                    if item.kind == "cancel":
                        self._cancel(item.request)
                else:
                    self._submit(item)
            if self._uids:
                self._step(clock)
            elif (wake := self._schedule.next_at) is not None:
                clock.wait_until(wake)
            else:
                break
        self._sample()

    def close(self) -> None:
        # The generator changed the wired memory limit and restores it here.
        if hasattr(self, "_generator"):
            self._generator.close()

    def _submit(self, request: TraceRequest) -> None:
        self._recorder.submitted(request.id)
        context = getattr(self._model.args, "max_position_embeddings", None)
        if context is not None and request.prompt_tokens + request.max_output_tokens > context:
            self._recorder.ended(request.id, "rejected", ReasonCode.REJECT_CONTEXT)
            return
        prompt = list(self._prompts[request.id])
        (uid,) = self._generator.insert([prompt], [request.max_output_tokens])
        self._uids[uid] = request.id
        self._text[uid] = self._tokenizer.detokenizer

    def _cancel(self, id: str | None) -> None:
        for uid in [u for u, name in self._uids.items() if name == id]:
            self._generator.remove([uid])
            self._end(uid, "canceled", ReasonCode.CANCELED_CLIENT)

    def _step(self, clock: BenchClock) -> None:
        started = clock.now()
        try:
            prompts, replies = self._generator.next()
        except (RuntimeError, MemoryError) as error:
            self._fail_all(error)
            return
        for reply in replies:
            text = self._text[reply.uid]
            text.add_token(reply.token)
            if reply.finish_reason is not None:
                text.finalize()
            id = self._uids[reply.uid]
            self._recorder.output(id, 1, text.last_segment)
            if reply.finish_reason is not None:
                self._end(reply.uid, "finished", reply.finish_reason)
        for prompt in prompts:
            uid = prompt.uid
            if uid not in self._reading and uid not in self._writing:
                request = self._requests[self._uids[uid]]
                self._recorder.admitted(request.id, started)
                self._recorder.first_chunk(request.id)
                self._reading[uid] = RowShape(request.prompt_tokens, request.max_output_tokens)
                self._layout()
            if prompt.end_of_prompt:
                self._writing[uid] = self._reading.pop(uid)
                self._layout()
        # Counters only, no synchronize: waiting for the device would slow MLX-LM down.
        self._sample()

    def _end(self, uid: int, outcome: Any, reason: str) -> None:
        self._recorder.ended(self._uids.pop(uid), outcome, reason)
        del self._text[uid]
        self._reading.pop(uid, None)
        self._writing.pop(uid, None)
        self._layout()

    def _fail_all(self, error: Exception) -> None:
        if isinstance(error, MemoryError) or "alloc" in str(error).lower():
            self._recorder.allocation_failed()
        for uid in list(self._uids):
            self._end(uid, "failed", ReasonCode.FAILED_DEVICE)
        self._generator.close()
        self._generator = self._new_generator()

    def _layout(self) -> None:
        # Prompts being read and replies being written are two separate batches.
        groups = [
            GroupShape(tuple(self._reading.values())),
            GroupShape(tuple(self._writing.values())),
        ]
        self._recorder.layout(groups, BLOCK_TOKENS)

    def _sample(self) -> None:
        mx = self._mx
        self._recorder.memory(
            BackendMemory(
                active={UNIFIED: mx.get_active_memory()},
                pooled={UNIFIED: mx.get_cache_memory()},
                peak={UNIFIED: mx.get_peak_memory()},
                live_cache={UNIFIED: self._generator.prompt_cache_nbytes},
            )
        )
        mx.reset_peak_memory()
