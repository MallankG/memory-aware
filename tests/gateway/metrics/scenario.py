"""Shared by the metrics and diagnostics tests: an app, traffic, and random status reports."""

import base64
import hashlib
from collections.abc import AsyncIterator, Callable, Iterator, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI
from hypothesis import strategies as st
from prometheus_client.parser import text_string_to_metric_families

from engine_app.contracts.enums import PressureLevel, ReasonCode, ServiceClass, WorkerState
from engine_app.contracts.gateway import Principal
from engine_app.contracts.messages import Submit
from engine_app.contracts.requests import ChatMessage, ModelRef
from engine_app.contracts.status import (
    GroupStatus,
    PoolStatus,
    RequestStatus,
    StatusReport,
    WorkerStatus,
)
from engine_app.gateway.factory import create_app
from engine_app.gateway.fake import OPERATOR_KEY, FakeWorkerClient, fake_context
from engine_app.platforms.fake.clock import FakeClock
from engine_app.worker.fake import Script

MODEL = ModelRef("coder", "fake", Path("x"), "0")
OPERATOR = {"Authorization": f"Bearer {OPERATOR_KEY}"}
type Series = dict[tuple[str, tuple[tuple[str, str], ...]], float]


class ScriptedWorker(FakeWorkerClient):
    """The fake worker client with a state, a status and restarts chosen by the test."""

    def __init__(self, model: ModelRef, script: Callable[[Submit], Script] | None = None) -> None:
        super().__init__(model, script)
        self.shown_state: WorkerState | None = None
        self.shown_report: StatusReport | None = None
        self.restarts = 0
        self.questions = 0

    @property
    def state(self) -> WorkerState:
        return self.shown_state or super().state

    async def status(self) -> StatusReport:
        self.questions += 1
        return self.shown_report or await super().status()


@dataclass(slots=True)
class Service:
    app: FastAPI
    clock: FakeClock
    worker: ScriptedWorker

    @classmethod
    def create(
        cls, script: Callable[[Submit], Script] | None = None, model: ModelRef = MODEL
    ) -> "Service":
        clock = FakeClock()
        worker = ScriptedWorker(model, script)
        context = replace(fake_context(clock, model), worker=worker)
        return cls(create_app(context), clock, worker)

    @asynccontextmanager
    async def http(self) -> AsyncIterator[httpx.AsyncClient]:
        transport = httpx.ASGITransport(app=self.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:9000") as http:
            yield http

    async def get(self, path: str) -> httpx.Response:
        async with self.http() as http:
            return await http.get(path, headers=OPERATOR)

    async def scrape(self) -> Series:
        response = await self.get("/metrics")
        assert response.status_code == 200
        return parse(response.text)

    async def export(self) -> dict[str, Any]:
        response = await self.get("/api/diagnostics")
        assert response.status_code == 200
        found: dict[str, Any] = response.json()
        return found

    async def chat(
        self,
        principal: Principal,
        text: str = "hello",
        public_id: str | None = None,
        stop: Sequence[str] = (),
    ) -> str:
        """What the chat route does: open, submit, record every event."""
        context = self.app.state.context
        record = context.registry.open(principal, public_id, "coder")
        submit = Submit(
            request_id=record.id,
            client_id=principal.client_id,
            service_class=principal.service_class,
            messages=(ChatMessage("user", text),),
            max_output_tokens=16,
            stop=tuple(stop),
        )
        async for event in context.worker.submit(submit):
            context.registry.record(record.id, event)
        return str(record.id)


def parse(text: str) -> Series:
    """Every series, except the creation times, which are no measurements."""
    found: Series = {}
    for family in text_string_to_metric_families(text):
        for sample in family.samples:
            key = (sample.name, tuple(sorted(sample.labels.items())))
            assert key not in found, "a series appears twice"
            found[key] = sample.value
    return found


def value(series: Series, name: str, **labels: str) -> float | None:
    wanted = {key.rstrip("_"): text for key, text in labels.items()}
    return series.get((name, tuple(sorted(wanted.items()))))


PART = 7
"""A cut-off secret counts as leaked when this many characters in a row appear."""


class Secrets:
    """Makes a different secret for every place, so a leak names its source."""

    def __init__(self) -> None:
        self.made: dict[str, str] = {}

    def __call__(self, place: str) -> str:
        digest = hashlib.sha256(place.encode()).digest()
        # Letters and digits only, so the same text is valid in a path, a header and a name.
        text = base64.b32encode(digest).decode().strip("=").lower()[:40]
        self.made[place] = text
        return text

    def leaks(self, output: str) -> list[str]:
        return [place for place, text in self.made.items() if any(hidden_forms(text, output))]


def hidden_forms(secret: str, output: str) -> Iterator[bool]:
    """True for each way in which the secret, or a part of it, is in the output."""
    low, small = output.lower(), secret.lower()
    yield any(small[i : i + PART] in low for i in range(len(small) - PART + 1))
    yield small[::-1][:PART] in low
    raw = secret.encode()
    yield raw.hex()[:16] in low
    for name in ("md5", "sha1", "sha256", "sha512"):
        digest = hashlib.new(name, raw)
        yield digest.hexdigest()[:12] in low
        yield base64.b64encode(digest.digest()).decode()[:12] in output
    for offset in range(3):  # Base64 looks different at each alignment.
        coded = base64.b64encode(b"\0" * offset + raw).decode()
        yield coded[4:20] in output


# Reports as a broken or hostile worker could send them, so types are ignored on purpose.

_numbers: st.SearchStrategy[Any] = st.one_of(
    st.integers(), st.integers(-(10**400), 10**400), st.floats()
)
_text = st.text(max_size=12)
_ids = st.one_of(st.sampled_from(["unified", "gpu0", "gpu1"]), _text)
_sizes = st.dictionaries(_ids, _numbers, max_size=3)


def _word(kind: Any) -> st.SearchStrategy[Any]:
    return st.one_of(st.sampled_from(kind), _text)


reports: st.SearchStrategy[StatusReport] = st.builds(
    StatusReport,
    state=_word(WorkerState),
    state_reason=_text,
    model=st.none() | _text,
    generation=_numbers,
    pressure=_word(PressureLevel),
    pressure_source=_word(["native", "estimated"]),
    missing_sensors=st.lists(_word(["pressure", "process_memory"]), max_size=4).map(tuple),
    pools=st.lists(
        st.builds(
            PoolStatus,
            id=_ids,
            kind=_word(["unified", "device", "host", "cells"]),
            total=_numbers,
            budget=_numbers,
            baseline=_numbers,
            in_use=st.none() | _numbers,
            reserved=_numbers,
            available=st.none() | _numbers,
            projected_peak=st.none() | _numbers,
        ),
        max_size=7,
    ).map(tuple),
    groups=st.lists(
        st.builds(
            GroupStatus,
            id=st.integers(0, 5),
            service_class=_word(ServiceClass),
            version=st.integers(),
            paused=st.booleans(),
            request_ids=st.lists(_text, max_size=3).map(tuple),
            reserved=_sizes,
            padding_percent=_numbers,
        ),
        max_size=4,
    ).map(tuple),
    requests=st.lists(
        st.builds(
            RequestStatus,
            id=_text,
            client_id=_text,
            service_class=_word(ServiceClass),
            state=_word(["validating", "queued", "decode", "completed"]),
            reason=st.none() | _word(ReasonCode),
            group_id=st.none() | st.integers(0, 5),
            prompt_tokens=_numbers,
            generated_tokens=_numbers,
            max_output_tokens=_numbers,
            projected=_sizes,
        ),
        max_size=5,
    ).map(tuple),
    workers=st.lists(
        st.builds(
            WorkerStatus,
            model=st.just("coder") | _text,
            state=_word(WorkerState),
            state_reason=_text,
            share=_sizes,
        ),
        max_size=4,
    ).map(tuple),
)
