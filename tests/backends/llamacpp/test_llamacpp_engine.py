"""The engine with the real policy, memory model, ledger and llama.cpp, on the tiny model.

The table of temporary memory is invented and time is simulated, so this shows that the parts
work together and says nothing about speed or real memory.
"""

import asyncio
import random
from typing import Any

import pytest

import engine_app.policy
from engine_app.contracts.backend import ModelInfo
from engine_app.contracts.enums import PressureLevel, ServiceClass
from engine_app.contracts.memory import MIB, UNIFIED
from engine_app.contracts.messages import Delta, Failed, Finished, ToGateway
from engine_app.contracts.platform import PressureEvent
from engine_app.contracts.requests import Limits, ModelRef
from engine_app.engine import Engine, EngineRequest, LearningModel, Ledger
from engine_app.memory import LayoutMemoryModel, ReservationLedger, synthetic_table
from engine_app.platforms.fake.clock import FakeClock
from engine_app.platforms.fake.platform import FakePlatform


def test_the_engine_serves_more_work_than_the_cells_hold(
    library: Any, monkeypatch: pytest.MonkeyPatch, tiny_model: ModelRef
) -> None:
    from engine_app.backends.llamacpp import loading
    from engine_app.backends.llamacpp.backend import LlamaCppBackend

    monkeypatch.setattr(loading, "MOST_CELLS", 2048)
    backend, clock = LlamaCppBackend(), FakeClock()
    pool = "gpu:0" if library.cuda_device() else UNIFIED
    events: list[ToGateway] = []
    books: list[ReservationLedger] = []

    def memory(info: ModelInfo) -> tuple[LearningModel, Ledger]:
        table = synthetic_table(
            info.geometry, max_rows=8, max_positions=2048, other_groups_bytes=64 * MIB
        )
        model = LayoutMemoryModel(info.geometry, table, device_pool=pool)
        books.append(ReservationLedger(model))
        return model, books[0]

    engine = Engine(
        backend=backend,
        platform=FakePlatform(clock=clock),
        clock=clock,
        policy=engine_app.policy,
        memory=memory,
        budgets={UNIFIED: 4096 * MIB, pool: 4096 * MIB},
        emit=events.append,
        limits=Limits(max_active=6),
    )
    engine.load(tiny_model)
    source = random.Random(5)
    sizes = {f"r{index}": source.randint(100, 900) for index in range(12)}
    for name, size in sizes.items():
        prompt = tuple(source.randrange(256) for _ in range(size))
        engine.submit(EngineRequest(name, f"client {name[-1]}", ServiceClass.NORMAL, prompt, 20))
    assert sum(sizes.values()) > 2 * 2048

    async def run() -> None:
        for _ in range(5000):
            engine.pressure(PressureEvent(clock.monotonic(), PressureLevel.NORMAL))
            if wait := engine.tick():
                await clock.advance(wait)
            reserved = books[0].reserved().get(f"cells:{pool}", 0)
            live = backend.measure().live_cache[f"cells:{pool}"]
            assert live <= reserved <= 2048 * 256
            if not engine.report().requests:
                return
        raise AssertionError("requests never finished")

    asyncio.run(run())
    assert not [event for event in events if isinstance(event, Failed)]
    assert {e.request_id for e in events if isinstance(e, Finished)} == sizes.keys()
    assert any(isinstance(event, Delta) for event in events)
    assert books[0].reserved() == {}
    backend.close()
