"""Pause and resume with real MLX and a tiny random model on the CPU."""

import dataclasses
from pathlib import Path

import pytest

pytest.importorskip("mlx_lm", reason="MLX-LM is not installed")

from backends.mlx.conftest import write_model

import engine_app.policy
from engine_app.backends.mlx.backend import MlxBackend
from engine_app.contracts.backend import ModelInfo
from engine_app.contracts.enums import ServiceClass
from engine_app.contracts.memory import MIB, UNIFIED
from engine_app.contracts.messages import Delta, Finished, PauseGroup, Reply, ResumeGroup, ToGateway
from engine_app.contracts.requests import ModelRef
from engine_app.engine import Engine, EngineRequest, LearningModel, Ledger
from engine_app.memory import LayoutMemoryModel, ReservationLedger, synthetic_table
from engine_app.platforms.fake.clock import FakeClock
from engine_app.platforms.fake.platform import FakePlatform


@dataclasses.dataclass
class Run:
    texts: dict[str, str]
    finished: set[str]


def _run(model: ModelRef, pause_after: int | None) -> Run:
    """Two groups take turns. The first one may be paused until the second has finished."""

    def memory(info: ModelInfo) -> tuple[LearningModel, Ledger]:
        table = synthetic_table(
            info.geometry, max_rows=4, max_positions=4096, other_groups_bytes=64 * MIB
        )
        prices = LayoutMemoryModel(info.geometry, table)
        return prices, ReservationLedger(prices)

    run = Run({}, set())

    def emit(message: ToGateway) -> None:
        if isinstance(message, Delta):
            run.texts[message.request_id] = run.texts.get(message.request_id, "") + message.text
        elif isinstance(message, Finished):
            run.finished.add(message.request_id)

    clock = FakeClock()
    engine = Engine(
        backend=MlxBackend(),
        platform=FakePlatform(clock=clock, pressure_source="estimated"),
        clock=clock,
        policy=engine_app.policy,
        memory=memory,
        budgets={UNIFIED: 4096 * MIB},
        emit=emit,
    )
    replies: list[Reply] = []
    engine.load(model)
    prompts = {
        "a": (ServiceClass.NORMAL, 600),
        "a2": (ServiceClass.NORMAL, 500),
        "b": (ServiceClass.BACKGROUND, 300),
    }
    for name, (service, size) in prompts.items():
        tokens = tuple(97 + (i * len(name)) % 7 for i in range(size))
        engine.submit(EngineRequest(name, "client", service, tokens, 40))
    paused = False
    for tick in range(600):
        if tick == pause_after:
            group = next(g for g in engine.report().groups if "a" in g.request_ids)
            pause = PauseGroup(call_id="1", group_id=group.id, version=group.version)
            engine.control(pause, replies.append)
            paused = True
        if paused and "b" in run.finished:
            group = next(g for g in engine.report().groups if "a" in g.request_ids)
            resume = ResumeGroup(call_id="2", group_id=group.id, version=group.version)
            engine.control(resume, replies.append)
            paused = False
        engine.tick()
        if run.finished == set(prompts):
            break
    engine.close()
    assert len(replies) == (0 if pause_after is None else 2)
    assert all(reply.error is None for reply in replies)
    assert run.finished == set(prompts)
    return run


def test_ops_02_a_paused_mlx_group_repeats_and_loses_nothing(tmp_path: Path) -> None:
    model = write_model(tmp_path / "tiny")
    plain = _run(model, None)
    assert all(plain.texts.values())
    assert _run(model, 2).texts == plain.texts  # While it reads the prompt.
    assert _run(model, 14).texts == plain.texts  # While it writes.
