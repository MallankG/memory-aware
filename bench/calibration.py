"""Measures the temporary memory of model operations, before any timed run.

Every number in the table comes from a real step of the model on this machine. A shape that was
not measured stays absent, and then the memory model refuses it.

One measured group has one long row and several short ones that join one step apart. They all
read together while the long row reaches its last block. Then all write until the cache needs
another block, one row is canceled and the long row ends, because all of these copy the cache.
The dense layout pads every row to the longest, so short neighbours cost as much cache as long
ones and take less time.
"""

import hashlib
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from itertools import cycle, islice

from engine_app.contracts.backend import BackendMemory, ModelBackend, ModelInfo, RowSpec
from engine_app.contracts.errors import AllocationFailed
from engine_app.contracts.memory import (
    Bytes,
    GroupShape,
    OperationKind,
    PoolFacts,
    RowShape,
)
from engine_app.contracts.requests import ChatMessage, Limits
from engine_app.memory import (
    CalibrationPoint,
    CalibrationTable,
    LayoutMemoryModel,
    memory_in_use,
)
from engine_app.memory.calibration import TRANSIENT_FLOOR

from .trace import Trace

LEAD = 16
"""The long row starts to write this many positions before a new cache block begins."""
REPLY = 40
"""Reply limit of the long row, enough for all rows to write in that new block."""
REMOVE_AFTER = 20
"""Reply tokens of the long row when a short one is canceled."""
SHARED_STEPS = 2
"""Full chunks that all rows read together."""
KINDS: tuple[OperationKind, ...] = ("join", "prefill", "finish_prefill", "decode")

type Progress = Callable[[str], None]


@dataclass(frozen=True, slots=True)
class Size:
    """Groups of up to `most_rows` rows, whose longest row has this many positions."""

    positions: int
    most_rows: int


def sizes(trace: Trace, limits: Limits, info: ModelInfo, rows_per_group: int) -> list[Size]:
    """Every group size the trace can lead to, with the engine or with the control."""
    block = info.geometry.block_tokens
    longest = [r.prompt_tokens + r.max_output_tokens for r in trace.requests]
    # The policy prices this row before it admits other work beside the interactive reserve.
    longest.append(limits.reserve_prompt_tokens + limits.reserve_output_tokens)
    # Reservations use whole blocks, so nothing is lost by measuring whole blocks.
    rounded = [
        min(-(-p // block) * block, info.context_tokens)
        for p in longest
        if p <= info.context_tokens
    ]
    most = min(limits.max_active, rows_per_group)
    return [
        Size(positions, min(most, sum(p <= positions for p in rounded)))
        for positions in sorted(set(rounded))
    ]


def calibrate(
    backend: ModelBackend,
    info: ModelInfo,
    budgets: Bytes,
    wanted: Sequence[Size],
    chunk_tokens: int,
    table: CalibrationTable,
    progress: Progress = lambda message: None,
    save: Callable[[CalibrationTable], None] = lambda table: None,
) -> CalibrationTable:
    """Add what is missing. The model must be loaded, warm and idle.

    Sizes that cannot fit the budget are left out, because no plan can use them.
    """
    backend.synchronize()
    backend.release_unused()
    baseline = memory_in_use(backend.measure())
    pool = info.geometry.pool
    fact = PoolFacts(budgets[pool], baseline.get(pool, 0), baseline.get(pool, 0))
    prompt = backend.tokenizer().render([ChatMessage("user", "calibrate the memory model")])

    def fits(rows: int, positions: int) -> bool:
        model = LayoutMemoryModel(info.geometry, table)
        # A larger group never needs less than a smaller one that was measured.
        smaller = [
            p.peak * 6 // 5 for p in table.points if p.rows <= rows and p.positions <= positions
        ]
        temporary = {pool: max(TRANSIENT_FLOOR, *smaller)} if smaller else {pool: TRANSIENT_FLOOR}
        shape = GroupShape((RowShape(positions - 1, 1),) * rows)
        peak = model.projected_peak({pool: fact}, model.reserved(shape), temporary)
        return peak[pool] <= fact.budget

    for size in wanted:
        last = 0
        for step in _doubling(size.most_rows):
            top = max(
                (n for n in range(1, size.most_rows + 1) if fits(n, size.positions)), default=0
            )
            rows = min(step, top)
            if rows <= last:
                break
            last = rows
            if _is_known(table, rows, chunk_tokens, size.positions):
                continue
            progress(f"measuring memory: {rows} rows, {size.positions:,} positions")
            for point in _measure(backend, info, prompt, rows, size.positions, chunk_tokens):
                table = table.record(point)
            save(table)
    return table


def describe(table: CalibrationTable) -> dict[str, str]:
    """For the settings of a run, to prove that two targets used the same prices."""
    digest = hashlib.sha256(table.to_json()).hexdigest()
    return {"calibration": table.source, "calibration_digest": digest[:16]}


def _doubling(limit: int) -> Iterator[int]:
    rows = 1
    while rows < limit:
        yield rows
        rows *= 2
    yield limit


def _is_known(table: CalibrationTable, rows: int, chunk: int, positions: int) -> bool:
    known = {p.kind for p in table.points if p.shape[1:] == (rows, chunk, positions)}
    return known >= set(KINDS)


def _measure(
    backend: ModelBackend,
    info: ModelInfo,
    text: Sequence[int],
    rows: int,
    positions: int,
    chunk: int,
) -> list[CalibrationPoint]:
    """Run one group of this size. Nothing is returned if memory ran out."""
    peaks: dict[OperationKind, int] = {}
    block, context = info.geometry.block_tokens, info.context_tokens
    # Entering the block after the last one needs a little more than this size ever will. Where
    # the context ends first, a second pass enters the last block instead.
    prompts = [positions - LEAD]
    if positions - LEAD + REPLY > context:
        prompts.append(positions - block - LEAD)
    for prompt in prompts:
        if prompt < 1:
            continue
        backend.create_group(0)
        try:
            _run(backend, info.geometry.pool, text, rows, prompt, context, chunk, peaks)
        except AllocationFailed:
            return []
        finally:
            backend.destroy_group(0)
            backend.synchronize()
            backend.release_unused()
    points = [CalibrationPoint(k, rows, chunk, positions, peaks[k]) for k in KINDS if k in peaks]
    if "remove" in peaks:
        left = rows - 1
        points.append(
            CalibrationPoint("remove", left, chunk, positions if left else 0, peaks["remove"])
        )
    return points


def _run(
    backend: ModelBackend,
    pool: str,
    text: Sequence[int],
    rows: int,
    prompt: int,
    context: int,
    chunk: int,
    peaks: dict[OperationKind, int],
) -> None:
    """Add the highest temporary memory of each operation, measured with all rows present."""
    before = backend.measure()

    def note(*kinds: OperationKind) -> None:
        """Charge what happened since the last note to these kinds."""
        nonlocal before
        after = backend.measure()
        temporary = _temporary(pool, before, after)
        for kind in kinds:
            peaks[kind] = max(peaks.get(kind, 0), temporary)
        before = after

    reply = min(REPLY, context - prompt)
    joins = _joins(rows, prompt, chunk)
    left: dict[str, int] = {}
    finishing = ended = False
    step = written = 0
    while not ended:
        joined = False
        while len(left) < rows and joins[len(left)][0] <= step:
            number = len(left)
            id, length = f"row-{number}", joins[number][1]
            # The others write longer, so the long row leaves a group behind.
            limit = reply if number == 0 else min(2 * REPLY, context - length)
            backend.add_row(0, RowSpec(id, tuple(islice(cycle(text), length)), limit))
            left[id], joined = length, True
        reading = any(left.values())
        result = backend.step(0, chunk)
        finished = False
        for row in result.rows:
            left[row.request_id] -= row.prompt_consumed
            finished |= row.prompt_consumed > 0 and left[row.request_id] == 0
            if row.request_id == "row-0":
                written += len(row.tokens)
                ended = row.finish is not None
        kinds: list[OperationKind] = []
        if len(left) == rows:
            # The labels the engine uses, plus the changes that happen inside such a step.
            # A row starts to write in the step after its last prompt token.
            kinds.append("prefill" if reading else "decode")
            kinds += ["join"] if joined else []
            kinds += ["finish_prefill"] if finished or finishing else []
            # The longest row costs most to take away, also when it is canceled.
            kinds += ["remove"] if ended else []
        note(*kinds)
        finishing = finished
        step += 1
        if written == REMOVE_AFTER and rows > 1:
            id = f"row-{rows - 1}"
            backend.remove_rows(0, [id])
            backend.step(0, chunk)  # Some of the work waits until the group runs again.
            note("remove")
            joins[rows - 1] = (step, min(prompt, chunk))
            del left[id]  # It joins again in the next step.
            written += 1


def _joins(rows: int, prompt: int, chunk: int) -> list[tuple[int, int]]:
    """The step at which each row joins, and its prompt length. The long row is first."""
    last = -(-prompt // chunk)
    result = [(0, prompt)]
    for number in range(1, rows):
        at = max(0, last - SHARED_STEPS - (rows - 1 - number))
        # Stops one chunk after the long row, and not at the same position as its neighbours.
        length = (last - at + 1) * chunk - number
        result.append((at, max(1, min(prompt, length))))
    return result


def _temporary(pool: str, before: BackendMemory, after: BackendMemory) -> int:
    steady = max(before.active.get(pool, 0), after.active.get(pool, 0))
    return max(0, after.peak.get(pool, 0) - steady)
