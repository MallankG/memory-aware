"""Measures the temporary memory of model operations on an idle, loaded model.

Every number in the table comes from a real step of the model on this machine. A shape that was
not measured stays absent, and then the memory model refuses it.

One measured group has one long row and several short ones that join one step apart. They all
read together while the long row reaches its last block. Then all write until the cache needs
another block, one row is canceled and the long row ends, because all of these copy the cache.
The dense layout pads every row to the longest, so short neighbours cost as much cache as long
ones and take less time.
"""

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from functools import partial
from itertools import cycle, islice

from engine_app.contracts.backend import BackendMemory, ModelBackend, ModelInfo, RowSpec
from engine_app.contracts.errors import AllocationFailed
from engine_app.contracts.memory import (
    Bytes,
    GroupShape,
    Operation,
    OperationKind,
    PoolFacts,
    RowShape,
    UncalibratedShape,
)
from engine_app.contracts.requests import ChatMessage, Limits
from engine_app.memory import (
    CalibrationPoint,
    CalibrationTable,
    LayoutMemoryModel,
    memory_in_use,
)
from engine_app.memory.calibration import TRANSIENT_FLOOR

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
    fewest_rows: int = 1


def calibrate(
    backend: ModelBackend,
    info: ModelInfo,
    budgets: Bytes,
    wanted: Sequence[Size],
    chunk_tokens: int,
    table: CalibrationTable,
    progress: Progress = lambda message: None,
    save: Callable[[CalibrationTable], None] = lambda table: None,
    stop: Callable[[], bool] = lambda: False,
) -> CalibrationTable:
    """Add what is missing. The model must be loaded, warm and idle.

    Sizes that cannot fit the budget are left out, because no plan can use them. `save` gets the
    table after every group, and `stop` is asked before every group.
    """
    fact = _idle_facts(backend, info, budgets)
    prompt = backend.tokenizer().render([ChatMessage("user", "calibrate the memory model")])

    def fits(rows: int, positions: int) -> bool:
        # A larger group never needs less than a smaller one that was measured.
        smaller = [
            p.peak * 6 // 5 for p in table.points if p.rows <= rows and p.positions <= positions
        ]
        return _fits(info, fact, rows, positions, max(smaller, default=0))

    for size in wanted:
        last = size.fewest_rows - 1
        for step in _doubling(size.most_rows, size.fewest_rows):
            top = max(
                (n for n in range(1, size.most_rows + 1) if fits(n, size.positions)), default=0
            )
            rows = min(step, top)
            if rows <= last:
                break
            last = rows
            if _is_known(table, rows, chunk_tokens, size.positions):
                continue
            if stop():
                return table
            progress(f"measuring memory: {rows} rows, {size.positions:,} positions")
            for point in _measure(backend, info, prompt, rows, size.positions, chunk_tokens):
                table = table.record(point)
            save(table)
    return table


def warm_up(backend: ModelBackend, prompt: Sequence[int], chunk_tokens: int) -> None:
    """Run one short request, so the first step that counts is like the others."""
    backend.create_group(0)
    backend.add_row(0, RowSpec("warm-up", tuple(prompt[:64]), 4))
    while backend.step(0, chunk_tokens).rows:
        pass
    backend.destroy_group(0)
    backend.synchronize()
    backend.release_unused()


# What the service measures. It cannot know its requests, so the sizes follow from its limits.


def service_sizes(limits: Limits, info: ModelInfo, rows_per_group: int) -> list[Size]:
    """Row lengths that double up to the full context, and the interactive reserve.

    A request is priced as the next larger size, so it is never priced as more than twice its
    length. The policy prices the reserve before most admissions, so that size is exact.
    """
    block, context = info.geometry.block_tokens, info.context_tokens
    positions = {context}
    length = 2 * block
    while length < context:
        positions.add(length)
        length *= 2
    reserve = limits.reserve_prompt_tokens + limits.reserve_output_tokens
    if reserve <= context:
        positions.add(min(-(-reserve // block) * block, context))
    rows = list(_doubling(min(limits.max_active, rows_per_group)))
    return [Size(p, n, fewest_rows=n) for p in sorted(positions) for n in rows]


def calibrate_service(
    backend: ModelBackend,
    info: ModelInfo,
    budgets: Bytes,
    limits: Limits,
    table: CalibrationTable,
    progress: Progress = lambda message: None,
    save: Callable[[CalibrationTable], None] = lambda table: None,
    stop: Callable[[], bool] = lambda: False,
) -> CalibrationTable:
    """Measure what a service with these limits and budgets can be asked to run.

    Doubling lengths leave a gap: a row may fit the budget while the next measured size, which
    sets its price, does not. The second pass measures the longest row that should fit, so such
    requests are not refused.
    """

    def run(wanted: Sequence[Size], table: CalibrationTable) -> CalibrationTable:
        return calibrate(
            backend, info, budgets, wanted, limits.chunk_tokens, table, progress, save, stop
        )

    rows_per_group = backend.capabilities().max_rows_per_group
    table = run(service_sizes(limits, info, rows_per_group), table)
    fact = _idle_facts(backend, info, budgets)
    edges = []
    for rows in _doubling(min(limits.max_active, rows_per_group)):
        possible = _longest(info, partial(_should_fit, info, fact, table, rows))
        served = _longest(info, partial(_is_served, info, fact, table, limits, rows))
        # The baseline moves a little between runs. Do not measure again for a small gain.
        if possible - served > served // 16:
            edges.append(Size(possible, rows, fewest_rows=rows))
    return run(edges, table)


def longest_row(table: CalibrationTable, chunk_tokens: int, rows: int = 1) -> int:
    """Prompt plus reply limit up to which a group of this many rows has prices. 0 for none."""
    longest = [
        max(
            (
                p.positions
                for p in table.points
                if p.kind == kind and p.rows >= rows and p.chunk_tokens >= chunk_tokens
            ),
            default=0,
        )
        for kind in KINDS
    ]
    return min(longest)


def _longest(info: ModelInfo, fits: Callable[[int], bool]) -> int:
    """The longest row that fits, in whole blocks or the full context. 0 for none."""
    block, context = info.geometry.block_tokens, info.context_tokens
    lengths = [context, *range(context // block * block, 0, -block)]
    return next((positions for positions in lengths if fits(positions)), 0)


def _should_fit(
    info: ModelInfo, fact: PoolFacts, table: CalibrationTable, rows: int, positions: int
) -> bool:
    """A guess: temporary memory grows with the size of the group, from the largest measured."""
    smaller = [p for p in table.points if 0 < p.rows <= rows and 0 < p.positions <= positions]
    area = max((p.rows * p.positions for p in smaller), default=0)
    peak = max((p.peak for p in smaller if p.rows * p.positions == area), default=0)
    temporary = peak * rows * positions * 6 // (area * 5) if area else 0
    return _fits(info, fact, rows, positions, temporary)


def _is_served(
    info: ModelInfo,
    fact: PoolFacts,
    table: CalibrationTable,
    limits: Limits,
    rows: int,
    positions: int,
) -> bool:
    """True if the table has a price for this group and the budget covers it."""
    shape = GroupShape((RowShape(positions - 1, 1),) * rows)
    try:
        temporary = max(
            table.transient(Operation(kind, shape, shape, limits.chunk_tokens)) for kind in KINDS
        )
    except UncalibratedShape:
        return False
    return _fits(info, fact, rows, positions, temporary)


def _idle_facts(backend: ModelBackend, info: ModelInfo, budgets: Bytes) -> PoolFacts:
    backend.synchronize()
    backend.release_unused()
    pool = info.geometry.pool
    baseline = memory_in_use(backend.measure()).get(pool, 0)
    return PoolFacts(budgets[pool], baseline, baseline)


def _fits(info: ModelInfo, fact: PoolFacts, rows: int, positions: int, temporary: int) -> bool:
    pool = info.geometry.pool
    model = LayoutMemoryModel(info.geometry, CalibrationTable("prices of cache only"))
    reserved = model.reserved(GroupShape((RowShape(positions - 1, 1),) * rows))
    peak = model.projected_peak({pool: fact}, reserved, {pool: max(TRANSIENT_FLOOR, temporary)})
    return peak[pool] <= fact.budget


def _doubling(limit: int, start: int = 1) -> Iterator[int]:
    rows = start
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
