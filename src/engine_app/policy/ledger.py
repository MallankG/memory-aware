"""Reservations and placement while one plan is being built."""

from collections.abc import Iterable
from dataclasses import dataclass
from operator import add, attrgetter

from engine_app.contracts.backend import GroupId
from engine_app.contracts.enums import ReasonCode, ServiceClass
from engine_app.contracts.memory import Bytes, OperationKind, RowShape
from engine_app.contracts.policy import GroupState

from .pricing import Facts, Layout, Peak, Pricer, Prices, Row, Sizes

NOTHING: Bytes = {}
MOST_LEDGERS = 2
"""For each set of prices."""


@dataclass(frozen=True, slots=True)
class Group:
    id: GroupId
    service_class: ServiceClass
    shapes: tuple[RowShape, ...]
    prefilling: bool
    paused: bool
    layout: Layout
    reserved: Sizes
    lifetime: Sizes

    @property
    def interactive(self) -> bool:
        return self.service_class is ServiceClass.INTERACTIVE


@dataclass(frozen=True, slots=True)
class Option:
    """One priced way to start a request."""

    target: Group | None
    """The group to join, or None for a new one."""
    reserved: Sizes
    lifetime: Sizes
    """Of the group after the admission."""
    peak: Peak


@dataclass(frozen=True, slots=True)
class Refusal:
    reason: ReasonCode
    peak: Bytes


@dataclass(frozen=True, slots=True)
class _Beside:
    """All groups but the one that a request may join."""

    interactive: Sizes
    other: Sizes
    both: Sizes
    lifetime: Sizes
    interactive_groups: int
    interactive_rows: int


@dataclass(frozen=True, slots=True)
class _Places:
    """Where requests of one class may go."""

    refusal: ReasonCode | None
    """No request of this class can start at all."""
    targets: tuple[tuple[Group | None, _Beside], ...] = ()
    """Groups to join, and None for a new one, each with all other groups."""
    group_refusal: ReasonCode | None = None


class Ledger:
    """Reservations of all groups. It never changes: an admission gives a new ledger.

    So its answers can be kept, and most plans find the same ledger as the plan before.
    """

    def __init__(self, groups: dict[GroupId, Group], prices: Prices, pricer: Pricer) -> None:
        self.groups = groups
        self._prices = prices
        self._pricer = pricer
        self._limits = prices.limits
        self._everything = self._without(None)
        self._places: dict[ServiceClass, _Places] = {}
        self.answers: dict[tuple[bool, bool], dict[Row, Option | Refusal]] = {}
        """Belongs to the planner, which knows the rules besides memory."""

    def with_request(
        self, option: Option, service_class: ServiceClass, row: RowShape, group_id: GroupId
    ) -> "Ledger":
        """After starting a request there."""
        target = option.target
        shapes = (*(target.shapes if target else ()), row)
        group = Group(
            group_id,
            service_class,
            shapes,
            True,
            False,
            self._prices.layout(shapes),
            option.reserved,
            option.lifetime,
        )
        return Ledger({**self.groups, group_id: group}, self._prices, self._pricer)

    def _without(self, target: Group | None) -> _Beside:
        """Sums over the other groups. The same for every request, so they are made once."""
        interactive = other = lifetime = self._prices.nothing
        groups = rows = 0
        for group in self.groups.values():
            if group is target:
                continue
            if group.interactive:
                interactive = tuple(map(add, interactive, group.reserved))
                groups += 1
                rows += len(group.shapes)
            else:
                other = tuple(map(add, other, group.reserved))
            lifetime = tuple(map(max, lifetime, group.lifetime))
        both = tuple(map(add, interactive, other))
        return _Beside(interactive, other, both, lifetime, groups, rows)

    # Pricing

    def _peak(self, beside: _Beside, reserved: Sizes, lifetime: Sizes) -> Peak:
        """With a group that costs this much beside the others."""
        # Covers every group, so an admission can never leave another group unable to run.
        return self._pricer.peak(
            tuple(map(add, beside.both, reserved)), tuple(map(max, beside.lifetime, lifetime))
        )

    def _keeps_reserve(self, row: Row, option: Option, beside: _Beside) -> bool:
        """A reference interactive request would still fit. Always true for interactive work."""
        return row.interactive or self._prices.keeps_reserve(
            self._pricer,
            beside.interactive,
            tuple(map(add, beside.other, option.reserved)),
            tuple(map(max, beside.lifetime, option.lifetime)),
        )

    def _within_reserve(self, row: Row, option: Option, beside: _Beside) -> bool:
        """Interactive work as a whole would stay inside its reserve."""
        limits = self._limits
        held, groups, rows = beside.interactive, beside.interactive_groups, beside.interactive_rows
        if row.interactive:
            held = tuple(map(add, held, option.reserved))
            groups += 1
            rows += 1 + (len(option.target.shapes) if option.target else 0)
        return (
            groups <= limits.reserved_interactive_groups
            and rows <= limits.reserved_interactive_rows
            and all(map(int.__le__, held, self._prices.reference))
        )

    def step_fits(self, group: Group, chunk: int) -> bool:
        # One label per step, also when it mixes both. The engine must measure under the same one.
        kind: OperationKind = "prefill" if group.prefilling else "decode"
        transient = group.layout.step(kind, chunk)
        return (
            transient is not None and self._pricer.peak(self._everything.both, transient).fits
        )

    def is_servable(self, row: Row) -> bool:
        """On this ledger, the request fits in a new group without using the reserve."""
        cost = self._prices.new_group.cost(row)
        if cost is None:
            return False
        option = Option(None, *cost, self._peak(self._everything, *cost))
        return option.peak.fits and self._keeps_reserve(row, option, self._everything)

    # Placement

    def place(self, row: Row, confined: bool) -> Option | Refusal:
        """Choose where a request goes. `confined` keeps interactive work inside its reserve."""
        places = self._places.get(row.service_class)
        if places is None:
            places = self._places[row.service_class] = self._find_places(row.service_class)
        if places.refusal is not None:
            return Refusal(places.refusal, NOTHING)

        peaks: list[Peak] = []
        fitting: list[tuple[Option, _Beside]] = []
        is_possible = False
        for target, beside in places.targets:
            layout = target.layout if target else self._prices.new_group
            if target and not layout.padding(row)[1]:
                continue
            is_possible = True
            cost = layout.cost(row)
            if cost is not None:
                peak = self._peak(beside, *cost)
                peaks.append(peak)
                if peak.fits:
                    fitting.append((Option(target, *cost, peak), beside))
        # Work that needs the whole engine may use the reserve, but only on an idle engine.
        feasible = [i for i in fitting if not self.groups or self._keeps_reserve(row, *i)]
        allowed = [o for o, b in feasible if not confined or self._within_reserve(row, o, b)]
        if allowed:
            return self._best(row, allowed)

        if feasible:
            reason = ReasonCode.WAIT_PROTECTED_REQUEST
        elif fitting:
            reason = ReasonCode.WAIT_INTERACTIVE_RESERVE
        elif is_possible:
            reason = ReasonCode.WAIT_MEMORY
        elif places.targets:
            reason = ReasonCode.WAIT_PADDING
        else:
            assert places.group_refusal is not None
            reason = places.group_refusal
        if not peaks:
            return Refusal(reason, NOTHING)
        lowest = peaks[0]
        if any(peak is not lowest for peak in peaks):
            lowest = min(peaks, key=self._pricer.tightness)
        return Refusal(reason, lowest.bytes)

    def _find_places(self, service_class: ServiceClass) -> _Places:
        refusal = self._row_refusal(service_class)
        if refusal is not None:
            return _Places(refusal)
        targets: list[tuple[Group | None, _Beside]] = [
            (group, self._without(group))
            for group in self.groups.values()
            if group.service_class is service_class and not group.paused
        ]
        refusal = self._group_refusal(service_class)
        if refusal is None:
            targets.append((None, self._everything))
        return _Places(None, tuple(targets), refusal)

    def _row_refusal(self, service_class: ServiceClass) -> ReasonCode | None:
        limits = self._limits
        rows = sum(len(g.shapes) for g in self.groups.values())
        if rows >= limits.max_active:
            return ReasonCode.WAIT_ROW_SLOT
        if service_class is ServiceClass.INTERACTIVE:
            return None
        other_rows = rows - self._everything.interactive_rows
        if other_rows >= limits.max_active - limits.reserved_interactive_rows:
            return ReasonCode.WAIT_INTERACTIVE_RESERVE
        return None

    def _group_refusal(self, service_class: ServiceClass) -> ReasonCode | None:
        limits = self._limits
        classes = [g.service_class for g in self.groups.values()]
        if len(classes) >= limits.max_groups:
            return ReasonCode.WAIT_GROUP_SLOT
        if service_class is ServiceClass.INTERACTIVE:
            return None
        if (
            service_class is ServiceClass.BACKGROUND
            and classes.count(service_class) >= limits.max_background_groups
        ):
            return ReasonCode.WAIT_GROUP_SLOT
        others = len(classes) - classes.count(ServiceClass.INTERACTIVE)
        if others >= limits.max_groups - limits.reserved_interactive_groups:
            return ReasonCode.WAIT_INTERACTIVE_RESERVE
        return None

    def _best(self, row: Row, options: list[Option]) -> Option:
        percent = self._limits.comfort_percent
        comfortable = [
            (o.target.layout.padding(row)[0], o.target.id, o)
            for o in options
            if o.target is not None and self._pricer.is_comfortable(o.peak, percent)
        ]
        if comfortable:
            return min(comfortable, key=lambda item: item[:2])[2]
        # Options are in the order of group IDs, a new group last, and the first of equals wins.
        return min(options, key=lambda o: self._pricer.tightness(o.peak))


def ledger_for(states: Iterable[GroupState], facts: Facts, prices: Prices) -> Ledger:
    """The reservations of running work. The same ledger as before, if nothing has changed."""
    groups = {}
    for state in sorted(states, key=attrgetter("id")):
        shapes = tuple([row.shape for row in state.rows])
        prefilling = any([row.prompt_done < row.shape.prompt_tokens for row in state.rows])
        layout = prices.layout(shapes)
        groups[state.id] = Group(
            state.id,
            state.service_class,
            shapes,
            prefilling,
            state.paused,
            layout,
            layout.reserved,
            layout.lifetime(prefilling),
        )
    reserved = prices.nothing
    for group in groups.values():
        reserved = tuple(map(add, reserved, group.reserved))
    pricer = prices.pricer(facts, reserved)
    for known in pricer.ledgers:
        if known.groups == groups:
            return known
    ledger = Ledger(groups, prices, pricer)
    pricer.ledgers = (ledger, *pricer.ledgers[: MOST_LEDGERS - 1])
    return ledger
