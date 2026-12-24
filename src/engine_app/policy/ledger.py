"""Reservations and placement while one plan is being built."""

from collections.abc import Iterable
from dataclasses import dataclass, field
from fractions import Fraction

from engine_app.contracts.backend import GroupId
from engine_app.contracts.enums import ReasonCode, ServiceClass
from engine_app.contracts.memory import Bytes, OperationKind, RowShape
from engine_app.contracts.policy import GroupState

from .pricing import Facts, Joined, Layout, Pricer, Prices, Row, add, highest


@dataclass(frozen=True, slots=True)
class Group:
    id: GroupId
    service_class: ServiceClass
    shapes: tuple[RowShape, ...]
    prefilling: bool
    layout: Layout
    reserved: Bytes
    lifetime: Bytes
    last_dispatch: int = 0
    paused: bool = False

    @property
    def interactive(self) -> bool:
        return self.service_class is ServiceClass.INTERACTIVE


@dataclass(slots=True)
class Option:
    """One priced way to start a request."""

    target: Group | None
    """The group to join, or None for a new one."""
    joined: Joined
    padding: Fraction
    peak: Bytes
    fits: bool


@dataclass(frozen=True, slots=True)
class Refusal:
    reason: ReasonCode
    peak: Bytes = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class _Beside:
    """All groups but the one that a request may join."""

    interactive: Bytes
    other: Bytes
    lifetime: Bytes
    interactive_groups: int
    interactive_rows: int


@dataclass(frozen=True, slots=True)
class _Places:
    """Where requests of one class may go."""

    refusal: ReasonCode | None
    """No request of this class can start at all."""
    joinable: tuple[Group, ...] = ()
    group_refusal: ReasonCode | None = None


class Ledger:
    """Reservations of all groups, including those the plan has already admitted."""

    def __init__(
        self, groups: Iterable[GroupState], next_group_id: GroupId, facts: Facts, prices: Prices
    ) -> None:
        self._prices = prices
        self._pricer = Pricer(prices.memory, facts)
        self._limits = prices.limits
        self._next_id = next_group_id
        self.groups = {g.id: self._load(g) for g in sorted(groups, key=lambda g: g.id)}
        self._beside: dict[GroupId | None, _Beside] = {}
        self._places: dict[ServiceClass, _Places] = {}

    def _load(self, state: GroupState) -> Group:
        shapes = tuple(row.shape for row in state.rows)
        prefilling = any(row.prompt_done < row.shape.prompt_tokens for row in state.rows)
        layout = self._prices.layout(shapes)
        return Group(
            state.id,
            state.service_class,
            shapes,
            prefilling,
            layout,
            layout.reserved,
            layout.lifetime(prefilling),
            state.last_dispatch,
            state.paused,
        )

    def commit(self, option: Option, service_class: ServiceClass, row: RowShape) -> GroupId:
        """Start a request there. The next refusals and prices include it."""
        target, joined = option.target, option.joined
        shapes = (*(target.shapes if target else ()), row)
        group = Group(
            target.id if target else self._next_id,
            service_class,
            shapes,
            True,
            self._prices.layout(shapes),
            joined.reserved,
            joined.lifetime,
            target.last_dispatch if target else 0,
        )
        self.groups[group.id] = group
        if target is None:
            self._next_id += 1
        self._beside.clear()
        self._places.clear()
        return group.id

    # Pricing

    def _besides(self, target: Group | None) -> _Beside:
        """Sums over the other groups. The same for every request, so they are made once."""
        key = target.id if target else None
        found = self._beside.get(key)
        if found is None:
            interactive: Bytes = {}
            other: Bytes = {}
            lifetime: Bytes = {}
            groups = rows = 0
            for group in self.groups.values():
                if group is target:
                    continue
                if group.interactive:
                    interactive = add(interactive, group.reserved)
                    groups += 1
                    rows += len(group.shapes)
                else:
                    other = add(other, group.reserved)
                lifetime = highest(lifetime, group.lifetime)
            found = self._beside[key] = _Beside(interactive, other, lifetime, groups, rows)
        return found

    def _price(self, row: Row, target: Group | None) -> Option | None:
        """Price a join, or a new group if there is no target. None if it is not calibrated."""
        layout = target.layout if target else self._prices.new_group
        joined = layout.joined(row.shape)
        if joined is None:
            return None
        beside = self._besides(target)
        reserved = add(add(beside.interactive, beside.other), joined.reserved)
        # Covers every group, so an admission can never leave another group unable to run.
        peak = self._pricer.peak(reserved, highest(beside.lifetime, joined.lifetime))
        fits = self._pricer.fits(reserved, peak)
        return Option(target, joined, layout.padding(row.shape)[0], peak, fits)

    def _keeps_reserve(self, row: Row, option: Option) -> bool:
        """A reference interactive request would still fit. Always true for interactive work."""
        if row.interactive:
            return True
        beside = self._besides(option.target)
        return self._prices.keeps_reserve(
            self._pricer,
            beside.interactive,
            add(beside.other, option.joined.reserved),
            highest(beside.lifetime, option.joined.lifetime),
        )

    def _within_reserve(self, row: Row, option: Option) -> bool:
        """Interactive work as a whole would stay inside its reserve."""
        beside, limits = self._besides(option.target), self._limits
        held, groups, rows = beside.interactive, beside.interactive_groups, beside.interactive_rows
        if row.interactive:
            held = add(held, option.joined.reserved)
            groups += 1
            rows += 1 + (len(option.target.shapes) if option.target else 0)
        return (
            groups <= limits.reserved_interactive_groups
            and rows <= limits.reserved_interactive_rows
            and all(size <= self._prices.reference.get(p, 0) for p, size in held.items())
        )

    def step_fits(self, group: Group, chunk: int) -> bool:
        # One label per step, also when it mixes both. The engine must measure under the same one.
        kind: OperationKind = "prefill" if group.prefilling else "decode"
        transient = group.layout.step(kind, chunk)
        if transient is None:
            return False
        everything = self._besides(None)
        reserved = add(everything.interactive, everything.other)
        return self._pricer.fits(reserved, self._pricer.peak(reserved, transient))

    def is_servable(self, row: Row) -> bool:
        """On this ledger, the request fits in a new group without using the reserve."""
        option = self._price(row, None)
        return option is not None and option.fits and self._keeps_reserve(row, option)

    # Placement

    def place(self, row: Row, confined: bool) -> Option | Refusal:
        """Choose where a request goes. `confined` keeps interactive work inside its reserve."""
        places = self._places.get(row.service_class)
        if places is None:
            places = self._places[row.service_class] = self._find_places(row.service_class)
        if places.refusal is not None:
            return Refusal(places.refusal)

        compact = [g for g in places.joinable if g.layout.padding(row.shape)[1]]
        priced = [o for g in compact if (o := self._price(row, g)) is not None]
        if places.group_refusal is None and (new := self._price(row, None)) is not None:
            priced.append(new)
        fitting = [o for o in priced if o.fits]
        # Work that needs the whole engine may use the reserve, but only on an idle engine.
        feasible = [o for o in fitting if not self.groups or self._keeps_reserve(row, o)]
        allowed = [o for o in feasible if not confined or self._within_reserve(row, o)]
        if allowed:
            return self._best(allowed)

        if feasible:
            reason = ReasonCode.WAIT_PROTECTED_REQUEST
        elif fitting:
            reason = ReasonCode.WAIT_INTERACTIVE_RESERVE
        elif compact or places.group_refusal is None:
            reason = ReasonCode.WAIT_MEMORY
        elif places.joinable:
            reason = ReasonCode.WAIT_PADDING
        else:
            reason = places.group_refusal
        if len(priced) < 2:
            return Refusal(reason, priced[0].peak if priced else {})
        return Refusal(reason, min((o.peak for o in priced), key=self._pricer.tightness))

    def _find_places(self, service_class: ServiceClass) -> _Places:
        refusal = self._row_refusal(service_class)
        if refusal is not None:
            return _Places(refusal)
        return _Places(
            None,
            tuple(
                g for g in self.groups.values() if g.service_class is service_class and not g.paused
            ),
            self._group_refusal(service_class),
        )

    def _row_refusal(self, service_class: ServiceClass) -> ReasonCode | None:
        limits = self._limits
        rows = sum(len(g.shapes) for g in self.groups.values())
        if rows >= limits.max_active:
            return ReasonCode.WAIT_ROW_SLOT
        if service_class is ServiceClass.INTERACTIVE:
            return None
        other_rows = sum(len(g.shapes) for g in self.groups.values() if not g.interactive)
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

    def _best(self, options: list[Option]) -> Option:
        percent = self._limits.comfort_percent
        comfortable = [
            (o.padding, o.target.id, o)
            for o in options
            if o.target is not None and self._pricer.is_comfortable(o.peak, percent)
        ]
        if comfortable:
            return min(comfortable, key=lambda item: item[:2])[2]
        return min(
            options,
            key=lambda o: (
                self._pricer.tightness(o.peak),
                o.target.id if o.target else self._next_id,
            ),
        )
