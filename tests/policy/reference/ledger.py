"""Reservations and placement while one plan is being built."""

from collections.abc import Iterable
from dataclasses import dataclass, field
from fractions import Fraction

from engine_app.contracts.backend import GroupId
from engine_app.contracts.enums import ReasonCode, ServiceClass
from engine_app.contracts.memory import (
    Bytes,
    GroupShape,
    MemoryModel,
    OperationKind,
    RowShape,
    UncalibratedShape,
)
from engine_app.contracts.policy import GroupState
from engine_app.contracts.requests import Limits

from .pricing import Facts, Pricer, add, highest, idle


@dataclass(frozen=True, slots=True)
class Group:
    id: GroupId
    service_class: ServiceClass
    shape: GroupShape
    prompt_left: tuple[int, ...]
    reserved: Bytes
    lifetime: Bytes
    last_dispatch: int = 0
    paused: bool = False

    @property
    def interactive(self) -> bool:
        return self.service_class is ServiceClass.INTERACTIVE


@dataclass(frozen=True, slots=True)
class Option:
    """One priced way to start a request."""

    group: Group
    """The group as it would be after the admission."""
    is_new: bool
    padding: Fraction
    peak: Bytes
    fits: bool
    keeps_reserve: bool
    """A reference interactive request would still fit. Always true for interactive work."""
    within_reserve: bool
    """Interactive work as a whole would stay inside its reserve."""


@dataclass(frozen=True, slots=True)
class Refusal:
    reason: ReasonCode
    peak: Bytes = field(default_factory=dict)


class Ledger:
    """Reservations of all groups, including those the plan has already admitted."""

    def __init__(
        self,
        groups: Iterable[GroupState],
        next_group_id: GroupId,
        facts: Facts,
        limits: Limits,
        memory: MemoryModel,
        chunk: int,
    ) -> None:
        self._pricer = Pricer(memory, facts)
        self._limits = limits
        self._memory = memory
        self._chunk = chunk
        self._next_id = next_group_id
        self.groups = {g.id: self._load(g) for g in sorted(groups, key=lambda g: g.id)}
        self._outcomes: dict[tuple[ServiceClass, RowShape, bool], Option | Refusal] = {}

        reference = GroupShape(
            (RowShape(limits.reserve_prompt_tokens, limits.reserve_output_tokens),)
        )
        self._reference = memory.reserved(reference)
        self._reference_lifetime: Bytes | None
        try:
            self._reference_lifetime = self._pricer.lifetime(reference, True, chunk)
        except UncalibratedShape:
            self._reference_lifetime = None

    def _load(self, state: GroupState) -> Group:
        left = tuple(max(0, row.shape.prompt_tokens - row.prompt_done) for row in state.rows)
        try:
            lifetime = self._pricer.lifetime(state.shape, any(left), self._chunk)
        except UncalibratedShape:
            lifetime = {}  # It cannot run, so it must not hold back other groups.
        return Group(
            state.id,
            state.service_class,
            state.shape,
            left,
            self._memory.reserved(state.shape),
            lifetime,
            state.last_dispatch,
            state.paused,
        )

    def when_idle(self) -> "Ledger":
        return Ledger((), 1, idle(self._pricer.facts), self._limits, self._memory, self._chunk)

    def commit(self, option: Option) -> None:
        self.groups[option.group.id] = option.group
        if option.is_new:
            self._next_id += 1
        self._outcomes.clear()

    # Pricing

    def price(
        self, service_class: ServiceClass, row: RowShape, target: Group | None = None
    ) -> Option | None:
        """Price a join, or a new group if there is no target. None if it is not calibrated."""
        before = target.shape if target else GroupShape()
        after = GroupShape((*before.rows, row))
        try:
            lifetime = self._pricer.lifetime(after, True, self._chunk)
            if target:
                join = self._pricer.transient(("join",), before, after, self._chunk)
                lifetime = highest((lifetime, join))
            group = Group(
                target.id if target else self._next_id,
                service_class,
                after,
                (*(target.prompt_left if target else ()), row.prompt_tokens),
                self._memory.reserved(after),
                lifetime,
                target.last_dispatch if target else 0,
            )
        except UncalibratedShape:
            return None

        groups = [g for g in self.groups.values() if g is not target] + [group]
        interactive = [g for g in groups if g.interactive]
        held_interactive = add(g.reserved for g in interactive)
        held_other = add(g.reserved for g in groups if not g.interactive)
        reserved = add((held_interactive, held_other))
        # Covers every group, so an admission can never leave another group unable to run.
        transient = highest(g.lifetime for g in groups)
        peak = self._pricer.peak(reserved, transient)
        limits = self._limits
        return Option(
            group=group,
            is_new=target is None,
            padding=self._memory.padding_share(after),
            peak=peak,
            fits=self._pricer.fits(reserved, peak),
            keeps_reserve=group.interactive
            or self._keeps_reserve(held_interactive, held_other, transient),
            within_reserve=len(interactive) <= limits.reserved_interactive_groups
            and sum(len(g.shape.rows) for g in interactive) <= limits.reserved_interactive_rows
            and all(size <= self._reference.get(p, 0) for p, size in held_interactive.items()),
        )

    def _keeps_reserve(self, interactive: Bytes, other: Bytes, transient: Bytes) -> bool:
        """Running interactive work uses the reserve first, so only the rest is kept free."""
        if self._reference_lifetime is None:
            return False
        reserved = add((other, highest((interactive, self._reference))))
        peak = self._pricer.peak(reserved, highest((transient, self._reference_lifetime)))
        return self._pricer.fits(reserved, peak)

    def step_fits(self, group: Group, chunk: int) -> bool:
        # One label per step, also when it mixes both. The engine must measure under the same one.
        kind: OperationKind = "prefill" if any(group.prompt_left) else "decode"
        try:
            transient = self._pricer.transient((kind,), group.shape, group.shape, chunk)
        except UncalibratedShape:
            return False
        reserved = add(g.reserved for g in self.groups.values())
        return self._pricer.fits(reserved, self._pricer.peak(reserved, transient))

    # Placement

    def place(self, service_class: ServiceClass, row: RowShape, confined: bool) -> Option | Refusal:
        """Choose where a request goes. `confined` keeps interactive work inside its reserve."""
        key = (service_class, row, confined)
        if key not in self._outcomes:
            self._outcomes[key] = self._place(service_class, row, confined)
        return self._outcomes[key]

    def _place(
        self, service_class: ServiceClass, row: RowShape, confined: bool
    ) -> Option | Refusal:
        if (reason := self._row_refusal(service_class)) is not None:
            return Refusal(reason)

        joinable = [
            g for g in self.groups.values() if g.service_class is service_class and not g.paused
        ]
        compact = [g for g in joinable if self._padding_allowed(g, row)]
        slot_refusal = self._group_refusal(service_class)
        targets: list[Group | None] = [*compact]
        if slot_refusal is None:
            targets.append(None)

        priced = [o for t in targets if (o := self.price(service_class, row, t)) is not None]
        fitting = [o for o in priced if o.fits]
        # Work that needs the whole engine may use the reserve, but only on an idle engine.
        feasible = [o for o in fitting if o.keeps_reserve or not self.groups]
        allowed = [o for o in feasible if o.within_reserve or not confined]
        if allowed:
            return self._best(allowed)

        if feasible:
            reason = ReasonCode.WAIT_PROTECTED_REQUEST
        elif fitting:
            reason = ReasonCode.WAIT_INTERACTIVE_RESERVE
        elif targets:
            reason = ReasonCode.WAIT_MEMORY
        elif joinable:
            reason = ReasonCode.WAIT_PADDING
        else:
            assert slot_refusal is not None
            reason = slot_refusal
        return Refusal(reason, min(priced, key=self._tightness).peak if priced else {})

    def _row_refusal(self, service_class: ServiceClass) -> ReasonCode | None:
        limits = self._limits
        rows = sum(len(g.shape.rows) for g in self.groups.values())
        if rows >= limits.max_active:
            return ReasonCode.WAIT_ROW_SLOT
        if service_class is ServiceClass.INTERACTIVE:
            return None
        other_rows = sum(len(g.shape.rows) for g in self.groups.values() if not g.interactive)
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

    def _padding_allowed(self, group: Group, row: RowShape) -> bool:
        share = self._memory.padding_share(GroupShape((*group.shape.rows, row)))
        return share * 100 <= self._limits.max_padding_percent

    def _best(self, options: list[Option]) -> Option:
        comfortable = [o for o in options if not o.is_new and self._is_comfortable(o)]
        if comfortable:
            return min(comfortable, key=lambda o: (o.padding, o.group.id))
        return min(options, key=lambda o: (self._tightness(o), o.group.id))

    def _is_comfortable(self, option: Option) -> bool:
        percent = self._limits.comfort_percent
        return all(
            option.peak.get(pool, 0) * 100 <= fact.budget * percent
            for pool, fact in self._pricer.facts.items()
        )

    def _tightness(self, option: Option) -> list[Fraction]:
        """Used share of each budget, fullest pool first. Compares plans over several pools."""
        return sorted(
            (
                Fraction(option.peak.get(pool, 0), max(1, fact.budget))
                for pool, fact in self._pricer.facts.items()
            ),
            reverse=True,
        )

    def is_servable(self, service_class: ServiceClass, row: RowShape) -> bool:
        """On this ledger, the request fits in a new group without using the reserve."""
        option = self.price(service_class, row)
        return option is not None and option.fits and option.keeps_reserve
