"""Cache memory promised to requests.

The engine thread owns the ledger, like the backend. It therefore has no locks, and no other
thread may call it.
"""

from collections import Counter
from collections.abc import Collection
from dataclasses import dataclass, field
from enum import StrEnum

from engine_app.contracts.backend import GroupId
from engine_app.contracts.memory import Bytes, GroupShape, MemoryModel, RowShape
from engine_app.contracts.requests import RequestId


class LedgerError(Exception):
    """The ledger was used wrongly. Nothing changed."""


class Stage(StrEnum):
    ACTIVE = "active"
    RELEASING = "releasing"
    """The request has ended, but its memory may still be in use."""
    RELEASED = "released"


@dataclass(frozen=True, slots=True)
class Reservation:
    """Handle for one admitted row."""

    serial: int
    group_id: GroupId
    request_id: RequestId
    shape: RowShape
    ledger: object = field(repr=False)


class ReservationLedger:
    """Charges whole groups, because padding makes a row's cost depend on its neighbours."""

    def __init__(self, model: MemoryModel) -> None:
        self._model = model
        self._identity = object()
        self._serial = 0
        self._stages: dict[Reservation, Stage] = {}
        """Rows that are still charged, in order of admission."""
        self._charges: dict[GroupId, Bytes] = {}

    def reserve(self, group_id: GroupId, request_id: RequestId, shape: RowShape) -> Reservation:
        """Charge a row before any device work for it. Reprices its whole group.

        The policy has already checked the budget. The ledger only keeps count.
        """
        if any(held.request_id == request_id for held in self._stages):
            raise LedgerError(f"request {request_id} already has a reservation")
        row = Reservation(self._serial + 1, group_id, request_id, shape, self._identity)
        charge = self._price((*self.reservations(group_id), row))
        self._serial = row.serial
        self._stages[row] = Stage.ACTIVE
        self._charges[group_id] = charge
        return row

    def begin_release(self, row: Reservation) -> bool:
        """The request ended. Its bytes stay charged until finish_release().

        Returns False if another ending got there first, which is harmless.
        """
        if self.stage(row) is not Stage.ACTIVE:
            return False
        self._stages[row] = Stage.RELEASING
        return True

    def finish_release(self, row: Reservation) -> bool:
        """Cleanup on the device is confirmed, so return the bytes and reprice the group.

        Returns False if the row was already released, which is harmless.
        """
        stage = self.stage(row)
        if stage is Stage.RELEASED:
            return False
        if stage is Stage.ACTIVE:
            raise LedgerError(f"call begin_release before finish_release for {row.request_id}")
        remaining = tuple(held for held in self.reservations(row.group_id) if held != row)
        charge = self._price(remaining) if remaining else None
        del self._stages[row]
        if charge is None:
            del self._charges[row.group_id]
        else:
            self._charges[row.group_id] = charge
        return True

    def stage(self, row: Reservation) -> Stage:
        if row.ledger is not self._identity:
            raise LedgerError(f"the reservation of {row.request_id} belongs to another ledger")
        return self._stages.get(row, Stage.RELEASED)

    def reservations(self, group_id: GroupId | None = None) -> tuple[Reservation, ...]:
        """Rows still charged, oldest first, including those being released."""
        return tuple(r for r in self._stages if group_id is None or r.group_id == group_id)

    def shape(self, group_id: GroupId) -> GroupShape:
        """The shape a group is charged for. Empty for an unknown group."""
        return GroupShape(tuple(row.shape for row in self.reservations(group_id)))

    @property
    def group_ids(self) -> Collection[GroupId]:
        return self._charges.keys()

    def reserved(self) -> Bytes:
        """K: everything charged now, per pool. Empty when nothing is reserved."""
        total: Counter[str] = Counter()
        for charge in self._charges.values():
            total.update(charge)
        return dict(total)

    def _price(self, rows: tuple[Reservation, ...]) -> Bytes:
        charge = dict(self._model.reserved(GroupShape(tuple(row.shape for row in rows))))
        for pool, amount in charge.items():
            if type(amount) is not int or amount < 0:
                raise LedgerError(f"the price for {pool} is not a whole number of bytes: {amount}")
        return charge
