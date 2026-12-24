"""The demonstration of PRD section 13 on the real platform of this computer.

The steps are those of test_demonstration.py. Only the fixtures differ, see conftest.py. With the
tiny model this proves that the parts are connected on this system, and nothing about speed.
"""

import psutil
from e2e.platforms import real_engine
from e2e.service import REAL_MODEL, Service, StartService
from e2e.test_demonstration import (  # noqa: F401
    test_demonstration_1_2_3_and_6_all_classes_progress,
    test_demonstration_4_a_full_queue_explains_itself,
    test_demonstration_5_pressure_slows_explains_and_recovers,
)

from engine_app.contracts.memory import MIB


def test_plt_01_the_service_reads_this_computer(start: StartService, operator: str) -> None:
    """Fails if a simulated platform or backend was used by mistake."""
    service: Service = start()
    status = service.status(operator)
    pools = {pool["id"]: pool for pool in status["pools"]}
    (expected,) = real_engine.real_platform().create().pools()
    system = pools.get("unified") or pools["host"]
    assert system["total"] == expected.total <= psutil.virtual_memory().total
    assert 0 < system["available"] <= system["total"]
    if REAL_MODEL is None:
        cells = pools["cells:unified"]
        assert cells["total"] % (256 * 128) == 0, "a cell of the tiny model has 128 bytes"
        resident = service.worker().memory_info().rss
        assert 0.3 * resident < system["in_use"] < 3 * resident + 200 * MIB
    assert not status["missing_sensors"]
    print(f"pools: {', '.join(pools)}. pressure: {status['pressure_source']}")
    assert service.stop() == 0
