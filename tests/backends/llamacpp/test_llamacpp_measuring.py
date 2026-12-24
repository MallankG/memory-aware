"""`engine calibrate` measures in a child process, here with the real library."""

from engine_app.contracts.memory import MIB, UNIFIED
from engine_app.contracts.requests import Limits, ModelRef
from engine_app.engine.calibration import longest_row
from engine_app.memory import CalibrationTable
from engine_app.worker.measuring import MeasureJob, measure_in_child


def test_a_child_measures_a_model_with_cells(tiny_model: ModelRef) -> None:
    saved: list[CalibrationTable] = []
    job = MeasureJob(tiny_model, {UNIFIED: 2048 * MIB}, Limits(max_active=2), automatic=True)
    result = measure_in_child(job, save=saved.append)
    assert result.complete and result.table == saved[-1]
    assert "llama-cpp-python" in result.table.source
    assert longest_row(result.table, 256) > 512
