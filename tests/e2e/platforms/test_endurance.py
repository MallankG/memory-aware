"""The 24-hour run of gate G4. Without the variables below it is a trial of some seconds.

bench/final/g4_endurance.py starts the real run and judges it.
"""

import os
from pathlib import Path

from e2e.platforms.endurance import Endurance, Plan
from e2e.service import Installation, StartService

DURATION = "ENGINE_ENDURANCE_S"
FOLDER = "ENGINE_ENDURANCE_FOLDER"
TRIAL_S = 30.0


def test_g4_mixed_work_ends_with_the_memory_it_began_with(
    start: StartService,
    installation: Installation,
    editor: str,
    chat: str,
    review: str,
    operator: str,
    tmp_path: Path,
) -> None:
    plan = Plan.of(float(os.environ.get(DURATION, TRIAL_S)))
    folder = Path(os.environ.get(FOLDER, tmp_path))
    service = start({"queue_timeout_s": {"interactive": 600, "normal": 1800, "background": 1800}})
    keys = {"editor": editor, "chat": chat, "review": review}
    result = Endurance(installation, service, keys, operator, plan, folder).run()
    assert not result.problem, result.problem
    assert result.ledger_empty
    assert result.done["killed"] and result.done["warning"] and result.done["critical"]
    assert result.endings["completed"]
    assert service.stop() == 0
