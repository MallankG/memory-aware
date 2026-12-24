"""Run by test_windows_processes.py in a console of its own, so a mistake cannot stop pytest.

Starts children, stops them and prints what happened as one line of JSON.
"""

import json
import subprocess
import sys
import time
from typing import Any

import psutil

from engine_app.platforms.windows.processes import can_ask, stop_process
from engine_app.platforms.windows.system import WindowsSystem, load

NEW_CONSOLE, NEW_GROUP, NO_WINDOW = 0x10, 0x200, 0x08000000
GRACE_S = 1.0

# Unlike Ctrl+C, Ctrl+Break does not wake a sleeping Python, so sleep in short steps.
REPORT = "print(os.getpid(), flush=True)\nwhile True: time.sleep(0.05)"
POLITE = (
    "import os, signal, sys, time; "
    f"signal.signal(signal.SIGBREAK, lambda *_: sys.exit(7)); {REPORT}"
)
PLAIN = f"import os, time; {REPORT}"
STUBBORN = f"import os, signal, time; signal.signal(signal.SIGBREAK, signal.SIG_IGN); {REPORT}"


def start(program: str, flags: int) -> tuple[subprocess.Popen[bytes], int]:
    child = subprocess.Popen(
        [sys.executable, "-c", program],
        creationflags=flags,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    assert child.stdout is not None
    return child, int(child.stdout.readline())


def try_it(system: WindowsSystem, program: str, flags: int) -> dict[str, Any]:
    # In a virtual environment the second number is another process: the real Python.
    child, python = start(program, flags)
    asked, group = can_ask(system, child.pid), system.process_group(child.pid)
    began = time.monotonic()
    stop_process(system, child.pid, GRACE_S)
    return {
        "can_ask": asked,
        "leads_group": group == child.pid,
        "seconds": time.monotonic() - began,
        "code": child.wait(5),
        "python_gone": not psutil.pid_exists(python),
    }


def main() -> None:
    if "--no-console" in sys.argv:
        # Starting this program without a console is not enough: python.exe of a virtual
        # environment then starts the real Python, which gets a new console.
        assert load("kernel32").FreeConsole()
    system = WindowsSystem()
    bystander, _ = start(PLAIN, 0)
    neighbour, _ = start(PLAIN, NEW_GROUP)
    result: dict[str, Any] = {
        "console": len(system.console_processes()),
        "polite": try_it(system, POLITE, NEW_GROUP),
        "default": try_it(system, PLAIN, NEW_GROUP),
        "stubborn": try_it(system, STUBBORN, NEW_GROUP),
        "same_group": try_it(system, POLITE, 0),
        "own_console": try_it(system, POLITE, NEW_CONSOLE | NEW_GROUP),
        "no_window": try_it(system, POLITE, NO_WINDOW | NEW_GROUP),
    }
    time.sleep(0.5)  # An event sent by mistake would have arrived by now.
    result["others_alive"] = bystander.poll() is None and neighbour.poll() is None
    for other in (bystander, neighbour):
        stop_process(system, other.pid, 0)
        other.wait(5)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
