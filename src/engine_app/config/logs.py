"""Log output that cannot repeat prompts, replies, keys or private paths (SEC-4).

Exception messages often quote their input. So errors are shown as types and code
positions, without the message.
"""

import logging
import re
import traceback
from typing import Any, Literal


def describe_error(error: BaseException) -> str:
    """The exception, its causes and where they were raised. No messages."""
    lines: list[str] = []
    seen: set[int] = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        lines.append(f"{'caused by ' if lines else ''}{type(current).__name__}")
        for frame, line in traceback.walk_tb(current.__traceback__):
            module = frame.f_globals.get("__name__", "?")
            lines.append(f"  {module}:{line} in {frame.f_code.co_name}")
        if isinstance(current, BaseExceptionGroup):
            for part in current.exceptions:
                lines += [f"  | {text}" for text in describe_error(part).splitlines()]
        hidden = current.__suppress_context__
        current = current.__cause__ or (None if hidden else current.__context__)
    return "\n".join(lines)


class SafeFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        try:
            message = record.getMessage()
        except Exception:  # The standard handler would print the arguments.
            message = "(this message could not be formatted)"
        if record.name == "asyncio":
            # It appends the repr of tasks, with their results and exceptions.
            message = re.split(r"[\n<]", message, maxsplit=1)[0]
        text = f"{self.formatTime(record)} {record.levelname} {record.name}: {message}"
        if record.exc_info and record.exc_info[1]:
            text += "\n" + describe_error(record.exc_info[1])
        return text


def log_config(level: Literal["debug", "info", "warning", "error"] = "info") -> dict[str, Any]:
    """For logging.config.dictConfig and uvicorn's `log_config`. Writes to standard error.

    There is no access log, because a URL can hold anything.
    """
    return {
        "version": 1,
        "disable_existing_loggers": False,
        "formatters": {"safe": {"()": SafeFormatter}},
        "handlers": {
            "stderr": {"class": "logging.StreamHandler", "formatter": "safe"},
            "none": {"class": "logging.NullHandler"},
        },
        "root": {"level": level.upper(), "handlers": ["stderr"]},
        "loggers": {
            "uvicorn": {"level": level.upper(), "handlers": [], "propagate": True},
            "uvicorn.access": {"handlers": ["none"], "propagate": False},
            "filelock": {"level": "WARNING"},  # Its debug messages hold full paths.
        },
    }
