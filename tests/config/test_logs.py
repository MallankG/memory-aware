import logging
import logging.config
import sys

from engine_app.config.logs import SafeFormatter, describe_error, log_config

MARKER = "MARKER-IN-LOGS"


def record(message: str, *args: object, name: str = "x", error: BaseException | None = None) -> str:
    info = (type(error), error, error.__traceback__) if error else None
    made = logging.LogRecord(name, logging.ERROR, __file__, 1, message, args, info)
    made.exc_text = MARKER  # As left behind by another handler.
    return SafeFormatter().format(made)


def failure() -> Exception:
    try:
        try:
            raise ValueError(MARKER)
        except ValueError as error:
            raise ExceptionGroup(MARKER, [KeyError(MARKER)]) from error
    except ExceptionGroup as error:
        error.add_note(MARKER)
        return error


def test_sec_04_errors_show_types_and_places_only() -> None:
    text = record("it failed", error=failure())
    assert MARKER not in text
    for part in ("it failed", "ExceptionGroup", "KeyError", "caused by ValueError", "in failure"):
        assert part in text
    assert __file__ not in text


def test_sec_04_loops_in_causes_end() -> None:
    first, second = ValueError(), KeyError()
    first.__cause__, second.__cause__ = second, first
    assert describe_error(first).count("Error") == 2


def test_sec_04_asyncio_reports_lose_their_details() -> None:
    text = record(f"Task exception\nfuture: <Task {MARKER}>", name="asyncio", error=failure())
    assert MARKER not in text and "Task exception" in text
    assert MARKER not in record(f"Executing <Task result={MARKER}> took 1 s", name="asyncio")


def test_sec_04_a_broken_log_call_does_not_print_its_arguments() -> None:
    assert MARKER not in record("%d", MARKER)


def test_log_config_is_accepted() -> None:
    logging.config.DictConfigurator(log_config("debug"))
    assert "logging" in sys.modules
