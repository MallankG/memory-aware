"""`engine bench`. The benchmark lives beside the source tree, not in the installed package."""

import importlib.util
import sys
from pathlib import Path
from typing import Annotated

import typer

import engine_app


def _find_bench() -> None:
    """Make the top-level `bench` package importable from any folder, or stop."""
    root = Path(engine_app.__file__).resolve().parents[2]
    if (root / "bench" / "runner.py").is_file() and str(root) not in sys.path:
        sys.path.append(str(root))
    if importlib.util.find_spec("bench") is None:
        typer.echo("engine bench needs a source checkout. It is not in the package.", err=True)
        raise typer.Exit(2)


def register(app: typer.Typer) -> None:
    @app.command()
    def bench(
        trace: Annotated[str, typer.Argument(help="Built-in name or a trace file.")] = "",
        list_traces: Annotated[bool, typer.Option("--list", help="List built-in traces.")] = False,
        target: Annotated[
            list[str] | None,
            typer.Option(help="System to test. Repeat to compare. The first is the baseline."),
        ] = None,
        backend: Annotated[str, typer.Option(help="fake gives simulated results only.")] = "fake",
        model_path: Annotated[Path | None, typer.Option(help="Folder of a local model.")] = None,
        alias: Annotated[str, typer.Option(help="Model name to show in the report.")] = "",
        budget_mib: Annotated[int | None, typer.Option(min=1, help="Default: automatic.")] = None,
        runs: Annotated[int, typer.Option(min=1, help="Runs per target.")] = 5,
        seed: Annotated[int, typer.Option(help="Seed of a built-in trace.")] = 0,
        gap: Annotated[
            float, typer.Option(min=0.001, help="Mean seconds between arrivals, built-in traces.")
        ] = 1.0,
        pause: Annotated[
            float, typer.Option(min=0, help="Seconds of rest before every run, to cool down.")
        ] = 0.0,
        calibration: Annotated[
            Path | None,
            typer.Option(
                help="File for the measured memory of a real model. Created or extended as needed."
            ),
        ] = None,
        out: Annotated[Path, typer.Option(help="Folder for reports.")] = Path("bench-results"),
    ) -> None:
        """Replay a trace and write a report."""
        _find_bench()
        from bench.builtin import BUILTIN
        from bench.report import markdown, write
        from bench.runner import benchmark, model_revision
        from bench.targets import SetupError, Spec
        from bench.trace import TraceError, load
        from engine_app.contracts.memory import MIB

        if list_traces:
            for name, make in BUILTIN.items():
                typer.echo(f"{name:14} {make(seed, gap).description}")
            return
        try:
            if trace in BUILTIN:
                chosen = BUILTIN[trace](seed, gap)
            elif trace and Path(trace).is_file():
                chosen = load(Path(trace))
            else:
                raise SetupError("give a built-in trace name (see --list) or a trace file")
            if backend != "fake" and model_path is None:
                raise SetupError("a real backend needs --model-path")
            spec = Spec(
                target="",
                backend=backend,
                model_path=model_path,
                alias=alias or ("fake" if backend == "fake" else "unnamed"),
                revision=model_revision(model_path) if model_path else "0",
                budget_bytes=budget_mib * MIB if budget_mib else None,
            )
            report = benchmark(
                chosen,
                target or ["fifo"],
                spec,
                runs,
                progress=lambda message: typer.echo(message, err=True),
                pause_s=pause,
                calibration=calibration,
            )
        except (SetupError, TraceError) as error:
            typer.echo(str(error), err=True)
            raise typer.Exit(2) from None
        raw, summary = write(report, out)
        typer.echo(markdown(report))
        typer.echo(f"Raw values: {raw}\nSummary: {summary}", err=True)
