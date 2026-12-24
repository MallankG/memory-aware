"""`engine calibrate ALIAS`: measure the temporary memory of a model on this machine."""

from pathlib import Path
from typing import Annotated

import typer

from engine_app.cli import wiring
from engine_app.engine.calibration import longest_row
from engine_app.worker.calibration import CalibrationStore
from engine_app.worker.measuring import MeasureJob, MeasuringFailed, WrongTable, measure_in_child


def register(app: typer.Typer) -> None:
    @app.command()
    def calibrate(
        alias: Annotated[str, typer.Argument(help="Installed model. See: engine list")],
        minutes: Annotated[
            float, typer.Option(min=0.1, help="Start no new measurement after this long.")
        ] = 30.0,
        fresh: Annotated[
            bool, typer.Option("--fresh", help="Discard earlier measurements of this model.")
        ] = False,
        budget: Annotated[
            str | None, typer.Option(help="Memory budget: auto or whole MiB.")
        ] = None,
        config: Annotated[Path | None, typer.Option(help="Settings file to use.")] = None,
        backend: Annotated[
            str | None, typer.Option(help="mlx or llamacpp. Default: what this computer uses.")
        ] = None,
    ) -> None:
        """Measure how much temporary memory a model needs. Needed once, before serving it.

        Stop the service and close other programs first. Running it again continues.
        """
        options = wiring.ServeOptions(alias, budget=budget, config=config, backend=backend)
        try:
            here = wiring.platform()
            setup = wiring.model_setup(options, here)
            store = CalibrationStore(here)
            limits = setup.settings.limits
            job = MeasureJob(
                setup.model,
                setup.budgets,
                limits,
                seconds=minutes * 60,
                automatic=setup.settings.budget_mib is None,
            )
            result = measure_in_child(
                job,
                None if fresh else store.read(setup.model),
                progress=lambda message: typer.echo(message, err=True),
                save=lambda table: store.write(setup.model, table),
            )
        except WrongTable as problem:
            typer.echo(f"{problem}\nTo replace them, run again with --fresh.", err=True)
            raise typer.Exit(2) from None
        except (wiring.SetupProblem, MeasuringFailed) as problem:
            typer.echo(str(problem), err=True)
            raise typer.Exit(2) from None
        longest = longest_row(result.table, limits.chunk_tokens)
        if longest == 0:
            typer.echo("No size could be measured. Choose a higher budget or more time.", err=True)
            raise typer.Exit(1)
        typer.echo(f"Requests of up to {longest:,} tokens, prompt and reply together, have prices.")
        if not result.complete:
            typer.echo("Time ran out. Run the same command again to measure the larger sizes.")
