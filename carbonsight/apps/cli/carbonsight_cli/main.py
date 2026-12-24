"""CarbonSight CLI entrypoint."""

from importlib.metadata import version

import typer

from carbonsight_cli.commands import (
    advise,
    dashboard,
    demo,
    history,
    mappings,
    plan_static,
    report,
    run,
    setup,
    train,
)

app = typer.Typer(
    name="carbonsight",
    help="Greenest cloud advisor and launcher (WattTime + SkyPilot)",
    pretty_exceptions_show_locals=False,  # locals in a traceback can hold the WattTime password
)

def _print_version(requested: bool) -> None:
    if requested:
        typer.echo(f"carbonsight {version('carbonsight')}")
        raise typer.Exit()


@app.callback()
def _global_options(
    show_version: bool = typer.Option(
        False, "--version", callback=_print_version, is_eager=True, help="Show the version and exit.",
    ),
) -> None:
    pass


app.command("demo")(demo.demo)
app.command("setup")(setup.setup_cmd)
app.command("advise")(advise.advise)
app.command("plan-static")(plan_static.plan_static_cmd)
app.command("train")(train.train_cmd)
app.command("run")(run.run_cmd)
app.command("history")(history.history_cmd)
app.command("report")(report.report_cmd)
app.command("dashboard")(dashboard.dashboard_cmd)
app.add_typer(mappings.mappings_group, name="mappings")


if __name__ == "__main__":
    app()
