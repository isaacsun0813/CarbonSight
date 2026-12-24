"""carbonsight setup [--check | --non-interactive] [--json]"""

import json
import math
import sys

import typer
from carbonsight_core.checkpoint import parse_bucket
from carbonsight_core.config import (
    FILE_SETTINGS,
    Config,
    ConfigError,
    config_path,
    env_value,
    save_config,
)

from carbonsight_cli.setup_checks import CHECKS, CheckResult, SetupCheck


def _stdin_is_terminal() -> bool:
    return sys.stdin.isatty()


def _echo_result(check: SetupCheck, result: CheckResult) -> None:
    optional = "" if check.required else " (optional)"
    typer.echo(f"[{result.status}] {check.name}{optional}: {result.message}")
    if result.status != "ok":
        typer.echo(f"  Fix: {result.fix}")


def _report(json_out: bool) -> None:
    """Run every check and print the results; exit 1 if a required one is not ``ok``."""
    config = Config.from_env()
    results = [(check, check.check(config)) for check in CHECKS]
    ok = all(result.status == "ok" for check, result in results if check.required)
    if json_out:
        typer.echo(json.dumps({
            "ok": ok,
            "config_path": str(config_path()),
            "checks": [
                {"name": check.name, "required": check.required, "status": result.status,
                 "message": result.message, "fix": result.fix}
                for check, result in results
            ],
            "preferences": {"max_cost_premium": config.max_cost_premium, "use_spot": config.use_spot},
        }, indent=2))
    else:
        for check, result in results:
            _echo_result(check, result)
    if not ok:
        raise typer.Exit(1)


def _overridden(key: str) -> bool:
    """Whether the environment sets ``key``, so a saved value would have no effect."""
    env_var = FILE_SETTINGS[key][0]
    if env_value(env_var) is None:
        return False
    typer.echo(f"  {env_var} is set in your environment and overrides the saved setup.")
    return True


def _prompt_for_check(check: SetupCheck) -> CheckResult:
    """Show one check, ask for what it lacks, save, and return the latest result."""
    config = Config.from_env()
    result = check.check(config)
    _echo_result(check, result)
    if result.status not in ("missing", "invalid"):
        return result
    answers = {}
    for setting in check.settings:
        if result.status == "missing" and getattr(config, setting.key):
            continue
        if setting.needs and not getattr(config, setting.needs):
            continue
        if setting.unless and getattr(config, setting.unless):
            continue
        if _overridden(setting.key):
            continue
        answer = typer.prompt(setting.prompt, default="", show_default=False, hide_input=setting.secret)
        if answer:
            answers[setting.key] = answer
            if setting.enough:
                break
    if answers:
        save_config(answers)
        result = check.check(Config.from_env())
        _echo_result(check, result)
    return result


def _percent(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        value = -1.0
    if not (math.isfinite(value) and value >= 0):
        raise typer.BadParameter("Enter a number, 0 or more.")
    return value / 100


def _spot_choice(text: str) -> bool | None:
    choices = {"": None, "spot": True, "on-demand": False}
    if text.strip().lower() not in choices:
        raise typer.BadParameter("Enter spot or on-demand, or press Enter.")
    return choices[text.strip().lower()]


def _prompt_for_preferences() -> None:
    config = Config.from_env()
    updates = {}
    typer.echo("\nDefaults for advise and run (a command flag overrides them):")
    if not _overridden("max_cost_premium"):
        premium = typer.prompt(
            "Most extra cost to accept for a greener region, in percent",
            default=f"{config.max_cost_premium * 100:g}", value_proc=_percent,
        )
        if not math.isclose(premium, config.max_cost_premium):
            updates["max_cost_premium"] = premium
    if not _overridden("use_spot"):
        current = {None: "spot for run, on-demand for advise", True: "spot", False: "on-demand"}[config.use_spot]
        use_spot = typer.prompt(
            f"spot or on-demand? Spot is cheaper, but AWS can stop the machine. Enter keeps {current}",
            default="", show_default=False, value_proc=_spot_choice,
        )
        if use_spot is not None:
            updates["use_spot"] = use_spot
    save_config(updates)


def setup_cmd(
    check_only: bool = typer.Option(False, "--check", help="Report what is missing; change nothing."),
    non_interactive: bool = typer.Option(
        False, "--non-interactive", help="Never prompt; save the values given as flags.",
    ),
    json_out: bool = typer.Option(False, "--json", help="With --check or --non-interactive: JSON report."),
    watttime_username: str | None = typer.Option(None, "--watttime-username", help="WattTime username."),
    password_stdin: bool = typer.Option(
        False, "--watttime-password-stdin", help="Read the WattTime password from the first line of stdin.",
    ),
    key_stdin: bool = typer.Option(
        False, "--api-key-stdin", help="Read a CarbonSight API key from the first line of stdin.",
    ),
    checkpoint_bucket: str | None = typer.Option(None, "--checkpoint-bucket", help="Your S3 bucket for checkpoints."),
    max_cost_premium: float | None = typer.Option(
        None, "--max-cost-premium", min=0.0, help="Default extra cost accepted for a greener region (0.2 = 20%%).",
    ),
    spot: bool | None = typer.Option(None, "--spot/--no-spot", help="Default to Spot or on-demand."),
) -> None:
    """Check your setup and save what is missing. Creates nothing in AWS.

    Exit codes: 0 every required check is ok, 1 one is not, 2 bad arguments.
    """
    values = {
        "watttime_username": watttime_username,
        "checkpoint_bucket": checkpoint_bucket,
        "max_cost_premium": max_cost_premium,
        "use_spot": spot,
    }
    updates = {key: value for key, value in values.items() if value is not None}
    if check_only and (non_interactive or updates or password_stdin or key_stdin):
        raise typer.BadParameter("--check changes nothing, so it takes only --json.")
    if password_stdin and key_stdin:
        raise typer.BadParameter("Only one value can be read from stdin.")
    if not non_interactive and (updates or password_stdin or key_stdin):
        raise typer.BadParameter("Value flags need --non-interactive.")
    if json_out and not (check_only or non_interactive):
        raise typer.BadParameter("--json needs --check or --non-interactive.")
    if max_cost_premium is not None and not math.isfinite(max_cost_premium):
        raise typer.BadParameter("--max-cost-premium must be a number, 0 or more.")
    if not (check_only or non_interactive or _stdin_is_terminal()):
        raise typer.BadParameter("No terminal to prompt in. Use --non-interactive or --check.")

    if password_stdin and _stdin_is_terminal():
        raise typer.BadParameter(
            "--watttime-password-stdin reads a pipe, and typing here would show the password. "
            "Pipe it in, or run `carbonsight setup` for a hidden prompt."
        )

    try:
        if non_interactive:
            if checkpoint_bucket is not None:
                try:
                    updates["checkpoint_bucket"] = parse_bucket(checkpoint_bucket)
                except ValueError as err:
                    raise typer.BadParameter(str(err)) from None
            if password_stdin:
                password = sys.stdin.readline().rstrip("\r\n")
                if not password:
                    raise typer.BadParameter("No password on stdin.")
                updates["watttime_password"] = password
            if key_stdin:
                key = sys.stdin.readline().strip()
                if not key:
                    raise typer.BadParameter("No API key on stdin.")
                updates["api_key"] = key
            save_config(updates)
        if check_only or non_interactive:
            _report(json_out)
            return
        save_config({})  # makes the file private even if the prompts are abandoned
        results = [(check, _prompt_for_check(check)) for check in CHECKS]
        _prompt_for_preferences()
        typer.echo(f"\nConfig file: {config_path()}")
        if any(check.required and result.status != "ok" for check, result in results):
            raise typer.Exit(1)
    except ConfigError as err:
        typer.echo(f"Error: {err}", err=True)
        raise typer.Exit(1) from None
