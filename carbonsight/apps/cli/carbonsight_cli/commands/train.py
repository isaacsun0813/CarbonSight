"""carbonsight train script.py — build a SkyPilot task from a Python file, then advise or launch."""

from __future__ import annotations

import tempfile
from pathlib import Path

import typer
import yaml

from carbonsight_cli.commands.advise import run_advise
from carbonsight_cli.commands.job_setup import parse_finish_by
from carbonsight_cli.commands.run import LaunchOptions, run_launch


def _run_line_for_script(script: Path) -> str:
    """``python <path>`` relative to cwd when possible (SkyPilot uploads the working directory)."""
    cwd = Path.cwd().resolve()
    resolved = script.resolve()
    try:
        rel = resolved.relative_to(cwd)
        arg = rel.as_posix()
    except ValueError:
        arg = resolved.as_posix()
    return f"python {arg}"


def build_train_yaml_dict(
    script: Path,
    *,
    name: str | None,
    accelerators: str,
    duration: str | None,
    cpus: int | None,
    memory: int | None,
    cloud: str,
) -> dict:
    """SkyPilot-style document: resources + duration + run."""
    task_name = name or f"carbonsight-{script.stem}"
    return {
        "name": task_name,
        "resources": {
            "infra": cloud,
            "accelerators": accelerators,
            **({"cpus": cpus} if cpus is not None else {}),
            **({"memory": memory} if memory is not None else {}),
        },
        **({"duration": duration} if duration is not None else {}),
        "run": _run_line_for_script(script) + "\n",
    }


def write_train_yaml(data: dict) -> Path:
    """Write YAML to a temp file; caller should unlink when done."""
    text = yaml.dump(data, default_flow_style=False, sort_keys=False)
    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False, encoding="utf-8") as f:
        f.write(text)
        return Path(f.name)


def train_cmd(
    script: Path = typer.Argument(..., help="Python training script to run in the cloud (e.g. train.py)"),
    launch: bool = typer.Option(
        False,
        "--launch",
        help="Pick greenest region and launch with SkyPilot (default: show advise table only).",
    ),
    name: str | None = typer.Option(
        None,
        "--name",
        "-n",
        help="SkyPilot task name (default: carbonsight-<script stem>).",
    ),
    accelerators: str = typer.Option(
        "T4:1",
        "--accelerators",
        "-a",
        help="SkyPilot accelerators string, e.g. T4:1 or A100:8.",
    ),
    duration: str | None = typer.Option(
        None,
        "--duration",
        "-d",
        help="Optional estimated runtime in d, h, m, s (e.g. 1h30m); omit for a one-hour comparison.",
    ),
    cpus: int | None = typer.Option(None, "--cpus", help="CPU count in resources."),
    memory: int | None = typer.Option(None, "--memory", "-m", help="Memory (GiB) in resources."),
    cloud: str = typer.Option("aws", "--cloud", help="resources.infra provider hint for SkyPilot (e.g. aws)."),
    explain: bool = typer.Option(False, "--explain", help="[advise] Extra context after the table"),
    json_out: bool = typer.Option(False, "--json", help="[advise] Machine-readable JSON"),
    dry_run: bool = typer.Option(False, "--dry-run", help="[launch] Print patched YAML only"),
    no_exec: bool = typer.Option(False, "--no-exec", help="[launch] Patch YAML but do not call sky"),
    skip_preflight: bool = typer.Option(
        False,
        "--skip-preflight",
        help="[launch] Skip AWS preflight (enabled regions, GPU quota, instance offerings)",
    ),
    managed: bool = typer.Option(False, "--managed", help="[launch] Use sky jobs launch"),
    yes: bool = typer.Option(False, "--yes", "-y", help="[launch] Pass --yes to SkyPilot"),
    registry_path: Path | None = typer.Option(None, "--registry", help="Path to mapping registry JSON"),
    max_cost_premium: float | None = typer.Option(
        None,
        "--max-cost-premium", min=0.0,
        help="Max extra cost vs cheapest region when choosing where to run.",
    ),
    gpu_util: float | None = typer.Option(
        None,
        "--gpu-util", min=0.0, max=1.0,
        help="GPU utilization in [0, 1] for the power model.",
    ),
    nvidia_smi: bool = typer.Option(False, "--nvidia-smi", help="Sample GPU utilization from nvidia-smi"),
    spot: bool | None = typer.Option(
        None,
        "--spot/--no-spot",
        help="Use spot instances for cost estimates and YAML patch (default: on).",
    ),
    max_delay: str = typer.Option(
        "0h",
        "--max-delay",
        help="Longest start delay for greener carbon (d, h, m, s; e.g. 6h). 0h = run immediately.",
    ),
    db_path: Path | None = typer.Option(
        None, "--db", help="SQLite DB path for run tracking (default: ~/.carbonsight/runs.db).",
    ),
    checkpoint: bool = typer.Option(
        False,
        "--checkpoint/--no-checkpoint",
        help="Mount checkpoint storage and pass stop signals to your script (default: off).",
    ),
    checkpoint_bucket: str | None = typer.Option(
        None,
        "--checkpoint-bucket",
        help="Your own S3 bucket for checkpoints (default: CARBONSIGHT_CHECKPOINT_BUCKET).",
    ),
    checkpoint_interval: int | None = typer.Option(
        None,
        "--checkpoint-interval",
        help="Sets CARBONSIGHT_SAVE_STEPS for your script (default: 500).",
    ),
    resume: str | None = typer.Option(
        None,
        "--resume",
        help="With --checkpoint: continue from the checkpoints of an earlier run ID.",
    ),
    live_pricing: bool = typer.Option(
        False,
        "--live-pricing",
        help="Use your account's live AWS prices (the default when credentials exist).",
    ),
    static_pricing: bool = typer.Option(
        False,
        "--static-pricing",
        help="Use the packaged AWS public price list instead of live prices.",
    ),
    finish_by: str | None = typer.Option(
        None,
        "--finish-by",
        help="ISO-8601 finish-by deadline for dynamic planning when launching.",
    ),
    probe_before_plan: bool = typer.Option(
        False,
        "--probe/--no-probe",
        help="[launch] Opt in to billable Spot probes before a Spot-enabled deadline launch.",
    ),
    carbon_budget: float | None = typer.Option(
        None,
        "--carbon-budget",
        help="Hard carbon budget in kg CO2 for dynamic planning.",
    ),
    carbon_price: float | None = typer.Option(
        None,
        "--carbon-price",
        help="Shadow price in USD per kg CO2 for dynamic utility scoring.",
    ),
) -> None:
    """Estimate carbon/cost for training ``script`` without writing a YAML by hand.

    Use ``--launch`` to pick a region and run SkyPilot.
    Run from your project root so the generated ``python path/to/script.py`` matches what Sky uploads.
    """
    if not script.is_file():
        typer.echo(f"Error: not a file: {script}", err=True)
        raise typer.Exit(1)

    if not launch and any(flag is not None for flag in (resume, checkpoint_bucket, checkpoint_interval)):
        typer.echo("Error: --resume, --checkpoint-bucket and --checkpoint-interval need --launch.", err=True)
        raise typer.Exit(1)

    data = build_train_yaml_dict(
        script,
        name=name,
        accelerators=accelerators,
        duration=duration,
        cpus=cpus,
        memory=memory,
        cloud=cloud,
    )
    tmp = write_train_yaml(data)
    try:
        if launch:
            run_launch(
                tmp,
                LaunchOptions(
                    dry_run=dry_run,
                    no_exec=no_exec,
                    skip_preflight=skip_preflight,
                    managed=managed,
                    yes=yes,
                    max_cost_premium=max_cost_premium,
                    registry_path=registry_path,
                    gpu_util=gpu_util,
                    nvidia_smi=nvidia_smi,
                    use_spot=spot,
                    max_delay=max_delay,
                    db_path=db_path,
                    checkpoint=checkpoint,
                    checkpoint_bucket=checkpoint_bucket,
                    checkpoint_interval=checkpoint_interval,
                    resume=resume,
                    live_pricing=live_pricing,
                    static_pricing=static_pricing,
                    finish_by=parse_finish_by(finish_by) if finish_by else None,
                    carbon_budget_kg=carbon_budget,
                    carbon_price=carbon_price,
                    probe_before_plan=probe_before_plan,
                ),
            )
        else:
            run_advise(
                tmp,
                explain=explain,
                json_out=json_out,
                registry_path=registry_path,
                max_cost_premium=max_cost_premium,
                gpu_util=gpu_util,
                nvidia_smi=nvidia_smi,
                live_pricing=live_pricing,
                static_pricing=static_pricing,
                use_spot=spot,
                default_spot=True,
            )
    finally:
        tmp.unlink(missing_ok=True)
