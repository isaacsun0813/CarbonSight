# Architecture

How the code is arranged, how data moves and what is not finished. The formulas are in [docs/METHODOLOGY.md](docs/METHODOLOGY.md) and command usage is in the [package README](carbonsight/README.md). If this file and the code disagree, the code is right; fix this file in the same change.

## Structure

```text
carbonsight/
  apps/cli/carbonsight_cli/         # Typer commands
  apps/api/carbonsight_api/         # FastAPI service, experimental
  packages/core/carbonsight_core/   # WattTime, registry, estimates, AWS adapters
  infra/docker/                     # API image
  tests/
```

Domain logic belongs in `carbonsight_core`, which imports no Typer, Rich or FastAPI. Flags, tables and HTTP belong in the two apps. The CLI and API share one ranking path, `AwsRegionRankingService`.

## Data flow

```mermaid
flowchart LR
    Job["Job YAML"] --> Service
    Registry["seed_registry.json<br/>region → grid"] --> Service
    Forecasts["Forecast source<br/>WattTime, server snapshot or sample"] --> Service
    Prices["PriceTable<br/>live or packaged"] --> Service
    Service["AwsRegionRankingService<br/>JobCarbonEstimator per region"] --> Policies["heuristics/<br/>missing data, cost limits"]
    Policies --> Table["Table or JSON"]
    Policies --> Launch["run: patch YAML, call sky"]
    Launch --> Ledger["SQLite run ledger<br/>history, report, dashboard"]
```

- **`advise`** parses the YAML into a `JobSpec`, ranks and prints. **`train`** writes a temporary YAML for a script, then does the same as `advise` or `run`. **`demo`** ranks a fixed job over made-up forecasts.
- **`run`** ranks, checks enabled regions, GPU quota and instance offerings, sets `resources.infra` in the YAML, removes `duration` and `carbonsight`, and calls `sky launch` or `sky jobs launch`.
- **With `finish_by`**, `run` prints a simulation from `planning/`, then loops: launch, poll, and choose again after a preemption or a Spot capacity rejection, until it has to go on-demand to finish in time. The rules are in `docs/METHODOLOGY.md`. It fetches Spot Instance Advisor bands once to weight its lifetime estimate.
- **Data** (`job_data.py`, `cloud/aws/s3_data.py`): the CLI reads the task's `s3://` paths into `JobSpec.data`, as region and size only. `data_transfer.py` turns that into each region's cost, time and CO₂ for ranking and both planners.
- **`plan-static`** prints one region, start time and purchase mode. It launches nothing.
- **Hosted rankings** (`hosted.py`) are used when there is an API key and no WattTime login. The server ranks from memory: `refresh.py` fills a `ForecastSnapshot` and a `PriceTable` on a timer, and requests call neither WattTime nor AWS.
- **Run tracking** (`tracking.py`): a real launch saves the benchmark before ranking and the outcome after, in `~/.carbonsight/runs.db`. Previews create no row.
- **Checkpointing** (`checkpoint.py`): mounts your bucket and runs your `run` block under `checkpoint_shim.py`, which passes stop signals to it.

## File map

Paths are under `carbonsight/packages/core/carbonsight_core/`.

| Subject | File |
|---|---|
| Ranking | `region_ranking.py`, `heuristics/` |
| Moving the data | `data_transfer.py`, `job_data.py`, `cloud/aws/s3_data.py`, `cloud/aws/transfer_prices.py`, `transfer_prices.json` |
| CO₂ estimate, post-run totals | `estimator/carbon_model.py` |
| Power model, GPU catalog | `estimator/power_model.py`, `estimator/gpu_power_specs.json` |
| WattTime client, server snapshot | `watttime.py`, `forecast_snapshot.py` |
| Region-to-grid registry, validate, refresh | `mapping/` |
| Prices, instance catalog | `cloud/aws/prices.py`, `live_prices.py`, `gpu_catalog.py` |
| Preflight, Spot probe and advisor | `cloud/aws/` |
| Planners, survival model, Spot history | `planning/`, `spot_history.py` |
| Run ledger | `tracking.py` |
| Config | `config.py` |

The CLI commands are in `apps/cli/carbonsight_cli/commands/`, `setup`'s checks in `setup_checks.py`, and the API routes in `apps/api/carbonsight_api/routes/`.

## Known limits

**Not tried on real services**

- No live end-to-end run. The SkyPilot launch and polling paths are tested against fake runners only. See [docs/E2E_RUNBOOK.md](docs/E2E_RUNBOOK.md).
- The region-to-grid mappings match live WattTime, but their site coordinates are approximate.
- No real Spot preemption has been tried with `--checkpoint`.
- The Spot probe's error codes and its AMI and VPC assumptions are unverified. A probe bills real instances and needs `ec2:RunInstances`, `ec2:TerminateInstances` and `ssm:GetParameter`.
- The hosted service is not deployed.

**Estimates**

- Power is modeled, not measured, and facility overhead is excluded.
- Prices are public list prices; without credentials Spot is a flat 35% of on-demand.
- Data transfer uses an assumed speed and an extrapolated energy figure, and sees only `s3://` paths written in the job file.

**Scheduling**

- `--max-delay` prints a later start time and does not wait.
- With a deadline, data transfer counts as start-up time, and a region that cannot finish in time with it is not launched. The loop cannot observe the copy, so it assumes the estimated copy time after each launch and counts none of it as progress.
- The deadline loop never moves a running job, and never goes back from on-demand to Spot. It uses forecasts fetched at the start, and counts elapsed run time as progress, not training steps.
- Spot lifetimes start from an **assumed** 4-hour mean, which is not AWS data. Launches, preemptions and probes on your machine replace it gradually, and no prediction has been checked against outcomes. Older history may count configuration failures as capacity failures.
- Spot Advisor bands come from an undocumented file and are used only as relative weights between regions.

**Run tracking**

- SkyPilot reports no separate preemption outcome. A recovered managed job keeps its status, but its totals are unavailable.
- A missing queue or cluster leaves the outcome unknown; the CLI prints the cleanup name.

## Tests

From `carbonsight/`, after `pip install -e ".[dev]"`:

```bash
pytest tests/unit tests/e2e -q
```

## Later

After v1: a backtest that replays past forecasts through `AwsRegionRankingService`.
