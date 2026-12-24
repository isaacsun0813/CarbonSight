# CarbonSight — current state (code-derived)

This document is meant to answer: **“What can CarbonSight do right now?”** based on the code in this repo.

If this doc and code disagree, treat the **code as truth** and update this doc alongside code changes.

## What it is

CarbonSight is a Python CLI (and optional API) that helps you **choose a lower-operational-carbon AWS region for GPU jobs** by combining:

- **WattTime marginal emissions** (MOER) for grid regions (forecast + historical)
- A **GPU/CPU/memory IT-power model** with Monte Carlo uncertainty for ranking; cooling and other facility overhead are excluded
- A **mapping registry** from cloud regions → lat/lon → WattTime grid regions (supports mixtures with weights)
- A simple **cost estimate** and a **“max cost premium”** filter (pick greenest within budget)

Core domain logic lives in `carbonsight/packages/core/carbonsight_core/` and is used by both CLI and API.

## Primary user flows

### 1) Rank greener AWS regions for a SkyPilot YAML (`carbonsight advise`)

- **Input**: a SkyPilot-style YAML with `resources.accelerators` and optional estimated `duration` (required for deadline/delayed-start planning; omission gives labeled one-hour comparisons)
- **Output**: a ranked list of AWS regions (greenest-first), filtered to those within your cost tolerance
- **Optional**: emit machine-readable JSON (`--json`)

Key behavior from the code:

- **Ranking policy**: sort by lowest `expected_co2_kg_mean`, then apply a **cost ceiling** based on `--max-cost-premium` vs the cheapest region.
- **GPU utilization**: fix `JobSpec.gpu_utilization` via `--gpu-util 0..1` or `--nvidia-smi` on `advise`/`run`/`train` (otherwise power model samples 0.6–0.9).
- **Registry required**: the CLI loads a mapping registry JSON (defaults to the seeded file shipped in the package).
- **Setup**: `carbonsight setup` checks the WattTime login, AWS credentials, SkyPilot and the checkpoint bucket from one list (`carbonsight_cli/setup_checks.py`), and saves the login, bucket, cost premium and Spot preference to `~/.carbonsight/config.toml` (mode 0600, or `CARBONSIGHT_CONFIG`). A flag beats an environment variable, which beats the file.
- **AWS pricing**: live prices for your account by default when boto3 finds credentials, otherwise the packaged, dated copy of AWS's public price list (`--static-pricing` or `CARBONSIGHT_LIVE_AWS_PRICING=0` forces it). Output names the source and date. Public list prices only: no private discounts, Savings Plans or credits. IAM: `pricing:GetProducts`, `ec2:DescribeSpotPriceHistory`, `ec2:DescribeRegions`.
- **Credentials and carbon data required**: without WattTime credentials, with a rejected login, or when no region has a forecast, the CLI prints one error and exits 1. A region without a forecast is left out; only a region pinned in the YAML can still launch (`run`, no deadline, no carbon budget), with carbon shown as `unknown`.

Relevant code:

- CLI implementation: `carbonsight/apps/cli/carbonsight_cli/commands/advise.py`
- Ranking orchestration: `carbonsight/packages/core/carbonsight_core/region_ranking.py`

### Experimental one-shot plan (`carbonsight plan-static`)

- Requires `--finish-by` or YAML `carbonsight.finish_by`.
- Enumerates forecasted region, start-time, and spot/on-demand candidates, then prints the
  best feasible candidate (or emits it with `--json`).
- **Advisory only**: it does not patch YAML, wait, or launch, and `carbonsight run` does
  not call this planner.

### 2) Pick a region, patch YAML, and optionally launch (`carbonsight run`)

`carbonsight run` does:

- Run the same estimate + ranking pipeline
- Choose the best region within the cost premium
- Patch the YAML with `resources.infra` (`cloud/region`) and drop legacy `cloud`/`region`/`zone` keys
- Optionally invoke SkyPilot:
  - `sky launch` (default)
  - `sky jobs launch` (`--managed`)

Key behavior from the code:

- **Spot pricing**: `--spot` (default ON) sets `resources.use_spot: true` in the patched YAML. Cost uses the current Spot price when live, otherwise on-demand × 35%, labeled as an estimate.
- **Immediate region ranking (no deadline)**: `run` picks from `AwsRegionRankingService`. `--max-delay 6h` scans the forecast for the lowest-carbon start time within the delay window and only prints a recommendation; it does not delay launch. Default `0h` (run immediately). Skipped when `finish_by` is set.
- **Dynamic planner (deadline)**: YAML `carbonsight.finish_by` or `--finish-by` prints a `planning/plan_dynamic_job` simulation (greedy spot, idle/wait, Safety Net on-demand fallback) and then runs a monitored loop (`planning/DynamicJob` driven from `run.py`): launch, poll, and relaunch after an observed preemption (`--poll-seconds`, `--idle-tick-hours`). The SkyPilot polling/launch path is covered by fake-runner tests only and still needs a manual check on a real AWS account. Spot lifetimes use an **assumed** 4h prior (labeled as such, not AWS data) until observations exist; launches, observed preemptions and pre-plan launch-then-terminate probes are stored in local SQLite (`spot_observations` in `runs.db`) and replayed on later runs. With a deadline the CLI also fetches AWS Spot Instance Advisor bands (undocumented, coarse, trailing 30 days; fails open) and uses them only as relative regional weights on that prior; the posterior switches to Nelson–Aalen after 5 observed preemptions in a region. With `--probe`, a real Spot-enabled deadline launch runs one AWS Spot probe per candidate region before planning. Probes bill real GPU instances, require vCPU quota, and still need verification on a real AWS account. The advisor fetch, the pre-plan probe wiring and the hybrid prior are covered by unit tests with fake data only. Optional `carbon_budget_kg` / `carbon_price` in YAML or via CLI (CLI overrides only when passed).
- **YAML → SkyPilot**: `duration` and the `carbonsight` block are read for planning then **stripped** from the patched YAML sent to SkyPilot.
- **Spot restarts**: a Spot run without a deadline uses SkyPilot managed jobs (`sky jobs launch`), so an interrupted job is relaunched. Without `--checkpoint` it restarts from the beginning, and the CLI warns.
- **Checkpointing** (`--checkpoint`, off by default): mounts your own S3 bucket (`--checkpoint-bucket` or `CARBONSIGHT_CHECKPOINT_BUCKET`, one that holds only checkpoints because the job can see all of it) at `/ckpt`, gives each run the folder `carbonsight/<run-id>/` (`--resume` reuses one), sets `CARBONSIGHT_CKPT_DIR` and `CARBONSIGHT_SAVE_STEPS`, and runs the unchanged `run` block under `bash` through a wrapper that passes SIGTERM and SIGINT to every process in it. The script saves and loads its own checkpoints. CarbonSight never creates or deletes buckets. Not yet tested on a real preemption.
- **Run tracking**: a real launch commits a decision to SQLite (`~/.carbonsight/runs.db` by default, overridable with `--db` or `CARBONSIGHT_DB`). The baseline models immediate launch on the cheapest eligible on-demand AWS option. Launch outcomes use the same ID. Preview, validation and smoke modes create no run row.
- **Dry run**: `--dry-run` prints SkyPilot-ready patched YAML and exits
- **No exec**: `--no-exec` prints patched YAML and exits (after choosing region)
- **SkyPilot checks**: `--validate-sky` runs `sky launch --dryrun`; `--sky-smoke` launches a minimal echo job with `--down`
- **AWS preflight**: enabled by default (`--skip-preflight` to disable); intersects registry with account-enabled regions, checks GPU Service Quotas (the spot or on-demand quota family that matches the launch), and EC2 instance type offerings per region. Quota, instance availability, and enabled-regions checks all extend `BaseAWSProvider` (`cloud/aws/base.py`).
- **Observed execution**: runs use structured SkyPilot task timestamps, observed placement and purchase mode. Historical MOER and compute cost estimates can be available independently. Managed launches wait for completion and match the job by its unique run name. Recovered managed jobs retain their completion status with totals unavailable without per-attempt history. Unknown duration leaves pre-run totals empty and can compare using one observed task window.

Relevant code:

- CLI implementation: `carbonsight/apps/cli/carbonsight_cli/commands/run.py`
- Quota checker: `carbonsight/packages/core/carbonsight_core/cloud/aws/quota.py`
- Instance availability: `carbonsight/packages/core/carbonsight_core/cloud/aws/availability.py`
- Enabled regions: `carbonsight/packages/core/carbonsight_core/cloud/aws/enabled_regions.py`
- Actual-run carbon: `carbonsight/packages/core/carbonsight_core/estimator/carbon_model.py`
- Scheduler: `carbonsight/packages/core/carbonsight_core/scheduler.py`
- Run ledger: `carbonsight/packages/core/carbonsight_core/tracking.py`

### 3) Generate a SkyPilot YAML from a Python script (`carbonsight train`)

`carbonsight train path/to/train.py` creates a temporary SkyPilot-style YAML (resources + duration + run command) and then:

- **Without `--launch`**: runs the same behavior as `advise`
- **With `--launch`**: runs the same behavior as `run`

Relevant code:

- CLI implementation: `carbonsight/apps/cli/carbonsight_cli/commands/train.py`

### 4) Mapping registry drift checks (`carbonsight mappings validate`)

- **Input**: mapping registry JSON (default seeded file, or `--registry`)
- **Behavior**: for each region, calls WattTime `region-from-loc` per site, builds mixture `wt_regions` (same logic as refresh), compares to stored values; reports **mapping confidence** per region
- **Recency**: derived from the oldest site `last_verified_at` (up to 90 days scores 1.0, up to 365 days 0.5, otherwise 0). An unverified mapping is never labeled `High`. No shipped mapping is verified yet.
- **Release check**: `--strict` also fails when the check is skipped, a region is not fully checked, or a region has no current verification date; `--json` adds `blockers`. It fails on the bundled registry until someone verifies it.
- **Output**: human `OK` / `DRIFT` lines with confidence, or `--json` with `status` (`ok`, `drift`, or `skipped`)
- **Exit codes**: `0` if no drift (or creds missing → skipped); `1` if drift detected, the WattTime login is rejected, or `--strict` finds a blocker
- **Credentials**: if WattTime creds are missing, exits `0` with `status: skipped` (`1` with `--strict`)

Relevant code:

- Core: `carbonsight/packages/core/carbonsight_core/mapping/validate.py`
- CLI: `carbonsight/apps/cli/carbonsight_cli/commands/mappings.py`

### 4b) Refresh WattTime mappings (`carbonsight mappings refresh`)

- **Input**: mapping registry JSON (default seeded file, or `--registry`); requires WattTime credentials
- **Behavior**: calls `region-from-loc` per site, rebuilds `wt_regions` (including mixtures), sets `last_verified_at` on each site that resolves
- **Default**: dry-run (prints per-region diffs only)
- **`--write`**: persist JSON to `--registry` path or `--out` (refuses to overwrite the bundled `seed_registry.json`)

Relevant code:

- Core: `carbonsight/packages/core/carbonsight_core/mapping/refresh.py`
- CLI: `carbonsight/apps/cli/carbonsight_cli/commands/mappings.py`

## Optional API (FastAPI, experimental)

The API mirrors the CLI “advise” flow. It may change and must not be exposed to the internet. Everything except `/health` needs an API key, with per-key and per-address limits held in memory. Without a WattTime login, the CLI can rank through it with `CARBONSIGHT_API_KEY` and `CARBONSIGHT_API_URL`; no public service exists.

- **Not deployed**: see `docs/HOSTED_RUNBOOK.md`
- **Start**:
  - `uvicorn carbonsight_api.main:app --reload`
- **Endpoints**:
  - `GET /health`
  - `GET /v1/openapi.json`: the schema (the `/docs` pages are off)
  - `POST /v1/recommendations`: ranks regions like `carbonsight advise` and returns `{"regions": [...], "excluded": [...], "forecast_window": {...}}` (`503` when no region has a current forecast). Jobs are one hour or more, and carbon is rounded to two significant figures, which still lets a caller estimate the grid's MOER
  - `GET /v1/regions`: returns regions from the registry plus confidence + WattTime mixture weights
  - `GET /v1/ready`: `503` when no grid has a current forecast
  - Forecasts (every 15 minutes) and AWS prices (every 6 hours) are refreshed on a timer and held in memory; a request never calls WattTime or AWS
  - Errors are `{"detail": "<one line>"}`; `401` bad key, `429` rate limit; unknown fields and out-of-range values get `422`

Relevant code:

- App wiring: `carbonsight/apps/api/carbonsight_api/main.py`
- Routes: `carbonsight/apps/api/carbonsight_api/routes/`

### 6) View run history (`carbonsight history`)

Shows the immediate on-demand baseline, plan, observed outcome and savings for each tracked run, including unfinished and legacy/unverified rows.

### 7) Cumulative savings report (`carbonsight report`)

Shows signed savings across comparable completed runs, with separate carbon and cost coverage counts. The dashboard includes a placement breakdown and projected checkpoint impact.

## What it does *not* do yet (important limitations)

- **Spot lifetimes are not AWS-published data**: the planner's prior is an assumed placeholder until local observations exist, and those are sparse (a few launches, optional probes). The survival estimate is crude; do not read it as real interruption rates.
- **Not compliance-grade accounting**: this is an operational estimate from marginal emissions + a simplified power model.
- **Scheduling is advisory**: `--max-delay` recommends a start time but does not wait before launch. The dynamic loop (`finish_by`) re-decides only when idle (before launch or after a preemption); it does not migrate a healthy running job, uses forecasts fetched once at start, and tracks progress as elapsed run time rather than training steps.

## “Where to look in code”

- **CLI entrypoint**: `carbonsight/apps/cli/carbonsight_cli/main.py`
- **Core orchestration**: `carbonsight/packages/core/carbonsight_core/region_ranking.py`
- **Estimator**: `carbonsight/packages/core/carbonsight_core/estimator/`
- **AWS pricing**: `carbonsight/packages/core/carbonsight_core/cloud/aws/` (`prices.py` `PriceTable`, `live_prices.py`, `SpotPriceProvider`, `OnDemandPriceProvider`)
- **AWS GPU instance catalog**: `carbonsight/packages/core/carbonsight_core/cloud/aws/gpu_catalog.py`
- **AWS provider base**: `carbonsight/packages/core/carbonsight_core/cloud/aws/base.py` (`BaseAWSProvider` — shared session/client for spot, on-demand, preflight)
- **Cloud protocols**: `carbonsight/packages/core/carbonsight_core/cloud/base.py`
- **Scheduler**: `carbonsight/packages/core/carbonsight_core/scheduler.py`
- **Job planning (static + dynamic, finish-by)**: `carbonsight/packages/core/carbonsight_core/planning/`
- **Run ledger**: `carbonsight/packages/core/carbonsight_core/tracking.py`
- **Checkpoint core**: `carbonsight/packages/core/carbonsight_core/checkpoint.py`
- **Checkpoint shim**: `carbonsight/packages/core/carbonsight_core/checkpoint_shim.py`
- **Mapping registry**: `carbonsight/packages/core/carbonsight_core/mapping/registry.py`
- **Mapping validate**: `carbonsight/packages/core/carbonsight_core/mapping/validate.py`
- **Mapping refresh**: `carbonsight/packages/core/carbonsight_core/mapping/refresh.py`
- **WattTime client**: `carbonsight/packages/core/carbonsight_core/watttime.py`

