# Changelog

## Unreleased

### Breaking changes

- `advise --json` and `POST /v1/recommendations` return an object (`regions`, `excluded`, `forecast_window`, `price_source`) instead of a list. Unknown cost or carbon is `null`, not `0`.
- `--checkpoint` is off by default and needs your own S3 bucket (`--checkpoint-bucket` or `CARBONSIGHT_CHECKPOINT_BUCKET`). CarbonSight no longer creates buckets or adds flags to your command.
- A duration without a unit is rejected.
- The HTTP API is experimental. `/v1/runs` and `/v1/mappings/revalidate` are removed (use `carbonsight mappings validate`), and unknown or out-of-range request fields get `422`.
- The API takes `duration_hours` of 1 or more and returns carbon to two significant figures. The CLI scales shorter jobs itself.
- Docker Compose no longer starts Postgres, and publishes the API on `127.0.0.1` only.
- A GPU count that AWS does not sell, such as `A100:1`, is rejected.
- `train` defaults to `T4:1` and leaves CPUs and memory to the instance.
- When WattTime refuses a new token too, `advise`, `run` with a pinned region, `mappings validate` and `mappings refresh` stop with exit 1 instead of skipping regions.
- `--nvidia-smi` is removed. It measured the GPU of the machine you typed on, not the one the job runs on. Use `--gpu-util` if you know the number.
- A missing job file or a `--gpu-util` outside 0 to 1 exits 2, like other bad arguments, instead of 1.
- `carbonsight backtest` is removed. It scored its own choices and did not measure accuracy.
- `--carbon-price` is removed from `run` and `train`; deadline runs no longer score by price. `plan-static` keeps it.
- With `finish_by`, `run` takes a Spot region no dirtier than your normal region at once, keeps asking for Spot while there is time to recover from a reclaim, then stays on on-demand. `--no-spot` starts in the greenest region and hour. Repeated Spot refusals no longer end the run.
- Spot regions are limited by the on-demand cost in your normal region (data move included), not by 20% above the cheapest. A `--max-cost-premium` you set still applies. `POST /v1/recommendations` takes `normal_region`, and with `use_spot` applies `max_cost_premium` only if sent. Deploy the server before the CLI.

### Added

- Costs, CO2 and finish times include moving the job's S3 data to each region, found from the `s3://` paths in the job file or set in `carbonsight.data`. Results and `POST /v1/recommendations` rows gain `transfer_cost_usd`, `transfer_co2_kg` and `transfer_hours`. The API takes `data` (region and size only). Deploy the server before the CLI.
- `carbonsight setup` checks what you need and saves your WattTime login and preferences. `--check --json` and `--non-interactive` are for scripts and coding agents.
- `carbonsight --version`.
- `carbonsight demo`: a ranking over made-up sample data, with no account and no network.
- `docs/METHODOLOGY.md`. `CURRENT_STATE.md`, `IMPLEMENTATION_PLAN.md` and the advise guide are removed; `ARCHITECTURE.md` is the one current-state document.
- A `launch` extra that installs SkyPilot and boto3: `pip install "carbonsight[launch] @ git+https://github.com/isaacsun0813/CarbonSight.git#subdirectory=carbonsight"`.
- `run --resume RUN_ID` continues from an earlier run's checkpoints.
- Live AWS on-demand and Spot prices when AWS credentials exist, with a dated copy of AWS's public price list otherwise. Every output names the source.
- Durations can be combined, such as `1h30m`.
- `mappings validate --strict`.
- `GET /v1/ready` on the API.
- The API fetches forecasts and AWS prices on a timer and ranks from memory, and its image runs as a non-root user from a hash-locked dependency list.
- API keys: the API needs one for everything but `/health`, with per-key rate limits. `/docs` is off.
- Without a WattTime login, `advise` and `run` can use a CarbonSight API key (`CARBONSIGHT_API_KEY`, `CARBONSIGHT_API_URL`). No public service exists yet.

### Changed

- Regions are ranked on the average forecast over the whole job. Jobs longer than the forecast are extended from its last 24 hours and labeled.
- Regions without carbon data are left out and reported instead of getting a default value. A rejected WattTime login, or no data at all, stops before launch.
- A region whose WattTime mapping was never verified can no longer show `High` confidence.
- A Spot run without a deadline is a SkyPilot managed job, so it restarts after an interruption.

### Fixed

- `eu-west-2`, `us-east-2` and `us-west-2` use WattTime's current grids. London was always skipped, because its old grid no longer exists.
- An installed package finds its region list outside a source checkout.
- With `--checkpoint`, your whole `run` block runs, not only part of it.
