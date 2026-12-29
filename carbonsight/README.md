# CarbonSight

CarbonSight ranks AWS regions by the estimated CO₂ of a GPU training job (WattTime marginal emissions and a power model) and can launch the job there with SkyPilot. The kg figures are estimates, costs are public list prices, and no live end-to-end run has been done. See the [project README](https://github.com/isaacsun0813/CarbonSight/blob/main/README.md) for what is not proven, what launching creates and what the free WattTime plan covers, and the [methodology](https://github.com/isaacsun0813/CarbonSight/blob/main/docs/METHODOLOGY.md).

## Quick start

Python 3.11 or later. There is no PyPI release yet.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install "git+https://github.com/isaacsun0813/CarbonSight.git#subdirectory=carbonsight"
carbonsight demo
carbonsight setup
```

`demo` needs no account and shows made-up sample data. The rest needs your own WattTime login.

```bash
cat > job.yaml <<'EOF_JOB'
workdir: .
duration: 2h
resources:
  accelerators: T4:1
run: |
  python train.py
EOF_JOB
carbonsight advise --yaml job.yaml
```

To launch, install the `launch` extra: `pip install "carbonsight[launch] @ git+https://github.com/isaacsun0813/CarbonSight.git#subdirectory=carbonsight"`. **SkyPilot copies the login files it finds for any cloud, not only AWS, to the machines it launches**, such as `~/.aws/credentials`, the files under `~/.config/gcloud` and `~/.kube/config` (checked in SkyPilot 0.15.0). Launch from a user account or machine that holds only the logins the job needs.

## Set up

```bash
carbonsight setup
```

It checks what you need, asks only for what is missing, and saves the answers. It creates nothing in AWS.

| Check | Needed for |
|-------|------------|
| `rankings`: your own [WattTime](https://www.watttime.org/) login, or a CarbonSight API key | Everything (required) |
| `aws`: AWS credentials, in AWS's own files | Launching |
| `skypilot`: the `sky` command (the `launch` extra) | Launching |
| `checkpoint_bucket`: your own S3 bucket | `--checkpoint` |

It then offers two defaults, the extra cost you accept for a greener region and Spot or on-demand. Press Enter to keep the current one.

The answers go to `~/.carbonsight/config.toml` (or `CARBONSIGHT_CONFIG`), which only your user can read. The WattTime password is stored there as plain text, and comments you add to the file are not kept. A command flag beats an environment variable, which beats the file; a blank variable counts as not set. You can also skip `setup` and copy [`.env.example`](https://github.com/isaacsun0813/CarbonSight/blob/main/carbonsight/.env.example) to `.env`, or export `WATTTIME_USERNAME` and `WATTTIME_PASSWORD`.

### Where rankings come from

With a WattTime login set, `advise` and `run` compute rankings on your machine; this always wins. Without one, a CarbonSight API key (`CARBONSIGHT_API_KEY`) and service URL (`CARBONSIGHT_API_URL`, `https` except for localhost) make them ask the hosted service. No public service exists yet.

A hosted request sends the GPU type and count, instance type, node count, CPUs, memory, GPU utilization and power limit, duration, Spot choice, normal region (for Spot), cost premium, carbon budget, and the regions that passed your own AWS checks (and a pinned one). It does not send your YAML, job name or commands.

In hosted mode `--finish-by` and `--max-delay` are not available, baseline and post-run carbon show as unavailable, and a job under one hour is estimated as one hour and scaled down. `plan-static` and `mappings` need a WattTime login.

For scripts and coding agents, `carbonsight setup --check --json` reports without changing anything and `--non-interactive` never prompts. See the [agent guide](https://github.com/isaacsun0813/CarbonSight/blob/main/carbonsight/apps/cli/carbonsight_cli/AGENT_GUIDE.md).

## Minimal flow

### Option A — one task YAML (recommended)

Write a **SkyPilot-style YAML** with optional CarbonSight planning fields. Example: [`examples/skypilot/train.yaml`](https://github.com/isaacsun0813/CarbonSight/blob/main/examples/skypilot/train.yaml).

```yaml
duration: 30m
carbonsight:
  finish_by: "2026-09-08T22:00:00Z"
resources:
  accelerators: T4:1
run: |
  python train.py
```

`duration` is optional estimated runtime, not a deadline or execution limit. Omit it
for a clearly labeled one-hour carbon/cost comparison; `train --duration` is also
optional. JSON results mark these comparisons in `notes`. A run with unknown runtime
launches normally through SkyPilot but skips job-total ledger estimates. Deadline
planning (`finish_by`, including `plan-static`) and delayed-start advice require an
explicit positive runtime estimate. Actual job success comes from SkyPilot status,
even when the job runs longer than estimated. Deadline outcomes remain best effort;
the monitor exits at the deadline and leaves an unfinished cluster running with a warning.

Durations, including `--max-delay`, combine `d`, `h`, `m` and `s` in that order, such as
`1h30m`, `1d` or `45s`. A number without a unit is rejected.

CarbonSight reads `duration` and `carbonsight.*` for estimates/planning, then **strips** those keys before SkyPilot launch. GPU power: pass `--gpu-util 0.75` on the CLI (not stored in YAML).

GPU power limits come from the source-linked
[hardware catalog](https://github.com/isaacsun0813/CarbonSight/blob/main/carbonsight/packages/core/carbonsight_core/estimator/gpu_power_specs.json).
For an uncataloged GPU, or a verified deployment-specific limit, supply watts **per GPU**:

```yaml
carbonsight:
  gpu_power_limit_w: 72
```

The API accepts the same `gpu_power_limit_w` field. Limits must be positive and finite;
unknown GPU names without a limit are rejected. Estimates still use an assumed idle
floor of 10% of maximum power and a linear utilization curve; they are not measurements.
A supplied limit overrides the catalog and is labeled as user-provided in result notes.
Power-model coverage does not imply AWS instance, pricing, or launch support for that GPU.
Catalog sources are reviewed manually; see the [methodology](https://github.com/isaacsun0813/CarbonSight/blob/main/docs/METHODOLOGY.md#power-model).

1. **Advise** — ranked regions (greenest first, within the [cost limits](https://github.com/isaacsun0813/CarbonSight/blob/main/docs/METHODOLOGY.md#cost-limits)):

   ```bash
   carbonsight advise --yaml path/to/train.yaml --json
   ```

2. **Run** — pick region, patch YAML, call SkyPilot:

   ```bash
   carbonsight run path/to/train.yaml --dry-run        # SkyPilot-ready patched YAML
   carbonsight run path/to/train.yaml --validate-sky   # sky launch --dryrun
   carbonsight run path/to/train.yaml --yes            # needs `sky` CLI + cloud creds
   ```

   With `finish_by` in YAML (or `--finish-by`), `run` uses the **dynamic planner** for deadline-aware region/mode choice. It takes a clean Spot region at once and goes on-demand only when waiting longer would risk the deadline ([rules](https://github.com/isaacsun0813/CarbonSight/blob/main/docs/METHODOLOGY.md#deadlines)).

3. **Experimental static plan** — print one-shot region/start/mode advice without launching:

   ```bash
   carbonsight plan-static --yaml path/to/train.yaml --finish-by 2026-11-10T12:00:00Z
   ```

   This command is advisory only: it does not patch YAML, wait until the selected start,
   or launch SkyPilot. Without `finish_by`, `run` uses immediate region ranking.
   `run --max-delay` prints start-time advice but does not delay launch.

### Option B — `train` (no YAML hand-authoring)

From your **project root** (so paths match what SkyPilot uploads):

```bash
carbonsight train path/to/train.py --json
carbonsight train path/to/train.py --launch --dry-run   # show patched YAML
carbonsight train path/to/train.py --launch --yes       # launch with SkyPilot
```

Defaults: `T4:1`, unknown runtime, CPUs and memory left to the instance. Override with `--accelerators`, `--duration`, `--cpus`, `--memory`, `--name`.

Optional: `--gpu-util 0.72` if you know how busy the GPU will be.

### Prices

Costs are the public list price of the instance your job runs on, without private discounts, Savings Plans or credits. With AWS credentials, `advise`, `run` and `plan-static` read current prices; this needs `pricing:GetProducts`, `ec2:DescribeSpotPriceHistory` and `ec2:DescribeRegions`. Otherwise, or with `--static-pricing`, they use a dated copy of AWS's public price list and estimate Spot at 35% of on-demand. Every output names the source and date. A GPU count AWS does not sell, such as `A100:1`, is rejected.

### Your data

A region away from your data has to copy it, which costs money, time and CO2. `advise`, `run` and `plan-static` find the `s3://` paths in `file_mounts`, `setup` and `run`, read each bucket's region and size, and add the move to every other region. Listing needs `s3:ListBucket`. Only region and size are sent to the hosted service, never a bucket name.

If your script loads data itself, or the paths cannot be read, declare it. This replaces detection:

```yaml
carbonsight:
  data:
    region: us-east-1
    size_gb: 512
```

The speed and network energy are assumptions; see [moving the data](https://github.com/isaacsun0813/CarbonSight/blob/main/docs/METHODOLOGY.md#moving-the-data).

## Commands

| Command | Purpose |
|---------|---------|
| `carbonsight train SCRIPT.py [--json] [--launch ...]` | Build a SkyPilot task from `python SCRIPT.py`, then same as advise or run |
| `carbonsight advise --yaml FILE [--json] [--max-cost-premium P]` | Rank regions by CO₂ (and cost), filter expensive outliers |
| `carbonsight run FILE [--dry-run] [--no-exec] [--skip-preflight]` | Advise + optional AWS preflight + patch YAML + `sky launch` / `sky jobs launch` |
| | `--finish-by`, `--carbon-budget` override YAML only when set; else use `carbonsight.*` in the file. `--carbon-price` is for `plan-static` only |
| | `--probe` opts in to billable Spot capacity probes before a Spot-enabled deadline launch with `run` or `train --launch` |
| | `--validate-sky` (`sky launch --dryrun`), `--sky-smoke` (minimal job + `--down`) |
| | `--checkpoint` mounts your S3 bucket and passes stop signals to your script (off by default); `--checkpoint-bucket`, `--resume RUN_ID` |
| `carbonsight mappings validate [--json] [--strict]` | Compare stored `wt_regions` to live `region-from-loc` (mixture-aware); exit `1` on drift; skipped without creds. `--strict` (release check) also fails on skipped, unchecked or unverified regions. Unverified regions are never `High` |
| `carbonsight mappings refresh [--write]` | Re-resolve WattTime regions from site coords; dry-run by default |
| `carbonsight demo` | Rank a sample job over made-up grid values; no account or network |
| `carbonsight plan-static --yaml FILE --finish-by TIME` | Print one region, start time and mode; launches nothing |
| `carbonsight history`, `report`, `dashboard` | Saved runs and estimated savings |
| `carbonsight setup [--check] [--non-interactive] [--json]` | Check your setup and save what is missing |
| `carbonsight --version` | Print the installed version |

`advise`, `run`, `train`, `plan-static` and `mappings` use the registry shipped in the package; `--registry FILE` replaces it.

`advise` and `run` rank on each grid's average forecast MOER over the whole job and print the window, for example `Forecast window: 2026-01-01 00:00 to 2026-01-06 00:00 UTC (last 48h extrapolated from the forecast's final 24h)`. WattTime forecasts stop at 72h.

`advise --json` prints `{"regions": [...], "excluded": [...], "forecast_window": {...}}`. Regions are greenest first; each excluded entry has `region`, `rule` (`preflight`, `missing_data` or `cost_ceiling`) and `reason`. `advise` and `run` exit `1` when the WattTime login is rejected, when no region has carbon data, or when nothing is left to rank. A region pinned in the YAML can still launch without a forecast (carbon `unknown`) if there is no deadline or carbon budget.

For an ordinary Spot job with flexible placement, CarbonSight gives SkyPilot up to five affordable AWS regions in estimated emissions order. An explicit AWS region limits placement to that region. CarbonSight rejects zone pins and user-supplied `ordered` or `any_of` alternatives before launching. For an explicit EC2 instance type, fresh placement scores can break emissions ties. A Spot run without a deadline is a SkyPilot managed job; its post-run estimate is omitted when SkyPilot does not report the region. Deadline runs monitor attempts individually so the scheduler can reconsider the remaining time after a capacity rejection.

## Spot interruptions and checkpoints

A Spot run without a deadline is a SkyPilot managed job, so it restarts after AWS reclaims the machine. It starts from the beginning unless you pass `--checkpoint` and your script saves and loads its own checkpoints. A real preemption has not been tested yet.

`--checkpoint` needs your own S3 bucket, from `--checkpoint-bucket NAME` or `CARBONSIGHT_CHECKPOINT_BUCKET`. CarbonSight never creates or deletes buckets. **Use a bucket that holds only checkpoints:** the whole bucket is mounted on the machine, so your job can read, change and delete everything in it.

```bash
carbonsight run train.yaml --checkpoint --checkpoint-bucket my-checkpoints
carbonsight run train.yaml --checkpoint --checkpoint-bucket my-checkpoints --resume <run-id>
```

Each run writes to `s3://<bucket>/carbonsight/<run-id>/`, and the path is printed before launch. A restart after an interruption reuses the folder. `--resume <run-id>` continues in the folder that run used, so resuming a resumed run stays in the first folder. It needs the same bucket, stops if the run was recorded without a checkpoint, and warns if the run may still be active. An ID with no local record (for example from another machine) is used as the folder name, with a warning.

The AWS credentials on the machine need `s3:ListBucket`, `s3:GetObject`, `s3:PutObject` and `s3:DeleteObject` on the bucket. You pay for the storage until you delete it: `aws s3 rm --recursive s3://<bucket>/carbonsight/<run-id>/`, or add an S3 lifecycle rule on `carbonsight/`.

With `--checkpoint`, your `run` block runs unchanged under `bash`, with two environment variables:

| Variable | Value |
|----------|-------|
| `CARBONSIGHT_CKPT_DIR` | This run's folder in the mounted bucket, kept across restarts |
| `CARBONSIGHT_SAVE_STEPS` | `--checkpoint-interval` (default 500) |

CarbonSight adds no flags to your command. With Hugging Face:

```python
ckpt_dir = os.environ["CARBONSIGHT_CKPT_DIR"]
args = TrainingArguments(output_dir=ckpt_dir, save_strategy="steps", save_steps=int(os.environ["CARBONSIGHT_SAVE_STEPS"]))
trainer = Trainer(model=model, args=args, train_dataset=data)
trainer.train(resume_from_checkpoint=get_last_checkpoint(ckpt_dir))  # from transformers.trainer_utils
```

With Lightning:

```python
ckpt_dir = os.environ["CARBONSIGHT_CKPT_DIR"]
save = ModelCheckpoint(dirpath=ckpt_dir, save_last=True, enable_version_counter=False,
                       every_n_train_steps=int(os.environ["CARBONSIGHT_SAVE_STEPS"]))
last = os.path.join(ckpt_dir, "last.ckpt")
Trainer(callbacks=[save]).fit(model, ckpt_path=last if os.path.exists(last) else None)
```

Both save every `--checkpoint-interval` steps and resume from the last save. These periodic saves are your real protection. Saving on interruption is best effort: neither CarbonSight nor SkyPilot reads AWS's Spot interruption notice, so SIGTERM may arrive only as the machine shuts down, or not in time to save. To try anyway, trap SIGTERM, as [`train_stub.py`](https://github.com/isaacsun0813/CarbonSight/blob/main/examples/skypilot/train_stub.py) does. The signal goes to every process in the block, so PyTorch `DataLoader` workers stop with an error unless they ignore it:

```python
def ignore_stop(worker_id):
    signal.signal(signal.SIGTERM, signal.SIG_IGN)

DataLoader(data, num_workers=4, worker_init_fn=ignore_stop)
```

## API (optional, experimental)

The API may change and must not be exposed to the internet. Everything except `/health` needs `Authorization: Bearer <key>`; see the [runbook](https://github.com/isaacsun0813/CarbonSight/blob/main/docs/HOSTED_RUNBOOK.md) to create one.

```bash
pip install -e ".[api]"
uvicorn carbonsight_api.main:app --reload
```

The server needs its own `WATTTIME_USERNAME` and `WATTTIME_PASSWORD`. It fetches every grid's forecast at startup and every 15 minutes, keeps them in memory, and ranks from that copy, so a request never calls WattTime or AWS. A forecast is used until an hour after WattTime issued it. It can also run in a container (`docker compose -f infra/docker/docker-compose.yml up --build`).

- `GET /health` — the process is up
- `GET /v1/ready` — `200` with the number of grids that have a current forecast; `503` when none do
- `GET /v1/regions` — regions and their mapping confidence
- `GET /v1/openapi.json` — the request and response schema; the `/docs` pages are off
- `POST /v1/recommendations` — GPU, size, duration and cost limits, returning the same object as `advise --json`; `503` when no region has a current forecast

The server takes jobs of one hour or more and returns carbon to two significant figures. It never returns WattTime's values, but a kg estimate divided by the job's energy (which follows from the GPU, size and duration) gives an approximate forecast average (MOER) for that grid, and repeated requests can narrow it further.

A bad or missing key gets `401`, too many requests `429`, unknown fields and out-of-range values `422`. Errors are `{"detail": "<one line>"}`.

Validate mappings (CI-friendly without creds):

```bash
carbonsight mappings validate --json   # status: skipped without creds; ok or drift with creds
```

## AWS permissions

These are CarbonSight's own calls. SkyPilot needs its own permissions to launch.

| For | Actions |
|---|---|
| Live prices | `pricing:GetProducts`, `ec2:DescribeSpotPriceHistory`, `ec2:DescribeRegions` |
| `run` preflight | `ec2:DescribeRegions`, `ec2:DescribeInstanceTypeOfferings`, `servicequotas:GetServiceQuota` |
| A job that names an `instance_type` | `ec2:GetSpotPlacementScores` |
| Data in `s3://` paths | `s3:ListBucket` on those buckets |
| `--probe` | `ec2:RunInstances`, `ec2:TerminateInstances`, `ssm:GetParameter` |
| `--checkpoint`, on the launched machine | `s3:ListBucket`, `s3:GetObject`, `s3:PutObject`, `s3:DeleteObject` on the bucket |

`setup` checks the bucket name only and makes no AWS call for it.

## WattTime rate limits

From [WattTime's documentation](https://docs.watttime.org/), read on 2026-12-24, per user and per minute: 6,000 tokens for data requests (a forecast costs 1; historical data costs 1 per day requested) and 20 requests to `/login`, `/v3/my-access` and `/v3/maps` together. Over a limit, WattTime answers `429`.

## Environment variables

A command flag beats an environment variable, which beats the saved setup.

| Variable | Purpose |
|---|---|
| `WATTTIME_USERNAME`, `WATTTIME_PASSWORD` | Your WattTime login |
| `CARBONSIGHT_API_KEY`, `CARBONSIGHT_API_URL` | Hosted rankings instead of a WattTime login |
| `CARBONSIGHT_CONFIG` | Where `setup` saves (default `~/.carbonsight/config.toml`) |
| `CARBONSIGHT_DB` | Run history (default `~/.carbonsight/runs.db`) |
| `CARBONSIGHT_CHECKPOINT_BUCKET` | Bucket for `run --checkpoint` |
| `CARBONSIGHT_MAX_COST_PREMIUM`, `CARBONSIGHT_USE_SPOT` | Saved preferences for `advise` and `run` |
| `CARBONSIGHT_LIVE_AWS_PRICING` | `0` uses the packaged price list |
| `REQUEST_TIMEOUT`, `CACHE_TOKENS` | WattTime client settings |

## License

[MIT](https://github.com/isaacsun0813/CarbonSight/blob/main/LICENSE).
