# CarbonSight guide for coding agents

**Get the user's approval before any command that launches.** `run` and `train --launch` start billed AWS machines unless you pass `--dry-run`. `--sky-smoke` and `--probe` also start billed machines.

## Steps

1. Install (there is no PyPI release yet): `pip install "git+https://github.com/isaacsun0813/CarbonSight.git#subdirectory=carbonsight"`. To launch later: `pip install "carbonsight[launch] @ git+https://github.com/isaacsun0813/CarbonSight.git#subdirectory=carbonsight"`.
2. Check: `carbonsight setup --check --json`. It changes nothing.
3. For each check whose `status` is not `ok`, apply its `fix`. Ask the user for account details; never put a password in a command flag or in a file you commit.
4. Rank regions: `carbonsight advise --yaml job.yaml --json`.
5. Preview a launch: `carbonsight run job.yaml --dry-run`.

## The job's data

Costs, CO2 and times include moving the data, found from the `s3://` paths in the job file. Read the lines on stderr: they say what was counted and what was not. If the data was not found or its size is unknown, ask the user where it is and how big, and add:

```yaml
carbonsight:
  data:
    region: us-east-1
    size_gb: 512
```

## Deadlines

With `--finish-by`, `run` takes a clean Spot region at once and goes on-demand, for good, only when waiting longer would risk the deadline. Suggest `--checkpoint` (needs the user's own S3 bucket): without it a reclaimed Spot machine loses all progress, and tight deadlines go straight to on-demand. `--no-spot` may wait for a greener start hour. The rules are in `docs/METHODOLOGY.md`.

## Saving setup without prompts

```bash
printf '%s\n' "$WATTTIME_PASSWORD" | carbonsight setup --non-interactive \
  --watttime-username NAME --watttime-password-stdin
```

With a CarbonSight API key instead of a WattTime login, set `CARBONSIGHT_API_URL` and run:

```bash
printf '%s\n' "$CARBONSIGHT_API_KEY" | carbonsight setup --non-interactive --api-key-stdin
```

Also accepted: `--checkpoint-bucket NAME`, `--max-cost-premium 0.35`, `--spot` or `--no-spot`, and `--json`.

## `setup` exit codes

| Code | Meaning |
|------|---------|
| 0 | Every required check is `ok` |
| 1 | A required check is not `ok`, or the config file cannot be read or written |
| 2 | Bad arguments |

## JSON fields

| Field | Meaning |
|-------|---------|
| `ok` | Every required check is `ok` |
| `config_path` | The config file |
| `checks[].name` | `rankings`, `aws`, `skypilot`, `checkpoint_bucket` or `config_file` |
| `checks[].required` | Whether exit 0 needs it (`false`: rankings work without it) |
| `checks[].status` | `ok`, `missing`, `invalid` or `unverified` (could not be checked) |
| `checks[].message` | What was found |
| `checks[].fix` | What to do; empty when `ok` |
| `preferences.max_cost_premium` | Extra cost accepted for a greener region, as a fraction. Spot must also cost less than on-demand in the normal region |
| `preferences.use_spot` | `true`, `false`, or `null` for each command's own default |
