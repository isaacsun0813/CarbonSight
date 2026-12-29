# CarbonSight

CarbonSight ranks AWS regions by the estimated CO₂ of a GPU training job, using [WattTime](https://www.watttime.org/) marginal grid emissions and a simple power model. It can then launch the job in the chosen region with [SkyPilot](https://docs.skypilot.co/).

**What is not proven yet:**

- No live end-to-end run on real WattTime, SkyPilot and AWS has been done. The [runbook](docs/E2E_RUNBOOK.md) says how to do one. Tests use stand-ins for all three.
- Each AWS region's grid matches WattTime's answer for our coordinates, but AWS does not publish exact sites, so the coordinates are approximate.
- kg figures are estimates from a power model, not measurements, certified accounting or offsets.
- Costs are public list prices, not your bill.
- The hosted service is not deployed, so you need your own WattTime login.

## Install

Python 3.11 or later. There is no PyPI release yet.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install "git+https://github.com/isaacsun0813/CarbonSight.git#subdirectory=carbonsight"
```

## Try it without an account

```bash
carbonsight demo
```

The demo ranks a 2-hour `T4:1` job over grid values made up in code. It makes no network call.

## Rank your own job

You need a WattTime login ([what the free plan covers](#free-watttime-plan)). Registration is an API call, described in [WattTime's documentation](https://docs.watttime.org/). This asks for your details without putting the password in your shell history. We have not run it:

```bash
python3 -c '
import getpass, json, urllib.request
body = {
    "username": input("Username: "), "password": getpass.getpass("Password: "),
    "email": input("Email: "), "org": input("Organization: "),
}
url = "https://api.watttime.org/register"
request = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
print(urllib.request.urlopen(request).read().decode())
'
```

The password needs at least 8 characters, with a letter, a number and a special character. Click the link in the verification email; until then the login is rejected. Then:

```bash
carbonsight setup
```

```bash
cat > job.yaml <<'EOF_JOB'
workdir: .
duration: 2h
resources:
  accelerators: T4:1
run: |
  python train.py
EOF_JOB
```

```bash
carbonsight advise --yaml job.yaml
```

Regions are listed greenest first. On-demand leaves out those that cost more than 20% above the cheapest (`--max-cost-premium` changes that). Spot (`--spot`) instead leaves out those that cost as much as on-demand in your normal region, or more.

### Sample output

This is from `carbonsight demo`, so **the carbon figures are made up**. `advise` prints the same table.

```text
SAMPLE DATA: made-up grid values. Not real emissions.
Sample job: T4:1 for 2 hours, on-demand.
                     SAMPLE DATA: made-up grid values. Not real emissions.
┏━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━┳━━━━━━━━━━━━━┳━━━━━━━━━━━━┓
┃ Region           ┃ IT CO2 mean (kg) ┃ IT CO2 p10-p90 ┃ Cost (USD) ┃ vs cheapest ┃ Confidence ┃
┡━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━╇━━━━━━━━━━━━━╇━━━━━━━━━━━━┩
│ aws/us-west-2    │             0.11 │        0.1-0.1 │      $1.05 │         +0% │       0.80 │
│ aws/eu-west-3    │             0.12 │        0.1-0.1 │      $1.23 │        +17% │       0.80 │
│ aws/eu-west-2    │             0.17 │        0.2-0.2 │      $1.23 │        +17% │       0.80 │
│ aws/us-east-2    │             0.21 │        0.2-0.2 │      $1.05 │         +0% │       0.80 │
│ aws/us-west-1    │             0.25 │        0.2-0.3 │      $1.26 │        +20% │       0.80 │
│ aws/ca-central-1 │             0.26 │        0.3-0.3 │      $1.17 │        +11% │       0.80 │
│ aws/eu-south-1   │             0.27 │        0.3-0.3 │      $1.23 │        +17% │       0.80 │
│ aws/eu-north-1   │             0.32 │        0.3-0.3 │      $1.12 │         +6% │       0.80 │
│ aws/us-east-1    │             0.32 │        0.3-0.3 │      $1.05 │         +0% │       0.80 │
│ aws/ap-south-1   │             0.33 │        0.3-0.3 │      $1.16 │        +10% │       0.75 │
│ aws/eu-west-1    │             0.43 │        0.4-0.4 │      $1.17 │        +12% │       0.80 │
└──────────────────┴──────────────────┴────────────────┴────────────┴─────────────┴────────────┘
Forecast window: 2026-12-24 09:35 to 2026-12-24 11:35 UTC
Prices: AWS public price list, 2026-12-24
  10 region(s) hidden — too expensive.
SAMPLE DATA: made-up grid values. Not real emissions.
```

The p10 to p90 range covers uncertainty in power draw only. It does not cover forecast error, so it does not show that one region beats another.

## Launch

**Launching starts billed AWS machines in your account.** You need AWS credentials, GPU quota in the region, and SkyPilot:

```bash
pip install "carbonsight[launch] @ git+https://github.com/isaacsun0813/CarbonSight.git#subdirectory=carbonsight"
```

**SkyPilot copies the login files it finds for any cloud, not only AWS, to the machines it launches**, such as `~/.aws/credentials`, the files under `~/.config/gcloud` and `~/.kube/config` (checked in SkyPilot 0.15.0). Launch from a user account or machine that holds only the logins the job needs.

Preview first, which starts nothing:

```bash
carbonsight run job.yaml --dry-run
```

Then `carbonsight run job.yaml`, with your `train.py` in the same folder.

### What gets created, and how to clean up

This list comes from the code and from SkyPilot's source. It has not been checked against a real account.

| Created | When | What it costs | Clean up |
|---|---|---|---|
| GPU instance | Every launch | By the hour. `g4dn.xlarge` (one T4) in `us-east-1` is $0.526 on-demand, public list price dated 2026-12-24 | See below |
| SkyPilot jobs controller, a CPU instance with a 50 GB disk | Spot runs without `--finish-by` (the default) | On-demand hours while up. It stops after 10 idle minutes, and its disk is still billed | `sky status` shows its name, then `sky down NAME` |
| SkyPilot temporary bucket `skypilot-filemounts-…` | Managed jobs that upload a `workdir` | S3 storage | SkyPilot removes it after the job; check S3 for leftovers |
| `s3://<your-bucket>/carbonsight/<run-id>/` | `--checkpoint` | S3 storage until you delete it | `aws s3 rm --recursive s3://<bucket>/carbonsight/<run-id>/` |

How long the GPU instance lives depends on how you launch:

- **Spot, no deadline** (default): a SkyPilot managed job. The instance is removed when the job ends. Stop it early with `sky jobs cancel --all`.
- **`--no-spot`, no deadline**: the instance **stays up and billing after your job ends**. Run `sky down NAME`, with the name from `sky status`.
- **`--finish-by`**: instances are set to remove themselves after 10 idle minutes. A job still running at the deadline is left up, and the CLI prints the `sky down` command.
- **`--probe`**: also starts and terminates one billed Spot GPU instance per candidate region.

## How savings are computed

`carbonsight history` and `carbonsight report` compare a finished run with a **modeled** run of the same job, started at once, on-demand, in the cheapest eligible region. Nobody runs that benchmark. The difference is therefore an **estimate**, never a measurement or an offset, and it can be negative. Runtime estimates and forecast error both affect it. Details: [methodology](docs/METHODOLOGY.md#savings).

## Free WattTime plan

WattTime's [data plans page](https://watttime.org/docs-dev/data-plans/), read on 2026-12-24, limits the free Basic plan's data to one region, `CAISO_NORTH`. Of the regions CarbonSight knows, only `us-west-1` is on that grid. With a free login, expect `advise` to rank that one region and report the others as skipped. Comparing regions needs a paid WattTime plan. This has not been tried with a real free account.

## More

- [Command reference](carbonsight/README.md)
- [Methodology](docs/METHODOLOGY.md): how the numbers are worked out and what they leave out
- [Architecture and known limits](ARCHITECTURE.md)
- [Examples](examples/README.md)
- [Contributing](CONTRIBUTING.md) and [security](SECURITY.md)
- MIT [license](LICENSE)
