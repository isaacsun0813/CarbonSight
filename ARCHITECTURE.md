# CarbonSight — notes on how this thing actually works

I’m writing this for Future Me (and anyone else on the repo) so I don’t have to re-derive the whole pipeline every time I touch the code. If I change the estimator, CLI, or folder layout, I should update this file too.

---

## What this project is trying to do

Cloud ML training burns electricity. That electricity comes from a **regional grid**, and grids are not equal — some hours you’re mostly wind/solar/hydro, some hours you’re leaning on gas or coal. CarbonSight’s job is basically: **given a job spec (GPU type, how long you think it’ll run, etc.), rank AWS regions by estimated CO₂** and optionally **patch a SkyPilot YAML and launch**.

It is **not** carbon removal, offsets, or a certified LCA. It’s a **rough IT operational estimate** using WattTime’s **MOER** data plus our own **power model**. Cooling, electrical losses, and other facility overhead are excluded because we do not have facility measurements. Good enough to compare regions and reason about tradeoffs; not something I’d put in a compliance report without more work.

---

## Where stuff lives

All the real Python is under **`carbonsight/`** (that’s where `pyproject.toml` is).

```
carbonsight/
  apps/cli/carbonsight_cli/     # Typer: advise, run, mappings
  apps/api/carbonsight_api/     # FastAPI, experimental
  packages/core/carbonsight_core/   # Brain — WattTime, registry, math, cloud adapters
    cloud/                      # Provider Protocols; AWS base, GPU catalog, live pricing, preflight
  tests/
  infra/                        # API container files
```

Rule I use: if it’s **domain logic** (how CO₂ is computed, how WattTime is called), it goes in **`carbonsight_core`**. If it’s **parsing flags, printing tables, or HTTP**, it’s **`cli`** or **`api`**. Keeps the core testable without spinning up a server.

---

## Mental model: what talks to what

You give it a **YAML** (SkyPilot-style) and **WattTime credentials**. We also load **`seed_registry.json`** — that’s the hand-maintained map from “AWS `eu-west-1`” to “which WattTime grid code(s)” and weights if it’s a mixture.

Flow that’s in my head:

- **Registry** answers: *which grid(s) does this datacenter sit on?*
- **WattTime** answers: *how dirty is a marginal MWh on that grid right now (forecast) or in the past (historical)?*
- **Power model** answers: *how many watts is this job probably drawing?* (we don’t know utilization, so we randomize — more on that below)
- **carbon_model** multiplies energy × MOER, converts units, runs Monte Carlo for a range

Optional: **boto** checks account-enabled regions (`describe_regions`), GPU quotas (spot or on-demand quota family matching the launch), and **instance type offerings** before `run` so we don’t recommend a region you can’t launch in. Live spot/on-demand pricing and preflight (quota, availability, enabled-regions) share **`BaseAWSProvider`** (`cloud/aws/base.py`) for session/client setup. Offerings use `ec2:DescribeInstanceTypeOfferings`; enabled regions use one `ec2:DescribeRegions` intersected with the registry (run preflight only). **SkyPilot** is what actually provisions the box and runs the `run:` block — we just shell out to `sky launch` / `sky jobs launch` with a patched YAML.

---

## Target system: observations, decisions, and execution

This diagram describes the intended system. Solid arrows show the main data flow; dashed arrows mark feedback paths still to build. Orange marks **INPUTS**, blue marks observation and estimation, purple marks planning, green marks execution, and yellow marks validation that is not yet implemented.

```mermaid
flowchart TD
    Inputs["INPUTS<br/>Job + GPU requirements + expected duration<br/>Deadline + cost/carbon constraints"] --> State

    subgraph Learn["Observe and learn spot behavior"]
        Probes["Availability probes<br/>Opt-in: once before planning<br/>Target: periodic observations"] --> History
        Events["Launch results + AWS interruptions<br/>Voluntary stops recorded separately"] --> History
        History["Persistent observation history<br/>Keep source, time, and placement"] --> Model
        Model["Survival model<br/>Estimate remaining lifetime"] --> Prediction
        Prediction["Lifetime estimate + source<br/>Target: validated survival probabilities<br/>and uncertainty"]
    end

    subgraph Decide["Choose the next action"]
        State["Current job state<br/>Progress + checkpoint + location"] --> Planner
        Carbon["WattTime forecasts + grid mapping<br/>Job power model"] --> Planner
        Price["AWS instance prices<br/>Restart + checkpoint transfer costs"] --> Planner
        Prediction --> Planner
        Planner["Shared decision engine<br/>Continue, wait, launch, migrate,<br/>or use on-demand fallback"]
    end

    Planner --> Execute["SkyPilot executor<br/>Perform the chosen action"]
    Execute --> Monitor["Observe job status<br/>Progress + checkpoints + interruptions"]
    Monitor --> State
    Monitor --> Events
    Monitor --> Done{"Job succeeded?"}
    Done -->|Yes| Report["Report outcome<br/>Cost + estimated operational carbon"]

    Prediction -.-> Saved["Save prediction before outcome"]
    Saved -.-> Validation["Compare predictions with later outcomes"]
    Monitor -.-> Validation
    Validation -.-> Quality["Measure calibration<br/>and scheduling benefit"]

    classDef inputs fill:#ffedd5,stroke:#c2410c,color:#431407,stroke-width:3px;
    classDef evidence fill:#dbeafe,stroke:#1d4ed8,color:#172554;
    classDef planning fill:#ede9fe,stroke:#6d28d9,color:#2e1065;
    classDef execution fill:#dcfce7,stroke:#15803d,color:#14532d;
    classDef future fill:#fef9c3,stroke:#a16207,color:#422006,stroke-dasharray:5 5;
    class Inputs inputs;
    class Probes,Events,History,Model,Prediction,Carbon,Price evidence;
    class State,Planner planning;
    class Execute,Monitor,Done,Report execution;
    class Saved,Validation,Quality future;
```

**One decision engine.** Initial planning chooses the first action; dynamic scheduling calls the same decision logic with updated state. A forecast horizon is how far the planner looks ahead, not a fixed itinerary it must store or execute. The target loop refreshes inputs periodically and after meaningful events, and changes placement only when the expected benefit justifies restart and transfer overhead. The current loop only re-decides when idle; it does not migrate a healthy job or refresh forecasts during execution. Progress is elapsed runtime rather than training steps, so observed job success must remain distinct from estimated work completed.

**The survival model exists; validated confidence does not yet.** `planning/survival.py` implements `NelsonAalenModel`, `VirtualInstanceTracker`, observation replay, and a volatility adjustment. A hybrid prior uses pooled observation history and Spot Instance Advisor bands as relative regional weights; with sparse data it uses a Gamma-exponential estimate, switching to Nelson–Aalen after five recorded interruption events per tracker. The no-history baseline is an assumed four-hour mean, not a measured AWS lifetime. These mechanics have unit tests in `tests/unit/test_planner_survival.py`; that is not evidence of real-world prediction accuracy. Probe-derived availability streaks are proxies for instance lifetimes, and voluntary stops provide lower bounds rather than interruption events.

**Validation is a separate target.** Save each prediction, its observation time, input provenance, and placement before seeing the outcome. Compare predicted survival with later observations while accounting for incomplete lifetimes. Measure both calibration (whether predicted probabilities match observed frequencies) and completed-job cost, estimated carbon, and deadline outcomes against a simpler policy. This prediction logging and evaluation loop is not implemented yet.

---

## `advise` — what I’d tell someone who’s never read the code

1. Parse the YAML into a **`JobSpec`** (GPU, count, duration, cpus, memory).
2. Load the registry JSON.
3. Build an **`AwsRegionRankingService`** (registry + **`WattTimeClient`**) and call **`rank`**. For each AWS region with a WattTime mapping it computes **`mapping_confidence`**, then **`JobCarbonEstimator.estimate_region`** → predicted kg CO₂ + rough USD cost. CLI and API both use the same service class.
4. Drop regions without carbon data (`heuristics/missing_data.py`). CarbonSight never substitutes a default intensity. If no region has data, or WattTime rejects the login, stop with an error.
5. Sort by **lowest CO₂ first** and apply **`--max-cost-premium`** (`heuristics/cost_ceiling.py`). Default 0.2 means “only show me regions that aren’t more than ~20% pricier than the cheapest option in our table.” Stops the table from being dominated by ultra-green but absurdly expensive regions unless I widen the premium.
6. Print the Rich table or `--json`: `{"regions": [...], "excluded": [...], "forecast_window": {...}}`.

Implementation: `carbonsight/apps/cli/carbonsight_cli/commands/advise.py`.

---

## `train` — same as advise/run, but YAML is generated from a script path

**`carbonsight train train.py`** builds a **temporary SkyPilot YAML** (default resources + `run: python path/to/train.py` relative to cwd), then runs the same **`run_advise`** path as **`advise`**. With **`--launch`**, it uses **`run_launch`** like **`run`**. No change to the estimator—only how the job spec is authored.

Implementation: `carbonsight/apps/cli/carbonsight_cli/commands/train.py`.

---

## `plan-static` — experimental one-shot advice only

**`carbonsight plan-static --yaml train.yaml --finish-by ...`** enumerates forecasted
region × start-time × spot/on-demand candidates and prints the best feasible candidate.
It is an experimental advisory command: it does **not** patch YAML, wait for the selected
start, or launch SkyPilot. The deadline can also come from `carbonsight.finish_by` in YAML.

Implementation: `carbonsight/apps/cli/carbonsight_cli/commands/plan_static.py` and
`carbonsight_core/planning/static.py`.

---

## `run` — same ranking, then actually launch

Same loop as advise, plus optional **quota check** and **instance offerings check** per region (when preflight is enabled). Pick the **greenest** row that still passes the cost filter, **inject `resources.infra` (`cloud/region`) into the YAML** (and strip legacy `cloud`/`region`/`zone` keys), **strip CarbonSight-only keys** (`duration`, `carbonsight`) so SkyPilot only sees valid task fields, write a temp file, call SkyPilot.

### One YAML file (CarbonSight + SkyPilot)

You can keep planning inputs in the same task YAML as SkyPilot. CarbonSight reads them, then removes them before launch:

```yaml
duration: 30m                    # work estimate (CarbonSight only)
carbonsight:
  finish_by: "2026-09-08T22:00:00Z"   # deadline → dynamic planner
  carbon_budget_kg: 10.0               # optional hard cap
  carbon_price: 5.0                    # optional shadow price (USD/kg)

resources:
  accelerators: T4:1
run: |
  python train.py
```

**CLI precedence:** `--finish-by`, `--carbon-budget`, and `--carbon-price` override YAML **only when you pass them**. Omit the flags to use YAML values. GPU utilization is **CLI-only** (`--gpu-util` or `--nvidia-smi`), not a YAML field.

Example: [`examples/skypilot/train.yaml`](../examples/skypilot/train.yaml).

`duration` is an optional runtime estimate. If omitted, the shared estimator uses
one hour as a comparison window and labels this in result notes; it does not predict
job length. CLI output labels this comparison. Unknown-duration runs keep the
frozen hourly baseline and leave pre-run job totals empty. Deadline and delayed-start planning require
an explicit positive duration. The live deadline loop requires observed SkyPilot
success and continues monitoring beyond the estimated duration, up to the deadline.
See [research references](papers/README.md) for the distinction between SkyPilot's
optional estimator and the runtime assumptions in the scheduling papers.

### Immediate on-demand baseline policy

The comparison models the same GPU job running immediately in the cheapest
eligible on-demand AWS region. Eligibility uses the registry, an explicit region
pin and any enabled-region, quota and offering checks in use. Quota checks use the pinned shape or the smallest compatible catalog shape,
and check requested vCPUs when a compatible shape is unavailable. Offering
checks use the representative instance shape. They cannot establish available
capacity or account headroom. The price is that of the instance the job runs on
and excludes setup, storage, transfers and other billing charges. Equal prices
are resolved by region code. A region without a grid mapping can still win.

Each real `run` or `train --launch` commits the baseline before ranking and
attaches the chosen plan and terminal evidence to that run ID. Every launch
attempt uses the task YAML read during validation. The ledger leaves planned
carbon empty when a pinned region launches without forecast data or the
deadline plan lacks forecast coverage across all its active windows. Advice
and launch output label missing forecast carbon unknown (JSON uses null). The same ID
links unmanaged clusters and run-specific Spot observations. Dry runs, no-exec,
SkyPilot validation and smoke tests create no run row. A process loss can leave a
planning or running record visible.

The snapshot keeps the decision time, price source and any captured WattTime
forecast. Carbon requires valid MOER units, issuance by the decision time and
coverage from every weighted grid over the comparison window. An unknown
duration leaves job totals unavailable at decision time. CPU-only
and other unmodeled resource shapes can launch with their original resources,
with their cost and carbon totals withheld. Deadline placement for CPU-only
resources uses forecast carbon when GPU prices are unavailable.

### Dynamic planner (`finish_by`)

When `carbonsight.finish_by` is set (or `--finish-by`), `run` first prints an advisory simulation (**`planning/plan_dynamic_job`**: greedy spot + idle/wait + Safety Net on-demand fallback against the deadline). A real launch then runs a **monitored event loop** in `run.py` driving **`planning/DynamicJob`**: it launches the chosen region/mode with unmanaged, detached `sky launch`, polls the job (`--poll-seconds`), and can re-decide after a structured preemption event or confirmed Spot capacity rejection (with `--checkpoint`, the script resumes from its own checkpoint). Waiting for a greener window uses `--idle-tick-hours`. Cost and carbon in the printed trajectory are estimates; a job still running at the deadline is left up (the CLI prints `sky down <cluster>`). `--dry-run`, `--no-exec`, `--validate-sky` and `--sky-smoke` do not start the loop.

**Spot lifetime prior (honesty).** The planner needs an expected spot lifetime per region. The baseline (`ASSUMED_SPOT_MEAN_LIFETIME_HOURS`, 4h) is a placeholder, **not** AWS data. The CLI labels whether estimates come from assumptions, pooled history, or regional history, and whether Advisor bands influence the prior. Preemptions in the advisory simulation are labeled "simulated preemption" and are never recorded. Real observations accumulate in a local SQLite table (`spot_observations`, default `~/.carbonsight/runs.db`, override `--db` / `CARBONSIGHT_DB`; module `carbonsight_core/spot_history.py`, no auth beyond a stub `StoreAuthenticator`): spot launch results (`launch`), observed preemptions (`preemption`) and probes (`probe`). On the next run that history is replayed into the survival model (`planning/survival.py`); a streak is closed as right-censored, not chained, when the run changes or an optional max gap is exceeded. Lifetime buckets default to 0.25h; that resolution does not establish the precision of sparse observations. Confirmed capacity failures count as unavailable. Earlier versions also recorded other launch errors as unavailable, so historical observations may include configuration failures.

Planning combines grid mixtures only at timestamps with finite forecast values for every contributing grid. Regions with no shared timestamps are excluded from forecast planning.

The Nelson–Aalen lifetime estimate integrates conditional survival over intervals measured in hours. Beyond the largest observed age it uses the assumed exponential tail with a four-hour mean, adjusted by the existing volatility factor. With no history, the exponential assumption gives the same remaining lifetime at any current age. This tail is an assumption that affects the scheduler's lifetime estimate.


**Spot Advisor weights (always on, no flag).** With a deadline, the CLI fetches the AWS Spot Instance Advisor bands once at startup (`cloud/aws/spot_advisor.py`), before the advisory simulation, and shares them with the simulation and the real loop. The bands (<5%, 5-10%, 10-15%, 15-20%, >20% interruption frequency, trailing 30 days, regional) come from an **undocumented JSON file** and are coarse, so they are used **only as relative regional weights** (`ADVISOR_BAND_WEIGHTS`, normalized to mean 1), never converted into hours of lifetime. The absolute level comes from our own data: a Gamma–exponential posterior `(1 + d) / (1/λ_prior + E)` with `λ_prior = pooled_scale x regional_weight` and a pooled scale seeded at the assumed 4h (`d` = observed preemptions, `E` = exposure hours including censored and open streaks; the pooled scale also uses the region's own data, so it is a rough empirical-Bayes estimate). Once a region has `MIN_EVENTS_FOR_NELSON_AALEN` (5) observed preemptions it switches to the Nelson–Aalen model. Most GPU instance types sit in the >20% band in every region, in which case the weights are equal and the result is the flat prior plus our data. If the fetch fails the run warns and falls back to the flat assumed prior. The band seen at observation time is stored in `spot_observations.advisor_band` so the weights can be checked or dropped later. Prior labels name the tier (for example `history: 2 events, 5.0h exposure x advisor band >20%`, `pooled history (3 events) x advisor band 5-10%`).

**Pre-plan probe (`--probe/--no-probe`, default off).** With `--probe`, a deadline and a real Spot-enabled launch, the CLI runs one probe per candidate region against AWS once, just before `plan_dynamic_job`. The results go into the same history as stored observations and are saved with the advisor band, so the simulation and the real loop both see them. One probe is only a snapshot (capacity existed or not at that moment), so it moves the prior a little at most; this is the only probe; there is no interval probing.

**Probe details.** `cloud/aws/probe.py` launches one Spot instance of the catalog type per candidate region and terminates it right away (the SkyNomad paper's availability probe). **It bills real GPU instances and needs vCPU quota**; it needs `ec2:RunInstances`/`TerminateInstances` and `ssm:GetParameter`, and uses the default VPC. Only conclusive results are recorded (capacity error = unavailable; quota, auth or throttling errors are logged and skipped). A probe only says capacity existed at that moment, not how long an instance would live. For jobs specifying an exact EC2 instance type, the CLI can query free regional Spot placement scores for the requested node count. Among regions within the cost ceiling, a higher score breaks ties in estimated emissions. Missing scores leave emissions as the primary ordering signal. Scores describe launch likelihood and stay out of the lifetime model. Error codes and AMI/VPC assumptions in the probe have not been verified on a real account.

Without `finish_by`, `run` uses the immediate greenest-region ranking. Optional
`--max-delay` start-time advice is printed only: `run` does not wait before launching.
`run` does not call the experimental static planner.

### SkyPilot validation

- **`--dry-run`** — print SkyPilot-ready patched YAML (no launch)
- **`--validate-sky`** — run `sky launch --dryrun` on the patched YAML
- **`--sky-smoke`** — minimal echo job with `sky launch --down` (provision + auto teardown)

Unmanaged execution uses a dedicated cluster name and a structured SkyPilot
queue record scoped to that cluster and job ID. The CLI checks this
capability locally before provisioning, including optional Spot probes.
SkyPilot 0.14.2 provides this JSON interface. An older interface that lacks
it can still launch managed jobs, with post-run observations unavailable.

Post-run duration comes from SkyPilot task start and end timestamps. Deadline
runs sum each observed task window in its region and purchase mode, excluding
idle gaps. Historical grid coverage and compute pricing are evaluated
independently. A missing queue or cluster leaves the outcome uncertain, so the
CLI retains the cleanup name and avoids a second launch. The SkyPilot 0.14.2
queue has no dedicated Spot preemption outcome. The monitor starts a final poll
at or after cutoff if the task still appears active or uncertain. Task bounds
are checked against launch and SkyPilot submission times. A cancellation during
setup can retain its end time with duration unavailable. Managed launches wait
for SkyPilot to finish, then query the managed job by its unique run name.
An unrecovered job uses its reported region and task timestamps. Recovered jobs
retain their terminal status with totals unavailable when per-attempt execution
history is missing. Observation and cleanup commands time out after 30 seconds,
leaving uncertainty and cleanup information visible.

Implementation: `commands/run.py`.

---

## Local run history and savings

The CLI stores run history in SQLite at `~/.carbonsight/runs.db`. Override it
with `--db` or `CARBONSIGHT_DB`. Opening an older database preserves its
run values and Spot observations. Older rows without decision and observation
provenance appear as legacy/unverified.

`history` shows the decision, plan and observed outcome. `report` and
`dashboard` compare verified completions, using identical run sets for each
metric's observed and baseline sums. Cost and carbon can have different compared
counts. Outputs label the result as an estimated difference versus the cheapest modeled
immediate on-demand benchmark. Runtime estimates and grid forecast error affect
the difference; it does not isolate scheduler benefit. Negative differences indicate a higher execution estimate. A zero baseline
has no defined savings percentage. The dashboard's checkpoint panel shows a
projection outside the savings totals.

The baseline uses declared useful-work hours when supplied. For an unknown
duration, a single uninterrupted observed task window can supply useful-work
hours. Cost uses the frozen hourly price. For either duration basis, writes validate issuance by the decision time and
forecast coverage over the full immediate window and persist the validated carbon
calculation rather than a separate caller-supplied total. History and reports read the
saved carbon total. Updating the installed power model leaves saved results
stable. Unknown-duration baseline totals are calculated once at completion
and stored separately from the decision snapshot.

## Checkpoint resilience for spot training

A Spot run without a deadline uses `sky jobs launch`, so SkyPilot relaunches an interrupted job. Checkpointing is separate and off by default. With `--checkpoint`:

1. **Storage**: the user's own S3 bucket (`--checkpoint-bucket` or `CARBONSIGHT_CHECKPOINT_BUCKET`) is mounted at `/ckpt`. CarbonSight never creates or deletes buckets. SkyPilot can only mount a whole bucket, so the job can read, change and delete everything in it: use a bucket just for checkpoints. It needs `s3:ListBucket`, `s3:GetObject`, `s3:PutObject` and `s3:DeleteObject`.
   Each run writes to `carbonsight/<run-id>/`, which relaunches of that run reuse and `--resume <run-id>` continues. The run ledger records each run's folder (`checkpoint_uri`), so resuming a resumed run stays in the first one. Delete it with `aws s3 rm --recursive s3://<bucket>/carbonsight/<run-id>/`, or set a lifecycle rule on `carbonsight/`.
2. **Environment**: the task gets `CARBONSIGHT_CKPT_DIR` and `CARBONSIGHT_SAVE_STEPS`. No flags are added to the user's command; the script saves and loads its own checkpoints.
3. **Wrapper** (`checkpoint_shim.py`, uploaded through `file_mounts`): runs the unchanged `run` block with `bash -c` in a new process group. It passes SIGTERM or SIGINT to the whole group, waits up to 110s for the group to empty, then kills it. After a signal it exits `128 + signal`, never 0, because SkyPilot does not relaunch a managed job that exited 0. Otherwise it exits with the block's own code.

The whole group gets the signal, including helpers such as `tee` in a pipeline and data loader workers, which stop unless they ignore it. Saving on the signal is best effort, since nothing reads AWS's Spot interruption notice; periodic saves are the real protection. A real preemption has not been tested.

The wrapper uses only the standard library and Python 3.8 syntax.

Implementation: `carbonsight/packages/core/carbonsight_core/checkpoint.py` (core), `checkpoint_shim.py` (remote wrapper).

---

## Other entrypoints (short)

- **`train`** — convenience wrapper: script path → temp YAML → advise or run (see above).
- **`mappings validate`** — hits WattTime `region_from_loc` per site, builds mixture-aware `wt_regions`, compares to stored registry; reports **mapping confidence**; `--json` for scripts; **exit 1 on drift** (exit 0 if creds missing). `--strict` is the release check: it also fails on skipped, unchecked or unverified regions. Recency is derived from `last_verified_at` (`heuristics/mapping_recency.py`), an unverified region is never labeled High, and no shipped mapping is verified yet. Core: `mapping/validate.py`.
- **`mappings refresh`** — re-resolves WattTime grid codes from site coordinates and updates `wt_regions` in the registry JSON; **dry-run by default**; `--write` persists (use `--out` to avoid overwriting bundled seed).
- **API** (experimental) — `POST /v1/recommendations` uses the same ranking service as `advise`; `/v1/regions` lists the registry and `/v1/ready` reports how many grids have a current forecast. The server ranks from memory: `carbonsight_api/refresh.py` fills a `ForecastSnapshot` and a `PriceTable` on a timer, and the service takes the snapshot in place of a `WattTimeClient`. It uses 71h of each forecast, not 72h, because the copy may be an hour old, and it rounds carbon to two significant figures after ranking. Everything but `/health` needs an API key (`carbonsight_api/auth.py`). `carbonsight_core/hosted.py` is the CLI's client for it, used when there is a key and no WattTime login.

---

## Terms I had to learn (no shame)

**MOER** — “marginal operating emissions rate.” Plain English: *if I use one more MWh of electricity at the margin of this grid, how much extra CO₂?* WattTime gives it in **lb CO₂ per MWh** a lot of the time. We convert to kg with **0.45359237**.

**Why marginal and not annual average?** Because the thing that responds to *your* extra load is usually the marginal generator, not the grid’s year-average mix.

**PUE** — power usage effectiveness: facility power / IT power. CarbonSight does not assume or estimate PUE, because a cloud region can span unknown facilities and we do not have their cooling or facility-energy measurements.

**Mixture** — sometimes one AWS region is modeled as split across two WattTime regions with weights. We take a **weighted average** of MOER, same idea as mixing two signals.

**Forecast vs historical** — before launch we average the forecast over the job window. After `run`, we can integrate **historical** points over the actual window for a more grounded number.

---

## The math, in words I can explain to my dad

**Core identity:**

> kg CO₂ ≈ (IT MWh over the job) × (MOER in lb/MWh) × (lb → kg)

**IT MWh** isn’t just “GPU nameplate watts × hours.” We model **IT watts** (base + GPU + CPU + mem + small network), then multiply by **duration**. GPU power is interpolated between idle and peak using a **random utilization** each Monte Carlo draw because I don’t know if your training script is pegging the GPU or waiting on I/O. This deliberately excludes cooling and other facility overhead.

**GPU specifications.** Published maximum board power and explicit hardware aliases live in
[`gpu_power_specs.json`](carbonsight/packages/core/carbonsight_core/estimator/gpu_power_specs.json).
Each entry has a manufacturer source link; the catalog records its review date. For example,
L4 uses a 72 W maximum, while AWS A10G uses 300 W. These are hardware envelopes, not
measured training power. The idle floor is explicitly assumed at 10% of that maximum,
and power is interpolated linearly with utilization. Unqualified A100, V100, H100, and
H200 names use the highest cataloged variant envelope; explicit PCIe/SXM/NVL aliases
select their own specifications. Unknown names require a positive, finite per-GPU
`carbonsight.gpu_power_limit_w` in YAML, or `gpu_power_limit_w` in the API request,
instead of receiving generic watts. Result notes identify the limit, source, and model assumptions.

**Keeping specifications current.** Review the linked vendor document when adding or
updating an entry, retain exact variant names, update `reviewed_on`, and run the catalog
checks in `tests/unit/test_gpu_telemetry.py`. New entries and aliases are data-only changes;
there is no network lookup during estimation and no automatic source refresh. This catalog
covers power modeling only: AWS instance selection, quotas, and pricing have separate
catalogs. AWS instances are matched on the exact GPU name in the price file, so a
power-model variant does not establish launch support.

For each region-ranking request, we sample IT power **1000 times** (Monte Carlo) once for the job and reuse those samples across all candidate regions. Each region applies its own MOER, fetched outside the sampling loop. Sort the 1000 kg outcomes → **mean**, **p10**, **p90**. The range reflects the assumed utilization distribution, not validated confidence in actual emissions. GPU utilization is sampled uniformly from 60–90% unless supplied; CPU utilization is sampled uniformly from 40–60%. No normal distribution is imposed.

**Cost** is separate: the hourly price of the whole instance the job runs on × nodes × hours. `aws_instance_for_job` picks the smallest instance with the requested GPU count (fractions round up) that meets the CPU and memory request; a GPU count AWS does not sell is rejected before ranking. One `PriceTable` (`cloud/aws/prices.py`) is built per command and used by the ranking, the planners, the totals and the baseline, and every output names its source and date.

- **Live** (default when boto3 finds credentials): `pricing:GetProducts` for on-demand and `ec2:DescribeSpotPriceHistory` for current Spot prices (cheapest zone), only in the regions `ec2:DescribeRegions` reports enabled. Any API or permission error switches every region to the packaged list, so live and packaged prices are never compared with each other. A region AWS quotes no price for is skipped.
- **Packaged** (`cloud/aws/gpu_prices.json`, built from AWS's public price list by `scripts/refresh_aws_prices.py`, refreshed by a weekly workflow that opens a pull request): used with `--static-pricing`, `CARBONSIGHT_LIVE_AWS_PRICING=0`, no credentials, and by the API until its first price refresh or when a live table is over 24h old. Spot is then estimated at 35% of on-demand (`heuristics/spot_price.py`).

These are public list prices. Private discounts, Savings Plans and credits are not included, so it is for comparing regions, not a quote of your bill.

**Forecast window:** each region is scored on its average forecast MOER over the whole job, starting at the moment of ranking (one hour when no `duration` is given). For a mapping with several grids it is the weighted sum of their averages. Power and hours are the same in every region, so this average decides the order. The average is over covered time; a region with more than 5 minutes uncovered counts as missing data. WattTime forecasts stop at 72h, so for longer jobs the remaining hours use the average of the forecast's last 24h (`heuristics/long_jobs.py`), and the output says how many hours were extrapolated. The p10 to p90 range covers power uncertainty only; it does not show whether one region reliably beats another.

**Post-run:** historical MOER gets a **time-weighted** average across the window (WattTime points are ~5 min apart; we clip partial intervals at the edges). Power uses the shared deterministic expected-IT-power function, while the **grid** signal is historical. This remains an estimate, not metered energy.

---

## Where this is weak (I’m not going to pretend)

- **Watts remain modeled.** `--nvidia-smi` supplies utilization, not measured power, and does not validate the assumed idle floor or linear power curve. MOER can be right and kg CO₂ can still be off if utilization is weird.
- **Facility overhead is excluded.** We do not know the PUE, cooling system, or electrical losses of the specific cloud facility serving a job.
- **Pricing** is public list prices; without credentials it is a dated copy, and Spot is a flat 35% guess.
- **Registry** is human-maintained; wrong WattTime v3 code → wrong grid. `mappings validate` exists for a reason.
- **Post-run timing** is subprocess wall time, not guaranteed cluster semantics for every SkyPilot mode.

---

## If I need to change something — file map

| What I’m touching | File |
|-------------------|------|
| CO₂ math, Monte Carlo, post-run | `carbonsight/packages/core/carbonsight_core/estimator/carbon_model.py` |
| Watt curves, expected and sampled IT power | `.../estimator/power_model.py` |
| $ estimates, spot/on-demand pricing | `.../cloud/aws/prices.py`, `.../cloud/aws/live_prices.py`, `.../cloud/aws/gpu_catalog.py`, `.../cloud/aws/gpu_prices.json` |
| AWS shared boto plumbing | `.../cloud/aws/base.py` |
| Mapping drift / refresh | `.../mapping/validate.py`, `.../mapping/refresh.py` |
| Preflight (quota, offerings, enabled regions) | `.../cloud/aws/` (`quota.py`, `availability.py`, `enabled_regions.py`) |
| Region → grid JSON (packaged default) | `.../mapping/seed_registry.json` |
| Ranking rules (missing data, cost ceiling) | `.../heuristics/` |
| WattTime client / auth / retries | `.../watttime.py` |
| Time-shift scheduling | `.../scheduler.py` |
| Job planning (static + dynamic, finish-by) | `.../planning/` |
| Persistent run ledger (SQLite) | `.../tracking.py` |
| Checkpoint core (task YAML changes) | `.../checkpoint.py` |
| Checkpoint shim (remote SIGTERM wrapper) | `.../checkpoint_shim.py` |
| Config (environment, then `~/.carbonsight/config.toml`) | `.../config.py` |
| Setup checks | `carbonsight/apps/cli/carbonsight_cli/setup_checks.py` |
| CLI commands | `carbonsight/apps/cli/carbonsight_cli/commands/` |
| API routes | `carbonsight/apps/api/carbonsight_api/routes/` |

---

## Tests

From `carbonsight/`:

```bash
PYTHONPATH=packages/core:apps/cli pytest tests/ -v
```

---

That’s the gist. If this doc and the code disagree, **the code wins** until I fix one of them.
