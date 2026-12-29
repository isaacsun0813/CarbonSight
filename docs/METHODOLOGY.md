# Methodology

CarbonSight estimates the CO₂ from the electricity your job's computers draw, per AWS region. The estimate is meant for comparing regions. It is not certified accounting, a life-cycle assessment or an offset.

```text
kg CO2 = IT energy (MWh) × marginal emissions rate (lb/MWh) × 0.45359237
```

## Marginal emissions

WattTime publishes a **marginal operating emissions rate** (MOER): the CO₂ released per extra MWh drawn from a grid at a given time. CarbonSight uses it rather than an annual average because your job's extra load is met by whichever generator responds to it. A response whose units are not `lbs_co2_per_mwh` is rejected.

## Averaging over the job

Each region is scored on its average forecast MOER over the whole job, starting at the moment of ranking. A job without `duration` is compared over one hour and labeled so. Where a region is split across several grids, the score is the weighted sum of their averages. Power and hours are the same in every region, so this average decides the order.

A region with more than 5 minutes of the window uncovered has no carbon data. It is left out and reported; CarbonSight never substitutes a default value.

## Jobs longer than the forecast

WattTime forecasts stop at 72 hours. For the hours after that, CarbonSight uses the average of the forecast's last 24 hours, which spans one daily cycle, and prints how many hours were extrapolated. The hosted service uses 71 hours, because its copy of a forecast may be an hour old.

## Power model

The model covers each node's IT power:

| Part | Assumption |
|---|---|
| GPU | Idle is 10% of the card's published maximum board power, rising linearly with utilization |
| GPU utilization | Sampled uniformly from 60–90%, unless `--gpu-util` supplies it |
| CPU | 30 W idle to 150 W per 8 vCPUs, utilization sampled from 40–60% |
| Memory | 0.4 W per GiB; 40 GiB per GPU if the job does not say |
| Base and network | 200 W and 20 W per node |

These are assumptions, not measurements. Maximum board power comes from [`gpu_power_specs.json`](../carbonsight/packages/core/carbonsight_core/estimator/gpu_power_specs.json), which links each vendor source and records its review date. An L4 is 72 W and AWS's A10G is 300 W. Unqualified `A100`, `V100`, `H100` and `H200` take the highest cataloged variant. An unknown GPU needs `carbonsight.gpu_power_limit_w` in the job YAML (`gpu_power_limit_w` in the API). To update the catalog, check the vendor document, keep exact variant names, update `reviewed_on` and run `tests/unit/test_gpu_power.py`.

## Moving the data

A region that does not hold the job's data has to read it from where it is. CarbonSight adds that move to the region's cost, CO2 and finish time, before the cost ceiling is applied:

- **Where the data is.** The `s3://` paths in `file_mounts`, `setup` and `run`. The bucket's region is read from S3 without a login, and the size by listing the files with yours, up to 20,000 files (the size is then a lower bound). `carbonsight.data` (`region` and `size_gb`) replaces this. A region or size that cannot be read is reported, never counted as zero. 1 GB is 1024^3 bytes.
- **Cost:** GB times AWS's public price between the two regions, from `transfer_prices.json`. For the few pairs AWS publishes no price for, the source region's highest price is used.
- **Time:** GB at an assumed speed.
- **CO2:** GB times the network energy per GB, times the average forecast emissions rate over the job of the grid **where the data is**. Without a forecast there, the move's CO2 is left out and reported.

| Value | Source | Status |
|---|---|---|
| 0.06 kWh/GB for 2015, halving about every 2 years since 2000 (developed countries) | [Aslan, Mayers, Koomey and France 2018](https://doi.org/10.1111/jiec.12630) | Both figures are in the abstract. Full text not read. |
| 0.0013 kWh/GB for 2026 | Ours: `0.06 * 0.5 ** ((2026 - 2015) / 2)` | An 11-year extrapolation, **not a published figure**. We found no current measurement. It covers core and access networks, not AWS's own backbone. |
| 5 Gbps | [AWS's limit for one flow](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/ec2-instance-network-bandwidth.html) outside a cluster placement group | A limit, used as an assumed speed. Small instances are slower and parallel flows on large ones faster. |

The estimate counts one copy, one way. It leaves out copying results back, storage at the destination, and reading checkpoints after a restart. Planners count the move on every launch, and bill the machine while it starts and copies. A job without `duration` compares one hour of compute plus the whole move.

## Cost limits

- **Spot** must cost less, data move included, than running on-demand in the normal region. There is no percentage premium on top, unless you set `--max-cost-premium` or a saved preference, which then applies as well. If the normal region has no on-demand price, the on-demand rule below is used instead, with a warning.
- **On-demand** regions may cost up to 20% above the cheapest (`--max-cost-premium`). With `finish_by` this is checked once: on the ranking when on-demand was ranked, and by the deadline planner when Spot was ranked and the job falls back to on-demand.
- **Data that cannot be priced.** If the size of data in another region is unknown, or AWS publishes no price for the move, a Spot region is not counted as cheaper than on-demand. If that applies to the normal region, the percentage rule is used instead, with a warning.

The normal region is the one you pinned, else the one holding your data, else the cheapest on-demand region. It is where the job would run without CarbonSight. `plan-static` still applies only the percentage rule. If no Spot region is within the Spot limit, a run with `finish_by` goes on-demand at once under the on-demand rules; without one it stops and suggests `--no-spot`.

## Deadlines

With `finish_by`, `run` follows these rules. Handling of Spot and the deadline draws on "Can't Be Late" (Wu et al., NSDI 2024, [paper](https://www.usenix.org/system/files/nsdi24-wu-zhanghao.pdf), section 3.3), whose guarantees assume checkpoints and its own cost model; they have not been shown to hold here.

1. **Safety net.** When the spare time is less than two start-ups (cold start and data move), the job goes on-demand.
2. **On-demand only** (`--no-spot`). The greenest region and start hour that meet the deadline and the cost limit are chosen once. A later start counts only if the forecast covers the whole job.
3. **Spot.** Of the Spot regions within the cost limit whose forecast CO2 is no higher than the normal region's, the greenest is taken at once. A running Spot job is not moved.
4. **No Spot to take.** `run` asks again, refused regions included, for as long as a Spot launch would still leave time to recover from a reclaim. After that it goes on-demand.

Once on on-demand, the job stays there until it is done.

A Spot launch leaves time to recover if a reclaim just before the end can still be noticed (5 minutes), the job started and its data copied again, and the lost work redone: all of it without `--checkpoint`, otherwise an assumed 15 minutes since the last save. After a real reclaim, `run` instead reads when the newest file landed in this run's checkpoint folder and counts work up to then. No save since the machine started working means none of its work is counted. It cannot see whether your script loads the save, or whether a save made of several files was only partly uploaded. If the folder cannot be read, the 15 minutes is assumed. The 5 and 15 minutes are assumptions, not measurements. With a deadline, have your script save at least every 15 minutes: the plan does not allow for losing more.

## What is excluded

- Cooling, electrical losses and other facility overhead. CarbonSight assumes no PUE (facility power divided by IT power), because it has no measurements for any AWS facility.
- Storage services, and network equipment outside the node except for [moving the data](#moving-the-data).
- Embodied carbon from building the hardware.

## Reading the p10 to p90 range

CarbonSight samples utilization 1,000 times, reuses the samples for every region and reports the mean, 10th and 90th percentiles. **The range covers the power assumptions only.** It does not include forecast error, mapping error or anything excluded above, so two regions whose ranges do not overlap are not shown to differ.

## Which grid a region is on

`seed_registry.json` maps each AWS region to one or more WattTime grids by hand. The site coordinates behind it are hand-entered and approximate, because AWS does not publish exact sites. All mappings matched WattTime's live answer on 2026-12-27. **That checks the grid for our coordinates, not the coordinates themselves.**

`us-west-2` uses two sites, Boardman and Umatilla, because AWS's Oregon data centers are in Morrow and Umatilla counties. They are on different grids, and the equal split between them is an assumption.

Confidence is `0.35 × source + 0.25 × geography + 0.25 × grid stability + 0.15 × recency`, each from 0 to 1. Recency is 1 up to 90 days after the oldest site verification, 0.5 up to 365 days, otherwise 0. `carbonsight mappings validate` compares stored grids with WattTime's answer for each site.

## Prices

The cost is the hourly public list price of the whole instance, times nodes and hours. It leaves out private discounts, Savings Plans, credits and storage, and adds [moving the data](#moving-the-data). The instance is the smallest one with the requested GPU count that meets the CPU and memory request.

- **Live**, when boto3 finds credentials: AWS's on-demand prices and the cheapest current Spot price per region. Any API error switches every region to the packaged list, so the two are never compared with each other.
- **Packaged**, otherwise or with `--static-pricing`: a dated copy of AWS's public price list in `gpu_prices.json`. Spot is estimated as 35% of on-demand, a flat guess.

Every output names the source and date.

## Savings

The benchmark is the same job modeled as starting at once, on-demand, in the cheapest eligible region. Eligibility follows the registry, any region you pinned and the AWS checks that ran. The benchmark is saved before launch, with its price and forecast. Data transfer is not included on either side.

After the job, CarbonSight takes the run's duration and region from SkyPilot, averages **historical** MOER over that window, and multiplies by the power model's expected draw. The reported saving is benchmark minus run; positive means below the benchmark. Both sides are estimates: no energy is metered, and the benchmark never ran. Call the result estimated, never measured or offset.

Where data is missing, the total stays unavailable instead of being filled in, so cost and carbon can cover different numbers of runs.
