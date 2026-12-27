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

## What is excluded

- Cooling, electrical losses and other facility overhead. CarbonSight assumes no PUE (facility power divided by IT power), because it has no measurements for any AWS facility.
- Network equipment outside the node, storage services and data transfer.
- Embodied carbon from building the hardware.

## Reading the p10 to p90 range

CarbonSight samples utilization 1,000 times, reuses the samples for every region and reports the mean, 10th and 90th percentiles. **The range covers the power assumptions only.** It does not include forecast error, mapping error or anything excluded above, so two regions whose ranges do not overlap are not shown to differ.

## Which grid a region is on

`seed_registry.json` maps each AWS region to one or more WattTime grids by hand. The site coordinates behind it are hand-entered and approximate, because AWS does not publish exact sites. All mappings matched WattTime's live answer on 2026-12-27. **That checks the grid for our coordinates, not the coordinates themselves.**

`us-west-2` uses two sites, Boardman and Umatilla, because AWS's Oregon data centers are in Morrow and Umatilla counties. They are on different grids, and the equal split between them is an assumption.

Confidence is `0.35 × source + 0.25 × geography + 0.25 × grid stability + 0.15 × recency`, each from 0 to 1. Recency is 1 up to 90 days after the oldest site verification, 0.5 up to 365 days, otherwise 0. `carbonsight mappings validate` compares stored grids with WattTime's answer for each site.

## Prices

The cost is the hourly public list price of the whole instance, times nodes and hours. It leaves out private discounts, Savings Plans, credits, storage and transfer. The instance is the smallest one with the requested GPU count that meets the CPU and memory request.

- **Live**, when boto3 finds credentials: AWS's on-demand prices and the cheapest current Spot price per region. Any API error switches every region to the packaged list, so the two are never compared with each other.
- **Packaged**, otherwise or with `--static-pricing`: a dated copy of AWS's public price list in `gpu_prices.json`. Spot is estimated as 35% of on-demand, a flat guess.

Every output names the source and date.

## Savings

The benchmark is the same job modeled as starting at once, on-demand, in the cheapest eligible region. Eligibility follows the registry, any region you pinned and the AWS checks that ran. The benchmark is saved before launch, with its price and forecast.

After the job, CarbonSight takes the run's duration and region from SkyPilot, averages **historical** MOER over that window, and multiplies by the power model's expected draw. The reported saving is benchmark minus run; positive means below the benchmark. Both sides are estimates: no energy is metered, and the benchmark never ran. Call the result estimated, never measured or offset.

Where data is missing, the total stays unavailable instead of being filled in, so cost and carbon can cover different numbers of runs.
