"""The packaged price file, its generator, the price table and the live fallback."""

import importlib.util
import json
import random
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import yaml
from carbonsight_cli.commands import advise, history, job_setup, plan_static
from carbonsight_cli.main import app
from carbonsight_core.cloud.aws.gpu_catalog import (
    GPU_PRICE_FILE,
    aws_instance_for_job,
    aws_job_estimate_unavailable,
    aws_job_quota_vcpus,
    require_aws_shape,
)
from carbonsight_core.cloud.aws.live_prices import load_live_prices, resolve_prices
from carbonsight_core.cloud.aws.prices import PriceTable, packaged_prices
from carbonsight_core.cloud.aws.quota import _ON_DEMAND_QUOTA_CODES, _SPOT_QUOTA_CODES
from carbonsight_core.config import Config
from carbonsight_core.estimator.carbon_model import JobCarbonEstimator
from carbonsight_core.estimator.power_model import gpu_power_limit_w
from carbonsight_core.mapping.registry import CloudRegionEntry, Registry
from carbonsight_core.models import JobSpec
from carbonsight_core.region_ranking import AwsRegionRankingService
from conftest import flat_forecast
from typer.testing import CliRunner

ROOT = Path(__file__).resolve().parents[2]


def _table(spot=None, **prices: float) -> PriceTable:
    return PriceTable(
        "test list", datetime(2026, 1, 2, tzinfo=UTC),
        {("g4dn.xlarge", region.replace("_", "-")): usd for region, usd in prices.items()},
        spot=spot,
    )


def test_packaged_gpus_have_power_quota_prices_and_known_regions() -> None:
    registry = Registry()
    registry.load_json(ROOT / "packages/core/carbonsight_core/mapping/seed_registry.json")
    regions = {entry.region_code for entry in registry.all_regions() if entry.provider == "aws"}
    for name, row in GPU_PRICE_FILE["instances"].items():
        assert gpu_power_limit_w(JobSpec(gpu_type=row["gpu"])) > 0, name
        assert row["gpu"] in _ON_DEMAND_QUOTA_CODES and row["gpu"] in _SPOT_QUOTA_CODES, name
        assert set(row["usd_per_hour"]) <= regions, name
        assert all(usd > 0 for usd in row["usd_per_hour"].values()), name


_COLUMNS = (
    "TermType", "Operating System", "Tenancy", "CapacityStatus", "Pre Installed S/W",
    "MarketOption", "Location Type", "Unit", "Instance Type", "GPU", "vCPU", "Memory",
    "PricePerUnit",
)


def _csv(*overrides: dict) -> list[str]:
    base = dict(zip(_COLUMNS, (
        "OnDemand", "Linux", "Shared", "Used", "NA", "OnDemand", "AWS Region", "Hrs",
        "g4dn.xlarge", "1", "4", "16 GiB", "0.5260000000",
    )))
    preamble = ['"FormatVersion","v1.0"', '"Disclaimer","x"',
                '"Publication Date","2026-01-02T00:00:00Z"', '"Version","1"', '"OfferCode","AmazonEC2"']
    rows = [_COLUMNS, *({**base, **override}.values() for override in overrides)]
    return preamble + [",".join(f'"{value}"' for value in row) for row in rows]


def _script():
    spec = importlib.util.spec_from_file_location("refresh", ROOT / "scripts/refresh_aws_prices.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_price_list_parser_keeps_only_on_demand_linux_gpu_rows() -> None:
    published, instances = _script().parse_price_list(_csv(
        {},
        {"MarketOption": "CapacityBlock", "PricePerUnit": "0.0000000000"},
        {"PricePerUnit": "0.0000000000", "Instance Type": "g5.xlarge"},
        {"Operating System": "Windows", "PricePerUnit": "9"},
        {"Tenancy": "Dedicated", "PricePerUnit": "9"},
        {"Instance Type": "g4ad.xlarge"},
        {"Instance Type": "p4d.24xlarge", "GPU": "8", "vCPU": "96", "Memory": "1,152 GiB"},
    ))
    assert published == "2026-01-02T00:00:00Z"
    assert set(instances) == {"g4dn.xlarge", "p4d.24xlarge"}
    assert instances["g4dn.xlarge"]["price"] == 0.526
    assert instances["p4d.24xlarge"]["memory_gib"] == 1152


def test_price_file_is_refused_when_a_family_or_region_is_missing() -> None:
    script = _script()
    with pytest.raises(ValueError, match="families missing"):
        script.build_price_file([("us-east-1", _csv({}))])
    with pytest.raises(ValueError, match="no GPU prices for us-east-1"):
        script.build_price_file([("us-east-1", _csv())])


def test_price_table_uses_the_job_instance_nodes_and_spot_source() -> None:
    job = JobSpec(gpu_type="T4", num_nodes=2)
    table = _table(us_east_1=1.0)
    assert table.hourly_usd(job, "us-east-1", use_spot=False) == 2.0
    assert table.hourly_usd(job, "us-east-1", use_spot=True) == pytest.approx(0.7)
    assert table.hourly_usd(job, "eu-west-1", use_spot=False) is None
    assert table.regions_for(job) == {"us-east-1"}
    assert table.label(use_spot=False) == "test list, 2026-01-02"
    assert "estimated at 35%" in table.label(use_spot=True)
    live = _table(spot={("g4dn.xlarge", "us-east-1"): 0.25}, us_east_1=1.0)
    assert live.hourly_usd(job, "us-east-1", use_spot=True) == 0.5
    assert live.label(use_spot=True) == "test list, 2026-01-02"


@pytest.mark.parametrize(("job", "instance", "vcpus"), [
    (JobSpec(gpu_type="T4"), "g4dn.xlarge", 4),
    (JobSpec(gpu_type="T4", gpu_count=0.5), "g4dn.xlarge", 4),
    (JobSpec(gpu_type="T4", cpu_count=8), "g4dn.2xlarge", 8),
    (JobSpec(gpu_type="H100"), "p5.4xlarge", 16),
    (JobSpec(gpu_type="A100", gpu_count=8), "p4d.24xlarge", 96),
])
def test_job_maps_to_the_smallest_instance_sold(job, instance, vcpus) -> None:
    require_aws_shape(job)
    assert aws_instance_for_job(job).instance_type == instance
    assert aws_job_quota_vcpus(job) == vcpus
    assert (aws_job_estimate_unavailable(job) is None) == (job.gpu_count >= 1)


@pytest.mark.parametrize(("job", "message"), [
    (JobSpec(gpu_type="A100"), r"does not sell A100:1. Nearest: A100:8 \(p4d.24xlarge\)"),
    (JobSpec(gpu_type="V100", gpu_power_limit_w=300), "Supported GPUs: A100"),
    (JobSpec(gpu_type="T4", cpu_count=1000), "No T4:1 instance matches"),
])
def test_shapes_aws_does_not_sell_are_rejected(job, message) -> None:
    with pytest.raises(ValueError, match=message):
        require_aws_shape(job)


@pytest.mark.parametrize("accelerators", [None, ""])
def test_missing_accelerators_no_longer_mean_a100(accelerators) -> None:
    with pytest.raises(ValueError):
        job_setup.parse_sky_accelerators(accelerators)


def test_cpu_only_jobs_need_no_gpu_instance() -> None:
    require_aws_shape(JobSpec(gpu_type="CPU", gpu_count=0))


@pytest.mark.parametrize("command", ["advise", "run", "train"])
def test_cli_rejects_a_single_a100_before_any_watttime_call(tmp_path, monkeypatch, command) -> None:
    monkeypatch.setattr(job_setup.Config, "from_env", lambda: pytest.fail("loaded config"))
    path = tmp_path / ("train.py" if command == "train" else "job.yaml")
    path.write_text("resources:\n  accelerators: A100:1\n")
    args = [command, str(path)] if command != "advise" else [command, "--yaml", str(path)]
    if command == "train":
        args += ["--accelerators", "A100:1"]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 1, result.output
    assert "A100:8 (p4d.24xlarge)" in result.output


def test_api_rejects_a_single_a100() -> None:
    from carbonsight_api.main import app as api
    from fastapi.testclient import TestClient

    response = TestClient(api).post("/v1/recommendations", json={"gpu_type": "A100"})
    assert response.status_code == 422
    assert "A100:8" in response.json()["detail"]


def test_ranking_skips_unpriced_regions_and_labels_its_prices() -> None:
    registry = Registry()
    registry._regions = {
        ("aws", code): CloudRegionEntry(
            provider="aws", region_code=code, display_name=code, wt_regions=[("GRID", 1.0)],
        )
        for code in ("us-east-1", "eu-west-1")
    }
    watt_time = MagicMock()
    watt_time.get_forecast.return_value = flat_forecast(100)
    service = AwsRegionRankingService(registry, watt_time, prices=_table(us_east_1=1.0))

    result = service.collect_estimates(JobSpec(gpu_type="T4"))
    assert [row.cloud_region for row in result] == ["us-east-1"]
    assert "cost:test list, 2026-01-02" in result[0].notes

    ranking = service.rank(JobSpec(gpu_type="T4"), job_setup.RankingRequest())
    assert ranking.price_source == "test list, 2026-01-02"
    [skipped] = ranking.excluded
    assert (skipped.region, skipped.rule) == ("eu-west-1", "preflight")
    assert skipped.reason == "no AWS price for g4dn.xlarge in eu-west-1"


def _providers(*, quotes=None, credentials=True, spot=None):
    on_demand = MagicMock()
    on_demand.has_credentials.return_value = credentials
    on_demand.on_demand_prices.return_value = quotes or {}
    spot_provider = MagicMock()
    spot_provider.spot_price.side_effect = lambda instance, region: (spot or {}).get(region)
    enabled = MagicMock()
    enabled.enabled_region_codes.return_value = None
    return {
        "on_demand_provider": on_demand, "spot_provider": spot_provider,
        "enabled_regions_provider": enabled,
    }


REGIONS = ["us-east-1", "eu-west-1"]


def _resolve(providers, *, use_spot=False):
    return resolve_prices(
        Config(), JobSpec(gpu_type="T4"), REGIONS, use_spot=use_spot, **providers,
    )


def test_live_prices_leave_out_unquoted_and_disabled_regions() -> None:
    providers = _providers(quotes={"us-east-1": 1.0, "eu-west-1": 2.0}, spot={"us-east-1": 0.4})
    table, warning = _resolve(providers, use_spot=True)
    assert warning is None and table.source == "AWS live"
    assert table.hourly_usd(JobSpec(gpu_type="T4"), "eu-west-1", use_spot=True) is None
    assert table.label(use_spot=True) == f"AWS live, {table.as_of:%Y-%m-%d %H:%M} UTC"
    assert table.hourly_usd(JobSpec(gpu_type="T4"), "us-east-1", use_spot=True) == 0.4

    providers["enabled_regions_provider"].enabled_region_codes.return_value = {"eu-west-1"}
    table, _ = _resolve(providers)
    assert dict(table.on_demand) == {("g4dn.xlarge", "eu-west-1"): 2.0}


def test_one_api_error_falls_back_for_every_region() -> None:
    providers = _providers(quotes={"us-east-1": 1.0, "eu-west-1": 2.0})
    providers["spot_provider"].spot_price.side_effect = [0.4, RuntimeError("AccessDenied")]
    table, warning = _resolve(providers, use_spot=True)
    assert table is packaged_prices()
    assert "AccessDenied" in warning and "AWS public price list" in warning


def test_no_quotes_falls_back_with_a_warning_and_no_credentials_without_one() -> None:
    table, warning = _resolve(_providers())
    assert table is packaged_prices() and "no live price for g4dn.xlarge" in warning
    assert _resolve(_providers(credentials=False)) == (packaged_prices(), None)


def test_live_pricing_off_asks_aws_nothing() -> None:
    providers = _providers()
    table, warning = load_live_prices(
        Config(live_aws_pricing=False), ["g4dn.xlarge"], REGIONS, use_spot=True, **providers,
    )
    assert table is packaged_prices() and warning is None
    providers["on_demand_provider"].has_credentials.assert_not_called()


def test_live_prices_cover_every_instance_type_asked_for() -> None:
    providers = _providers(quotes={"us-east-1": 1.0})
    table, _ = load_live_prices(
        Config(), ["g4dn.xlarge", "g5.xlarge"], REGIONS, use_spot=False, **providers,
    )
    assert set(table.on_demand) == {("g4dn.xlarge", "us-east-1"), ("g5.xlarge", "us-east-1")}


def _registry(*regions: str, wt_regions=(("GRID", 1.0),)) -> Registry:
    registry = Registry()
    registry._regions = {
        ("aws", code): CloudRegionEntry(
            provider="aws", region_code=code, display_name=code, wt_regions=list(wt_regions),
        )
        for code in regions
    }
    return registry


def test_baseline_keeps_a_cheaper_region_that_has_no_spot_quote() -> None:
    providers = _providers(quotes={"us-east-1": 1.0, "eu-west-1": 2.0}, spot={"eu-west-1": 0.5})
    table, _ = _resolve(providers, use_spot=True)
    watt_time = MagicMock()
    watt_time.get_forecast.return_value = flat_forecast(100)
    service = AwsRegionRankingService(_registry(*REGIONS), watt_time, prices=table)

    baseline = service.immediate_on_demand_baseline(JobSpec(gpu_type="T4"), datetime.now(UTC))
    assert (baseline.region, baseline.hourly_usd) == ("us-east-1", 1.0)


@pytest.mark.parametrize(("resources", "reason"), [
    ({"instance_type": "p3.2xlarge"}, "pinned instance are unavailable"),
    ({"cpus": 4}, "CPU-only instance pricing"),
])
def test_advise_never_prices_an_unmodeled_job_at_zero(tmp_path, monkeypatch, resources, reason):
    watt_time = MagicMock()
    watt_time.get_forecast.return_value = flat_forecast(100)
    monkeypatch.setattr(advise, "WattTimeClient", lambda config: watt_time)
    monkeypatch.setattr(advise, "load_registry", lambda path: _registry(*REGIONS))
    monkeypatch.setenv("WATTTIME_USERNAME", "stub")
    monkeypatch.setenv("WATTTIME_PASSWORD", "stub")
    path = tmp_path / "job.yaml"
    path.write_text(yaml.safe_dump({"resources": resources, "duration": "10h"}))
    args = ["advise", "--yaml", str(path), "--static-pricing"]

    table = CliRunner().invoke(app, args)
    assert table.exit_code == 0, table.output
    assert "$" not in table.stdout and "unknown" in table.stdout
    assert reason in table.stderr and "cost ceiling was not applied" in table.stderr

    result = CliRunner().invoke(app, [*args, "--json"])
    payload = json.loads(result.stdout)
    assert payload["price_source"] is None and "AWS" not in table.stdout
    rows = payload["regions"]
    assert len(rows) == 2
    for row in rows:
        assert row["expected_cost_usd"] is None and reason in row["cost_missing_reason"]
        assert row["expected_co2_kg_mean"] > 0


def test_cost_and_carbon_both_cover_every_node() -> None:
    watt_time = MagicMock()
    estimator = JobCarbonEstimator(watt_time)
    one, two = (
        estimator.estimate_region(
            JobSpec(gpu_type="T4", gpu_utilization=0.5, num_nodes=nodes), "aws", "us-east-1",
            [("GRID", 1.0)], 1.0, moer_override=400.0, rng=random.Random(1),
        )
        for nodes in (1, 2)
    )
    assert two.expected_cost_usd == pytest.approx(2 * one.expected_cost_usd)
    assert two.expected_co2_kg_mean == pytest.approx(2 * one.expected_co2_kg_mean)


def test_an_extra_resource_constraint_keeps_the_cost_ceiling() -> None:
    registry = _registry("us-east-1", wt_regions=(("DIRTY", 1.0),))
    registry._regions |= _registry("eu-west-1", wt_regions=(("CLEAN", 1.0),))._regions
    watt_time = MagicMock()
    watt_time.get_forecast.side_effect = lambda grid, **kwargs: flat_forecast(
        100 if grid == "CLEAN" else 900,
    )
    prices = PriceTable("test list", datetime(2026, 1, 2, tzinfo=UTC), {
        ("p4d.24xlarge", "us-east-1"): 1.0, ("p4d.24xlarge", "eu-west-1"): 2.0,
    })
    service = AwsRegionRankingService(registry, watt_time, prices=prices)
    job = JobSpec(gpu_type="A100", gpu_count=8, constraints={"ports": 8080})

    ranking = service.rank(job, job_setup.RankingRequest(max_cost_premium=0.0))
    assert [row.cloud_region for row in ranking.regions] == ["us-east-1"]
    assert ranking.price_source == "test list, 2026-01-02"


@pytest.mark.parametrize("resources", [{"instance_type": "p3.2xlarge"}, {"cpus": 4}])
def test_plan_static_refuses_a_job_it_cannot_price(tmp_path, monkeypatch, resources):
    monkeypatch.setattr(plan_static, "load_prices", lambda *a, **k: pytest.fail("priced it"))
    monkeypatch.setenv("WATTTIME_USERNAME", "stub")
    monkeypatch.setenv("WATTTIME_PASSWORD", "stub")
    path = tmp_path / "job.yaml"
    path.write_text(yaml.safe_dump({"resources": resources, "duration": "1h"}))

    result = CliRunner().invoke(app, [
        "plan-static", "--yaml", str(path), "--finish-by", "2099-01-01T00:00:00Z",
    ])
    assert result.exit_code == 1, result.output
    assert "unavailable" in result.stderr and "$" not in result.output


@pytest.mark.parametrize(("spec", "shape"), [
    ('{"num_nodes": 2}', "T4 × 1 × 2 nodes"), ("{}", "T4 × 1"), (None, "T4 × 1"),
])
def test_history_shows_how_many_nodes_the_totals_cover(spec, shape):
    run = SimpleNamespace(gpu_type="T4", gpu_count=1, job_spec_json=spec)
    assert history.gpu_shape(run) == shape
