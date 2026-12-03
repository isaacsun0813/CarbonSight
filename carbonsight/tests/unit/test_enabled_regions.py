"""Unit tests for EnabledRegionsProvider and ranking skip hook."""

from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from botocore.exceptions import ClientError
from carbonsight_core.cloud.aws.enabled_regions import EnabledRegionsProvider
from carbonsight_core.mapping.registry import CloudRegionEntry, Registry
from carbonsight_core.models import EstimateResult, JobSpec
from carbonsight_core.region_ranking import AwsRegionRankingService


class TestEnabledRegionsProvider:
    @patch("carbonsight_core.cloud.aws.base.boto3")
    def test_returns_enabled_region_codes(self, mock_boto3: MagicMock) -> None:
        ec2 = MagicMock()
        ec2.describe_regions.return_value = {
            "Regions": [
                {"RegionName": "us-east-1"},
                {"RegionName": "us-west-2"},
            ],
        }
        session = MagicMock()
        session.client.return_value = ec2
        mock_boto3.Session.return_value = session

        provider = EnabledRegionsProvider()
        codes = provider.enabled_region_codes()
        assert codes == frozenset({"us-east-1", "us-west-2"})
        ec2.describe_regions.assert_called_once_with(AllRegions=False)

    @patch("carbonsight_core.cloud.aws.base.boto3")
    def test_empty_regions_returns_empty_frozenset(self, mock_boto3: MagicMock) -> None:
        ec2 = MagicMock()
        ec2.describe_regions.return_value = {"Regions": []}
        session = MagicMock()
        session.client.return_value = ec2
        mock_boto3.Session.return_value = session

        provider = EnabledRegionsProvider()
        assert provider.enabled_region_codes() == frozenset()

    @patch("carbonsight_core.cloud.aws.base.boto3")
    def test_client_error_fails_open(self, mock_boto3: MagicMock) -> None:
        ec2 = MagicMock()
        ec2.describe_regions.side_effect = ClientError(
            {"Error": {"Code": "UnauthorizedOperation", "Message": "denied"}},
            "DescribeRegions",
        )
        session = MagicMock()
        session.client.return_value = ec2
        mock_boto3.Session.return_value = session

        provider = EnabledRegionsProvider()
        assert provider.enabled_region_codes() is None

    @patch("carbonsight_core.cloud.aws.base.boto3")
    def test_cache_avoids_repeat_api_calls(self, mock_boto3: MagicMock) -> None:
        ec2 = MagicMock()
        ec2.describe_regions.return_value = {
            "Regions": [{"RegionName": "us-east-1"}],
        }
        session = MagicMock()
        session.client.return_value = ec2
        mock_boto3.Session.return_value = session

        provider = EnabledRegionsProvider()
        provider.enabled_region_codes()
        provider.enabled_region_codes()
        assert ec2.describe_regions.call_count == 1


@pytest.mark.parametrize("rejected_by", ["account", "quota", "offering", "estimate"])
@patch("carbonsight_core.estimator.carbon_model.JobCarbonEstimator.estimate_region")
def test_ranking_reports_rejected_region_and_keeps_valid_region(mock_estimate, rejected_by):
    registry = Registry()
    registry._regions = {
        ("aws", code): CloudRegionEntry(
            provider="aws", region_code=code, display_name=code, wt_regions=[("GRID", 1.0)],
        )
        for code in ("us-east-1", "eu-north-1")
    }
    result = EstimateResult(
        cloud="aws", cloud_region="eu-north-1", watttime_regions=[("GRID", 1.0)],
        mapping_confidence=0.9,
    )
    mock_estimate.return_value = result
    if rejected_by == "estimate":
        mock_estimate.side_effect = [RuntimeError("forecast unavailable"), result]
    provider, quota, offering = MagicMock(), MagicMock(), MagicMock()
    provider.enabled_region_codes.return_value = frozenset(
        ["eu-north-1"] if rejected_by == "account" else ["us-east-1", "eu-north-1"]
    )
    quota.check_gpu_quota.side_effect = lambda region, *args, **kwargs: SimpleNamespace(
        allowed=not (rejected_by == "quota" and region == "us-east-1"), reason="quota exceeded",
    )
    offering.check_instance_offering.side_effect = lambda region, gpu: SimpleNamespace(
        available=not (rejected_by == "offering" and region == "us-east-1"), reason="not offered",
    )
    ranking = AwsRegionRankingService(
        registry, MagicMock(), enabled_regions_provider=provider,
        quota_checker=quota, availability_checker=offering,
    )
    skips, errors = [], []
    assert ranking.collect_estimates(
        JobSpec(gpu_type="A100"), use_spot=True,
        on_region_skip=lambda region, reason: skips.append((region, reason)),
        on_estimate_error=lambda region, err: errors.append((region, str(err))),
    ) == [result]
    reason = {
        "account": "region not enabled for this AWS account", "quota": "quota exceeded",
        "offering": "not offered", "estimate": "forecast unavailable",
    }[rejected_by]
    assert (errors if rejected_by == "estimate" else skips) == [("us-east-1", reason)]
    assert (skips if rejected_by == "estimate" else errors) == []
    provider.enabled_region_codes.assert_called_once()
    assert quota.check_gpu_quota.call_count == (1 if rejected_by == "account" else 2)
    assert offering.check_instance_offering.call_count == (1 if rejected_by in {"account", "quota"} else 2)
    assert mock_estimate.call_count == (2 if rejected_by == "estimate" else 1)
    assert quota.check_gpu_quota.call_args.kwargs["use_spot"] is True


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("mapped", [False, True])
def test_immediate_baseline_freezes_cheapest_offer_before_forecasts(reverse, mapped):
    regions = {
        "us-east-1": [("GAP", 1.0)] if mapped else [],
        "us-west-2": [("CLEAN", 1.0)],
        "eu-north-1": [("CLEAN", 1.0)],
    }
    items = list(regions.items())
    if reverse:
        items.reverse()
    registry = Registry()
    registry._regions = {
        ("aws", code): CloudRegionEntry(provider="aws", region_code=code, display_name=code, wt_regions=grids)
        for code, grids in items
    }
    forecast = MagicMock(side_effect=lambda region, **kwargs: {
        "units": "lbs_co2_per_mwh", "data_point_period_seconds": 3600,
        "meta": {"generated_at": "2026-01-01T00:00:00Z"},
        "data": [{"point_time": "2026-01-01T00:00:00Z", "value": 1}] if region == "CLEAN" else [],
    })
    svc = AwsRegionRankingService(registry, SimpleNamespace(get_forecast=forecast))
    job = JobSpec(gpu_type="T4", duration_hours=1)
    baseline = svc.immediate_on_demand_baseline(job, datetime(2026, 1, 1, tzinfo=UTC))
    assert baseline.region == "us-east-1"
    assert baseline.hourly_usd == pytest.approx(0.53)
    assert baseline.price_source == "cost:static_ondemand"
    assert baseline.co2_kg is baseline.forecast_source is None
    assert baseline.decision_utc == datetime(2026, 1, 1, tzinfo=UTC)
    assert baseline.mode == "on_demand"
    assert baseline.cost_usd == pytest.approx(.53)
    assert [call.args[0] for call in forecast.call_args_list] == (["GAP"] if mapped else [])


@pytest.mark.parametrize("forecast", [
    {"meta": {"units": "lbs_co2_per_mwh", "generated_at": "2026-01-01T00:00:01Z"},
     "data_point_period_seconds": 3600,
     "data": [{"point_time": "2026-01-01T00:00:00Z", "value": 250}]},
    None,
    {"units": "lbs_co2_per_mwh", "data": [None]},
    {"units": "lbs_co2_per_mwh", "meta": "invalid", "data": []},
    {"data": [{"units": "lbs_co2_per_mwh"}, {}]},
])
def test_invalid_baseline_forecast_preserves_price_and_region(forecast):
    registry = Registry()
    registry._regions = {("aws", "us-east-1"): CloudRegionEntry(
        provider="aws", region_code="us-east-1", display_name="US East", wt_regions=[("GRID", 1.0)],
    )}
    service = AwsRegionRankingService(registry, SimpleNamespace(get_forecast=lambda *a, **k: forecast))
    baseline = service.immediate_on_demand_baseline(
        JobSpec(gpu_type="T4", duration_hours=1), datetime(2026, 1, 1, tzinfo=UTC),
    )
    assert (baseline.region, baseline.cost_usd) == ("us-east-1", pytest.approx(0.53))
    assert baseline.forecast is baseline.forecast_source is baseline.co2_kg is None


def test_immediate_baseline_respects_pins_account_quota_and_offering():
    registry = Registry()
    registry._regions = {
        ("aws", code): CloudRegionEntry(provider="aws", region_code=code, display_name=code)
        for code in ("us-east-1", "us-east-2", "us-west-2", "eu-north-1")
    }
    enabled = SimpleNamespace(enabled_region_codes=lambda: frozenset({"us-east-2", "us-west-2", "eu-north-1"}))
    quota = MagicMock(side_effect=lambda region, count, *, gpu_type, use_spot: SimpleNamespace(
        allowed=use_spot or region != "us-east-2", reason="quota",
    ))
    offering = MagicMock(side_effect=lambda region, gpu: SimpleNamespace(
        available=region != "us-west-2", reason="offering",
    ))
    svc = AwsRegionRankingService(
        registry, object(), enabled_regions_provider=enabled,
        quota_checker=SimpleNamespace(check_gpu_quota=quota),
        availability_checker=SimpleNamespace(check_instance_offering=offering),
    )
    now = datetime(2026, 1, 1, tzinfo=UTC)
    job = JobSpec(gpu_type="T4", duration_hours=1)
    assert svc.immediate_on_demand_baseline(job, now).region == "eu-north-1"
    assert {call.args[0] for call in quota.call_args_list} == {"us-east-2", "us-west-2", "eu-north-1"}
    assert all(call.args[1] == 4 and call.kwargs == {"gpu_type": "T4", "use_spot": False}
               for call in quota.call_args_list)
    for region in ("us-east-1", "us-east-2", "us-west-2"):
        assert svc.immediate_on_demand_baseline(job, now, region_pin=region).region is None
    assert svc.immediate_on_demand_baseline(job, now, region_pin="eu-north-1").region == "eu-north-1"
    assert svc.immediate_on_demand_baseline(job.model_copy(update={"instance_type": "g4dn.2xlarge"}), now).region is None
    assert svc.immediate_on_demand_baseline(job.model_copy(update={"cpu_count": 8}), now).region is None
    assert svc.immediate_on_demand_baseline(job.model_copy(update={"gpu_type": "L4"}), now).region is None


@pytest.mark.parametrize(
    ("job", "quota_limit", "required_vcpus", "eligible", "baseline_priced"),
    [
        (JobSpec(gpu_type="V100"), 8, 8, True, True),
        (JobSpec(gpu_type="H100", gpu_count=8, instance_type="p5.48xlarge"), 100, 192, False, False),
        (JobSpec(gpu_type="V100", instance_type="p3.16xlarge", gpu_count=8), 8, 64, False, False),
        (JobSpec(gpu_type="T4", cpu_count=8), 0, 8, False, False),
        (JobSpec(gpu_type="T4", cpu_count=8), 8, 8, True, False),
    ],
)
def test_quota_checks_launch_shape_independently_of_pricing(
    job, quota_limit, required_vcpus, eligible, baseline_priced,
):
    registry = Registry()
    registry._regions = {("aws", "us-east-1"): CloudRegionEntry(
        provider="aws", region_code="us-east-1", display_name="US East", wt_regions=[("GRID", 1.0)],
    )}
    quota = MagicMock(side_effect=lambda region, vcpus, **kwargs: SimpleNamespace(
        allowed=vcpus <= quota_limit, reason="quota exhausted",
    ))
    wt = MagicMock()
    wt.get_forecast.return_value = {"data": []}
    service = AwsRegionRankingService(registry, wt, quota_checker=SimpleNamespace(check_gpu_quota=quota))

    assert bool(service.collect_estimates(job)) is eligible
    baseline = service.immediate_on_demand_baseline(job, datetime(2026, 1, 1, tzinfo=UTC))
    assert (baseline.region == "us-east-1") is baseline_priced
    assert quota.call_args_list
    assert {call.args for call in quota.call_args_list} == {("us-east-1", required_vcpus)}
