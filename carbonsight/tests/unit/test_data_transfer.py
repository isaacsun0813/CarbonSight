"""Moving a job's data: the estimate, the ranking, the price file and what the CLI says."""

import json
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest
import yaml
from carbonsight_cli.commands import job_setup
from carbonsight_cli.commands.job_setup import load_registry
from carbonsight_cli.main import app
from carbonsight_core.cloud.aws.s3_data import FolderSize
from carbonsight_core.cloud.aws.transfer_prices import TransferPrices, packaged_transfer_prices
from carbonsight_core.data_transfer import TransferEstimator
from carbonsight_core.estimator.carbon_model import JobCarbonEstimator
from carbonsight_core.heuristics.base import RankingRequest
from carbonsight_core.heuristics.data_transfer import NETWORK_KWH_PER_GB, AssumedNetwork
from carbonsight_core.mapping.registry import DEFAULT_REGISTRY_PATH
from carbonsight_core.models import DataSource, JobSpec
from carbonsight_core.region_ranking import AwsRegionRankingService
from carbonsight_core.watttime import WattTimeError
from conftest import flat_forecast, grid_registry
from typer.testing import CliRunner

from scripts.refresh_aws_prices import build_transfer_file

GRIDS = {"us-east-1": "DIRTY", "eu-north-1": "CLEAN", "us-west-2": "NONE"}
MOER = {"DIRTY": 900.0, "CLEAN": 100.0}


def _forecast(grid, **kwargs):
    if grid not in MOER:
        raise WattTimeError("no forecast")
    return flat_forecast(MOER[grid])


def _watt_time():
    return SimpleNamespace(get_forecast=_forecast)


def _job(*sources: tuple[str, float | None], **fields) -> JobSpec:
    return JobSpec(
        gpu_type="T4", data=tuple(DataSource(region=r, size_gb=gb) for r, gb in sources), **fields,
    )


def _move(job: JobSpec, to: str):
    prices = TransferPrices("", {r: {other: 0.02 for other in GRIDS} for r in GRIDS})
    transfers = TransferEstimator(
        grid_registry(GRIDS), JobCarbonEstimator(_watt_time()), prices=prices,
    )
    return transfers.for_job(job, datetime.now(UTC)).to(to)


def test_the_network_constant_is_the_extrapolated_figure():
    assert NETWORK_KWH_PER_GB == pytest.approx(0.0013, rel=0.05)


def test_data_already_there_costs_nothing():
    move = _move(_job(("us-east-1", 100.0)), "us-east-1")
    assert (move.cost_usd, move.hours, move.co2_kg) == (0.0, 0.0, 0.0)


def test_sources_add_up_and_use_the_grid_where_the_data_starts():
    network = AssumedNetwork()
    move = _move(_job(("us-east-1", 100.0), ("eu-north-1", 50.0), ("us-east-1", None)), "us-west-2")
    assert move.cost_usd == pytest.approx(150 * 0.02)
    assert move.hours == pytest.approx(network.hours(150))
    assert move.co2_kg == pytest.approx(
        (900 * network.mwh(100) + 100 * network.mwh(50)) * 0.45359237
    )


def test_unknown_size_is_not_zero():
    assert _move(_job(("us-east-1", None)), "eu-north-1") is None


def test_no_forecast_where_the_data_is_keeps_cost_and_time():
    move = _move(_job(("us-west-2", 100.0)), "us-east-1")
    assert move.co2_kg is None
    assert move.cost_usd > 0 and move.hours > 0


def test_a_pair_without_a_published_price_takes_the_sources_highest():
    prices = TransferPrices("", {"a": {"b": 0.02, "c": 0.14}})
    assert prices.usd("a", "d") == 0.14
    assert prices.usd("z", "b") is None


def test_every_pair_of_mapped_regions_has_a_packaged_price():
    prices = packaged_transfer_prices().usd_per_gb
    regions = [entry.region_code for entry in load_registry(DEFAULT_REGISTRY_PATH).all_regions()]
    assert [(a, b) for a in regions for b in regions if a != b and b not in prices[a]] == []


@pytest.mark.parametrize(("gb", "regions"), [(0.001, ["eu-north-1", "us-east-1"]), (10_000, ["us-east-1"])])
def test_the_cost_rule_drops_a_move_that_costs_too_much(gb, regions):
    service = AwsRegionRankingService(grid_registry(GRIDS), _watt_time())
    ranking = service.rank(_job(("us-east-1", gb)), RankingRequest())
    assert [row.cloud_region for row in ranking.regions] == regions


def test_a_ranked_row_includes_the_move():
    service = AwsRegionRankingService(grid_registry(GRIDS), _watt_time())
    request = RankingRequest(max_cost_premium=1000)
    plain = {r.cloud_region: r for r in service.rank(_job(), request).regions}
    moved = {r.cloud_region: r for r in service.rank(_job(("us-east-1", 100.0)), request).regions}
    row, before = moved["eu-north-1"], plain["eu-north-1"]
    assert before.transfer_cost_usd is None
    assert row.expected_cost_usd == pytest.approx(before.expected_cost_usd + row.transfer_cost_usd)
    assert row.expected_co2_kg_mean > row.transfer_co2_kg > 0


def _price_rows(*rows: tuple[str, str, str, str]) -> list[str]:
    header = (
        "TermType,Transfer Type,Unit,From Location Type,To Location Type,Cross-Region DT Type,"
        "From Region Code,To Region Code,PricePerUnit"
    )
    preamble = ["FormatVersion,v1.0", "Disclaimer,x", "Publication Date,2026-12-16", "Version,1", "OfferCode,x"]
    return preamble + [header] + [
        f"OnDemand,InterRegion Outbound,GB,AWS Region,AWS Region,{kind},{source},{to},{price}"
        for source, to, price, kind in rows
    ]


def test_the_price_file_ignores_multipath_rows():
    lines = _price_rows(("a", "b", "0.02", ""), ("b", "a", "0.02", ""), ("a", "b", "0.09", "Multipath"))
    assert build_transfer_file(lines, ["a", "b"])["usd_per_gb"] == {"a": {"b": 0.02}, "b": {"a": 0.02}}


@pytest.mark.parametrize(("rows", "message"), [
    ([("a", "b", "0.02", ""), ("a", "b", "0.03", "")], "conflicting"),
    ([("a", "b", "0.02", "")], "no transfer price for: b to a"),
])
def test_the_price_file_is_not_written_with_bad_rows(rows, message):
    with pytest.raises(ValueError, match=message):
        build_transfer_file(_price_rows(*rows), ["a", "b"])


@pytest.fixture
def advise(monkeypatch, tmp_path):
    """Run ``advise`` on a task, with fake grids and a fake S3."""
    monkeypatch.setenv("WATTTIME_USERNAME", "u")
    monkeypatch.setenv("WATTTIME_PASSWORD", "p")
    monkeypatch.setattr(job_setup, "WattTimeClient", lambda config: _watt_time())
    monkeypatch.setattr(job_setup, "load_registry", lambda path: grid_registry(GRIDS))
    monkeypatch.setattr("carbonsight_cli.commands.advise.load_registry", lambda path: grid_registry(GRIDS))

    def run(extra: dict, *, reader=None, args=()):
        def no_reader(config):
            raise AssertionError("S3 was read")

        monkeypatch.setattr(job_setup, "S3DataReader", (lambda config: reader) if reader else no_reader)
        path = tmp_path / "job.yaml"
        path.write_text(yaml.safe_dump({"resources": {"accelerators": "T4:1"}, "duration": "4h", **extra}))
        return CliRunner().invoke(app, ["advise", "--yaml", str(path), *args], env={"COLUMNS": "200"})

    return run


def test_the_declared_data_is_used_without_reading_s3(advise):
    result = advise(
        {"run": "python t.py s3://ignored/x", "carbonsight": {"data": {"region": "us-east-1", "size_gb": 512}}},
        args=["--json"],
    )
    assert result.exit_code == 0, result.output
    assert "Data: 512 GB in us-east-1 (carbonsight.data)" in result.stderr
    assert json.loads(result.stdout)["regions"][0]["transfer_hours"] is not None


@pytest.mark.parametrize("data", [
    {"region": "us-east-1"}, {"region": "mars-1", "size_gb": 1}, {"region": "us-east-1", "size_gb": -1}, 5,
])
def test_a_bad_declaration_is_refused(advise, data):
    result = advise({"carbonsight": {"data": data}})
    assert result.exit_code == 1
    assert "Error: carbonsight.data" in result.stderr


def test_found_data_is_shown_with_its_column(advise):
    reader = SimpleNamespace(
        bucket_region=lambda bucket: "us-east-1",
        size_gb=lambda bucket, prefix, region: FolderSize(512.0, partial=True),
    )
    result = advise({"run": "python t.py s3://b/train"}, reader=reader)
    assert "Data: at least 512 GB in us-east-1 (s3://b/train)" in result.stderr
    assert "Data move (USD)" in result.stdout


@pytest.mark.parametrize(("region", "message"), [
    (None, "Could not find the region of s3://b/train"),
    ("us-east-1", "The size of s3://b/train in us-east-1 is unknown"),
])
def test_what_cannot_be_read_is_said(advise, region, message):
    reader = SimpleNamespace(
        bucket_region=lambda bucket: region, size_gb=lambda bucket, prefix, region: None,
    )
    result = advise({"run": "python t.py s3://b/train"}, reader=reader)
    assert result.exit_code == 0, result.output
    assert message in result.stderr


def test_a_source_without_a_price_is_not_said_to_be_counted(advise):
    reader = SimpleNamespace(
        bucket_region=lambda bucket: "cn-north-1",
        size_gb=lambda bucket, prefix, region: FolderSize(5000.0, partial=False),
    )
    result = advise({"run": "python t.py s3://b/train"}, reader=reader)
    assert "No transfer price from cn-north-1" in result.stderr
    assert "Data:" not in result.stderr


def test_a_tiny_dataset_is_not_shown_as_zero(advise):
    result = advise({"carbonsight": {"data": {"region": "us-east-1", "size_gb": 0.0001}}})
    assert "Data: 0.0001 GB in us-east-1" in result.stderr


def test_a_job_file_without_s3_paths_says_so(advise):
    result = advise({"run": "python t.py"})
    assert "Data transfer is not included: no s3:// path found" in result.stderr
    assert "Data move" not in result.stdout
