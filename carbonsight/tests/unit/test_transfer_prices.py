"""AWS's price for moving data between regions, and the network assumed for it."""

import json

import pytest
from carbonsight_cli.commands.job_setup import load_registry
from carbonsight_core.cloud.aws.transfer_prices import TransferPrices, packaged_transfer_prices
from carbonsight_core.heuristics.data_transfer import NETWORK_KWH_PER_GB
from carbonsight_core.mapping.registry import DEFAULT_REGISTRY_PATH

from scripts.refresh_aws_prices import build_transfer_file, transfer_json


def test_the_network_constant_is_the_extrapolated_figure():
    assert NETWORK_KWH_PER_GB == pytest.approx(0.0013, rel=0.05)


def test_a_pair_without_a_published_price_takes_the_sources_highest():
    prices = TransferPrices("", {"a": {"b": 0.02, "c": 0.14}})
    assert prices.usd("a", "d") == 0.14
    assert prices.usd("z", "b") is None


def test_every_pair_of_mapped_regions_has_a_packaged_price():
    prices = packaged_transfer_prices().usd_per_gb
    regions = [entry.region_code for entry in load_registry(DEFAULT_REGISTRY_PATH).all_regions()]
    assert [(a, b) for a in regions for b in regions if a != b and b not in prices[a]] == []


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


def test_the_price_file_text_holds_the_same_document():
    document = {"as_of": "x", "source_url": "y", "usd_per_gb": {"a": {"b": 0.02}, "b": {"a": 0.09}}}
    assert json.loads(transfer_json(document)) == document
