"""Unit tests for the live on-demand and spot price providers."""

import json
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from carbonsight_core.cloud.aws.ondemand_pricing import (
    OnDemandPriceProvider,
    parse_ondemand_instance_price_usd,
)
from carbonsight_core.cloud.aws.spot_pricing import SpotPriceProvider
from carbonsight_core.config import Config

_FIXTURE_PATH = Path(__file__).resolve().parents[1] / "fixtures" / "aws_get_products_p4d_us_east_1.json"
_FIXTURE_INSTANCE_HR = 32.7726


@pytest.fixture
def get_products_fixture() -> dict:
    return json.loads(_FIXTURE_PATH.read_text())


def test_parses_fixture_price_list_entry(get_products_fixture: dict) -> None:
    entry = get_products_fixture["PriceList"][0]
    assert parse_ondemand_instance_price_usd(entry) == pytest.approx(_FIXTURE_INSTANCE_HR)


def _entry(region: str, usd: str, market: str = "OnDemand") -> str:
    return json.dumps({
        "product": {"attributes": {"regionCode": region, "marketoption": market}},
        "terms": {"OnDemand": {"t": {"priceDimensions": {"d": {"pricePerUnit": {"USD": usd}}}}}},
    })


@patch("carbonsight_core.cloud.aws.base.boto3")
def test_on_demand_prices_skip_zero_and_capacity_block_rows(mock_boto3: MagicMock) -> None:
    client = mock_boto3.Session.return_value.client.return_value
    client.get_paginator.return_value.paginate.return_value = [
        {"PriceList": [_entry("us-east-1", "0.0000000000", "CapacityBlock"),
                       _entry("us-east-1", "0.0000000000")]},
        {"PriceList": [_entry("us-east-1", "3.5"), _entry("eu-west-1", "4.0"),
                       _entry("eu-west-1", "1.0", "CapacityBlock")]},
    ]
    prices = OnDemandPriceProvider(Config()).on_demand_prices("p5.4xlarge")
    assert prices == {"us-east-1": 3.5, "eu-west-1": 4.0}


@patch("carbonsight_core.cloud.aws.base.boto3")
def test_spot_price_is_the_cheapest_current_zone(mock_boto3: MagicMock) -> None:
    ec2 = mock_boto3.Session.return_value.client.return_value
    ec2.describe_spot_price_history.return_value = {
        "SpotPriceHistory": [{"SpotPrice": "4.00"}, {"SpotPrice": "3.20"}],
    }
    before = datetime.now(UTC)
    assert SpotPriceProvider(Config()).spot_price("p4d.24xlarge", "us-east-1") == 3.20
    assert ec2.describe_spot_price_history.call_args.kwargs["StartTime"] >= before
