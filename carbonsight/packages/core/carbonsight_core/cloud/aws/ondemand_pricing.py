"""Live EC2 on-demand pricing via AWS Price List API (get_products)."""

import json

from carbonsight_core.cloud.aws.base import BaseAWSProvider

PRICING_API_REGION = "us-east-1"
EC2_SERVICE_CODE = "AmazonEC2"


def parse_ondemand_instance_price_usd(price_list_entry: str) -> float | None:
    """Parse hourly on-demand instance USD from one get_products PriceList JSON string."""
    try:
        product = json.loads(price_list_entry)
        on_demand = product.get("terms", {}).get("OnDemand", {})
        if not on_demand:
            return None
        first_term = next(iter(on_demand.values()))
        dimensions = first_term.get("priceDimensions", {})
        if not dimensions:
            return None
        first_dim = next(iter(dimensions.values()))
        usd = first_dim.get("pricePerUnit", {}).get("USD")
        if usd is None:
            return None
        return float(usd)
    except (json.JSONDecodeError, StopIteration, TypeError, ValueError):
        return None


def _build_get_products_filters(instance_type: str) -> list[dict[str, str]]:
    return [
        {"Type": "TERM_MATCH", "Field": "instanceType", "Value": instance_type},
        {"Type": "TERM_MATCH", "Field": "operatingSystem", "Value": "Linux"},
        {"Type": "TERM_MATCH", "Field": "tenancy", "Value": "Shared"},
        {"Type": "TERM_MATCH", "Field": "capacitystatus", "Value": "Used"},
        {"Type": "TERM_MATCH", "Field": "preInstalledSw", "Value": "NA"},
    ]


class OnDemandPriceProvider(BaseAWSProvider):
    """Fetch on-demand instance prices for every region from pricing.get_products."""

    def on_demand_prices(self, instance_type: str) -> dict[str, float]:
        """Return region code -> USD/hour. API errors propagate."""
        cached = self._get_cached(instance_type)
        if cached is not None:
            return cached

        paginator = self._client("pricing", PRICING_API_REGION).get_paginator("get_products")
        prices: dict[str, float] = {}
        for page in paginator.paginate(
            ServiceCode=EC2_SERVICE_CODE, Filters=_build_get_products_filters(instance_type),
        ):
            for entry in page.get("PriceList", []):
                attributes = json.loads(entry).get("product", {}).get("attributes", {})
                # Capacity Block rows match the same filters and are priced at $0.
                if attributes.get("marketoption") != "OnDemand":
                    continue
                price = parse_ondemand_instance_price_usd(entry)
                if price is not None and price > 0:
                    prices[attributes.get("regionCode")] = price
        return self._set_cached(instance_type, prices)
