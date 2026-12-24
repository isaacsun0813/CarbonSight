"""Live EC2 spot pricing via describe_spot_price_history."""

from datetime import UTC, datetime

from carbonsight_core.cloud.aws.base import BaseAWSProvider


class SpotPriceProvider(BaseAWSProvider):
    """Fetch current spot instance prices; cache per (region, instance_type)."""

    def spot_price(self, instance_type: str, region: str) -> float | None:
        """
        Return the cheapest current Spot USD/hour across the region's zones, or None.

        Optimistic: you cannot choose which zone you land in. API errors propagate.
        """
        cache_key = (region, instance_type)
        cached = self._get_cached(cache_key)
        if cached is not None:
            return cached

        response = self._client("ec2", region).describe_spot_price_history(
            InstanceTypes=[instance_type],
            ProductDescriptions=["Linux/UNIX"],
            # A start time of now returns only the price in effect in each zone.
            StartTime=datetime.now(UTC),
        )
        history = response.get("SpotPriceHistory", [])
        if not history:
            return None
        return self._set_cached(cache_key, min(float(entry["SpotPrice"]) for entry in history))
