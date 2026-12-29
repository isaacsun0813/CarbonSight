"""AWS's public price per GB for sending data from one region to another."""

import json
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cache
from pathlib import Path


@dataclass(frozen=True, slots=True)
class TransferPrices:
    """USD per GB, keyed by source region and then destination region."""

    as_of: str
    usd_per_gb: Mapping[str, Mapping[str, float]]

    def usd(self, from_region: str, to_region: str) -> float | None:
        """USD per GB, or None for a source region that is not in the list."""
        prices = self.usd_per_gb.get(from_region)
        if prices is None:
            return None
        # AWS publishes no price for a few pairs. The source's highest rate stops such a move
        # from looking free.
        return prices.get(to_region, max(prices.values()))


@cache
def packaged_transfer_prices() -> TransferPrices:
    document = json.loads(Path(__file__).with_name("transfer_prices.json").read_text())
    return TransferPrices(as_of=document["as_of"], usd_per_gb=document["usd_per_gb"])
