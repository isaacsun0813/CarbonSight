"""What moving a job's data to a region costs in money, time and carbon."""

from dataclasses import dataclass
from datetime import datetime

from carbonsight_core.cloud.aws.transfer_prices import TransferPrices, packaged_transfer_prices
from carbonsight_core.estimator.carbon_model import JobCarbonEstimator
from carbonsight_core.heuristics.data_transfer import AssumedNetwork
from carbonsight_core.mapping.registry import Registry
from carbonsight_core.models import JobSpec
from carbonsight_core.watttime import WattTimeAuthError, WattTimeClient, WattTimeError


@dataclass(frozen=True, slots=True)
class DataMove:
    """Moving all of a job's data to one region, once."""

    cost_usd: float
    hours: float
    co2_kg: float | None
    """None when there is no forecast for a grid the data starts on."""


class TransferEstimator:
    def __init__(
        self, registry: Registry, estimator: JobCarbonEstimator, *,
        network: AssumedNetwork = AssumedNetwork(), prices: TransferPrices | None = None,
    ) -> None:
        self.registry = registry
        self.estimator = estimator
        self.network = network
        self.prices = prices or packaged_transfer_prices()

    def for_job(self, job: JobSpec, start: datetime) -> "JobTransfer":
        return JobTransfer(self, job, start)


class JobTransfer:
    """One job's moves; each source grid's forecast is averaged once."""

    def __init__(self, transfers: TransferEstimator, job: JobSpec, start: datetime) -> None:
        self._transfers = transfers
        self._job = job
        self._start = start
        self._moer_by_region: dict[str, float | None] = {}

    def to(self, region: str) -> DataMove | None:
        """The move to ``region``, or None if no source has a known size and price."""
        network = self._transfers.network
        cost = hours = 0.0
        co2: float | None = 0.0
        counted = False
        for source, gb in self._job.known_data_gb.items():
            if source != region:
                usd_per_gb = self._transfers.prices.usd(source, region)
                if usd_per_gb is None:
                    continue
                cost += usd_per_gb * gb
                hours += network.hours(gb)
                # The rate where the data starts: the destination's rate would make
                # a clean destination look free.
                moer = self._moer(source)
                co2 = None if co2 is None or moer is None else (
                    co2 + WattTimeClient.moer_lb_per_mwh_to_kg_co2(moer, network.mwh(gb))
                )
            counted = True
        return DataMove(cost, hours, co2) if counted else None

    def _moer(self, region: str) -> float | None:
        if region not in self._moer_by_region:
            self._moer_by_region[region] = self._forecast_moer(region)
        return self._moer_by_region[region]

    def _forecast_moer(self, region: str) -> float | None:
        entry = self._transfers.registry.get_entry("aws", region)
        if entry is None or not entry.wt_regions:
            return None
        try:
            return self._transfers.estimator.weighted_forecast_moer_lb_per_mwh(
                entry.wt_regions, self._start, self._job.duration_hours,
            )
        except WattTimeAuthError:
            raise
        except (WattTimeError, ValueError, KeyError, IndexError, TypeError):
            return None
