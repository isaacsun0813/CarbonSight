"""The server's forecasts and prices, refreshed on a timer and never by a request."""

import asyncio
import logging
import time
from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, datetime, timedelta

from carbonsight_core.cloud.aws.live_prices import load_all_prices
from carbonsight_core.cloud.aws.prices import LIVE_SOURCE, PriceTable, packaged_prices
from carbonsight_core.config import Config
from carbonsight_core.forecast_snapshot import ForecastSnapshot
from carbonsight_core.mapping.registry import Registry
from carbonsight_core.watttime import (
    MAX_FORECAST_HOURS,
    WattTimeClient,
    WattTimeError,
)

FORECAST_REFRESH_SECONDS = 15 * 60
PRICE_REFRESH_SECONDS = 6 * 3600
MAX_PRICE_AGE = timedelta(hours=24)
# A forecast up to an hour old ends up to an hour early, so long jobs use one hour less of it.
SERVED_FORECAST_HOURS = MAX_FORECAST_HOURS - 1

logger = logging.getLogger(__name__)


class ServerData:
    def __init__(
        self, registry: Registry, *, clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        aws = [entry for entry in registry.all_regions() if entry.provider == "aws"]
        self.snapshot = ForecastSnapshot(
            {grid for entry in aws for grid, weight in entry.wt_regions if weight}, clock=clock,
        )
        self._regions = [entry.region_code for entry in aws]
        self._clock = clock
        self._prices = packaged_prices()

    def prices(self) -> PriceTable:
        if self._prices.source == LIVE_SOURCE and self._clock() - self._prices.as_of > MAX_PRICE_AGE:
            return packaged_prices()
        return self._prices

    def refresh_forecasts(self, watt_time: WattTimeClient | None) -> None:
        """One pass over the grids, with one log line; ``None`` means there is no WattTime login."""
        started = time.monotonic()
        failed, problem = 0, ""
        if watt_time is None:
            problem = "no WattTime login"
        else:
            try:
                # A token that cannot be had would otherwise be asked for once per grid.
                watt_time.check_login()
                failed = self.snapshot.refresh(watt_time)
            except WattTimeError as err:
                problem = type(err).__name__
        status = self.snapshot.status()
        age = "none"
        if status.oldest_issued is not None:
            age = f"{(self._clock() - status.oldest_issued).total_seconds() / 60:.0f}m"
        logger.log(
            logging.ERROR if not status.current
            else logging.WARNING if problem or failed
            else logging.INFO,
            "forecasts current=%d/%d failed=%d oldest=%s took=%.1fs %s",
            status.current, status.total, failed, age, time.monotonic() - started, problem,
        )

    def refresh_prices(self, config: Config) -> None:
        self._prices, warning = load_all_prices(config, self._regions)
        logger.log(
            logging.WARNING if warning else logging.INFO,
            "prices %s %s", self._prices.label(use_spot=False), warning or "",
        )


async def _every(seconds: float, job: Callable[[], None]) -> None:
    """Run ``job`` now and then ``seconds`` after it ends; a failed run waits like any other."""
    while True:
        try:
            await asyncio.to_thread(job)
        except Exception as err:  # noqa: BLE001 - the timer must outlive any one run
            logger.error("refresh failed: %s", type(err).__name__)
        await asyncio.sleep(seconds)


def start_refreshing(data: ServerData, config: Config) -> list[asyncio.Task]:
    watt_time = None
    if config.watttime_username and config.watttime_password:
        # The next pass is the retry, so that a struggling WattTime is not asked again at once.
        watt_time = WattTimeClient(replace(config, max_retries=0))
    return [
        asyncio.create_task(_every(FORECAST_REFRESH_SECONDS, lambda: data.refresh_forecasts(watt_time))),
        asyncio.create_task(_every(PRICE_REFRESH_SECONDS, lambda: data.refresh_prices(config))),
    ]
