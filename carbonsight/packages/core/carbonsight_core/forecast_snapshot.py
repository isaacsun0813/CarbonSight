"""Forecasts held in memory, so that serving a ranking never calls WattTime."""

import time
from collections.abc import Callable, Collection
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from math import isfinite
from typing import Any

from carbonsight_core.estimator.carbon_model import (
    MAX_MOER_GAP_SECONDS,
    sample_period,
    time_weighted_moer,
)
from carbonsight_core.watttime import (
    MAX_FORECAST_HOURS,
    ForecastSource,
    WattTimeAuthError,
    WattTimeError,
    assert_moer_units,
)

MAX_FORECAST_AGE = timedelta(hours=1)
_CLOCK_SKEW = timedelta(minutes=5)


@dataclass(frozen=True, slots=True)
class SnapshotStatus:
    current: int
    total: int
    oldest_issued: datetime | None
    """The oldest forecast held, current or not."""


@dataclass(frozen=True, slots=True)
class _Held:
    issued: datetime
    data: dict[str, Any]
    age_at_fetch: timedelta
    fetched: float
    """Monotonic seconds."""


def _issued_at(data: dict[str, Any], now: datetime) -> datetime:
    """When the forecast was made; ``ValueError`` if it or a sample cannot be trusted."""
    issued = datetime.fromisoformat((data.get("meta") or {}).get("generated_at") or data["generated_at"])
    # A time in the future would keep the forecast current for longer than it should be.
    if issued.tzinfo is None or issued > now + _CLOCK_SKEW:
        raise ValueError("unusable forecast issue time")
    points = data["data"]
    if not points or any(
        datetime.fromisoformat(point["point_time"]).tzinfo is None or not isfinite(float(point["value"]))
        for point in points
    ):
        raise ValueError("unusable forecast samples")
    return issued


class ForecastSnapshot:
    """The last good forecast of each grid, served until ``max_age`` after it was issued."""

    def __init__(
        self,
        grids: Collection[str],
        *,
        max_age: timedelta = MAX_FORECAST_AGE,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        self._grids = tuple(sorted(grids))
        self._max_age = max_age
        self._clock = clock
        self._monotonic = monotonic
        self._forecasts: dict[str, _Held] = {}

    def refresh(self, source: ForecastSource) -> int:
        """Fetch every grid once and return how many failed; a failed grid keeps its old forecast."""
        forecasts = dict(self._forecasts)
        failed = 0
        try:
            for grid in self._grids:
                try:
                    data = source.get_forecast(grid, horizon_hours=MAX_FORECAST_HOURS)
                    forecasts[grid] = self._accept(data, forecasts.get(grid))
                except WattTimeAuthError:
                    raise  # every other grid would be rejected too
                except Exception:  # noqa: BLE001 - one grid must not stop the rest
                    failed += 1
        finally:
            # One assignment, so a request never sees a half-updated set.
            self._forecasts = forecasts
        return failed

    def _accept(self, data: dict[str, Any], held: _Held | None) -> _Held:
        """``data`` ready to hold; an error if it must not replace ``held``."""
        assert_moer_units(data)
        now = self._clock()
        issued = _issued_at(data, now)
        age = now - issued
        if age > self._max_age or (held and issued < held.issued):
            raise ValueError("outdated forecast")
        if held and issued == held.issued:
            age = max(age, self._age(held))
        # A request at any time before this expires must find every hour it may ask for.
        time_weighted_moer(
            data["data"], now, issued + timedelta(hours=MAX_FORECAST_HOURS),
            period_seconds=sample_period(data), max_gap_seconds=MAX_MOER_GAP_SECONDS,
        )
        return _Held(issued, data, age, self._monotonic())

    def _age(self, held: _Held) -> timedelta:
        # The monotonic clock still ages a forecast if the wall clock is set back.
        elapsed = timedelta(seconds=self._monotonic() - held.fetched)
        return max(self._clock() - held.issued, held.age_at_fetch + elapsed)

    def get_forecast(self, region: str, *, horizon_hours: int = MAX_FORECAST_HOURS) -> dict[str, Any]:
        held = self._forecasts.get(region)
        if held is None or self._age(held) > self._max_age:
            raise WattTimeError(f"no current forecast for {region}")
        return held.data

    def status(self) -> SnapshotStatus:
        held = self._forecasts.values()
        return SnapshotStatus(
            current=sum(self._age(forecast) <= self._max_age for forecast in held),
            total=len(self._grids),
            oldest_issued=min((forecast.issued for forecast in held), default=None),
        )
