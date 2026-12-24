"""How to fill the part of a job that runs past the forecast."""

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Protocol


class LongJobRule(Protocol):
    def reference_window(
        self, forecast_start: datetime, forecast_end: datetime
    ) -> tuple[datetime, datetime]: ...


@dataclass(frozen=True, slots=True)
class LastDayExtrapolation:
    """Stand in for later hours with the forecast's final day, which spans a full daily cycle."""

    hours: float = 24.0

    def reference_window(
        self, forecast_start: datetime, forecast_end: datetime
    ) -> tuple[datetime, datetime]:
        return max(forecast_start, forecast_end - timedelta(hours=self.hours)), forecast_end
