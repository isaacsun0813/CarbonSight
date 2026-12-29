"""Which region and hour an on-demand run starts in."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from carbonsight_core.planning.types import PlanCandidate


class GreenestStart:
    """The lowest CO2, then the earliest, then the cheapest.

    A later start counts only if the forecast covers its whole window.
    """

    def choose(self, options: Sequence[PlanCandidate], now_utc: datetime) -> PlanCandidate | None:
        usable = [o for o in options if o.start_utc <= now_utc or o.carbon_complete]
        # Rounded so that float noise in a flat forecast does not delay the start.
        return min(
            usable, key=lambda o: (round(o.carbon_kg, 6), o.start_utc, o.cost_usd), default=None,
        )
