"""How much to trust a mapping, given when its sites were last verified."""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date


@dataclass(frozen=True, slots=True)
class MappingRecency:
    """Score the oldest site verification; any unusable date scores 0."""

    fresh_days: int = 90
    stale_days: int = 365

    def score(self, verified_dates: Sequence[str | None], today: date) -> float:
        try:
            dates = [date.fromisoformat(value or "") for value in verified_dates]
        except ValueError:
            return 0.0
        if not dates or max(dates) > today:
            return 0.0
        age_days = (today - min(dates)).days
        if age_days <= self.fresh_days:
            return 1.0
        return 0.5 if age_days <= self.stale_days else 0.0
