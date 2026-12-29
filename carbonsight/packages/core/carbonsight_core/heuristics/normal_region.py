"""Where a job would run without any carbon-aware choice."""

from collections.abc import Callable


class NormalRegionRule:
    """The pinned region, else where the data is, else the cheapest region."""

    def choose(
        self, pinned: str | None, data_region: str | None, cheapest: Callable[[], str | None],
    ) -> tuple[str, str] | None:
        """The region and why it was picked; None when there is no candidate."""
        if pinned:
            return pinned, "pinned in your job"
        if data_region:
            return data_region, "where your data is"
        region = cheapest()
        return (region, "cheapest on-demand region") if region else None
