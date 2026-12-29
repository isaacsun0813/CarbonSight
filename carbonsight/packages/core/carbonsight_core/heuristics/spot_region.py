"""Which Spot region a deadline run takes."""

from collections.abc import Sequence


class GreenestCleanSpot:
    """The lowest forecast CO2 among regions no dirtier than the normal one."""

    def choose(
        self, options: Sequence[tuple[str, float | None]], normal_co2_kg: float | None,
    ) -> str | None:
        """``options`` are (region, CO2 kg) in preference order, which breaks ties."""
        clean = [
            (region, co2) for region, co2 in options
            if co2 is not None and (normal_co2_kg is None or co2 <= normal_co2_kg)
        ]
        return min(clean, key=lambda option: option[1])[0] if clean else None
