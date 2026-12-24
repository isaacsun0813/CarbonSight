"""Cloud provider Protocol interfaces (structural typing for future multi-cloud)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass
class AvailabilityResult:
    """Result of an instance-type offering check for one region."""

    region: str
    available: bool
    instance_type: str
    reason: str = ""


class AvailabilityProvider(Protocol):
    def check_instance_offering(self, region: str, instance_type: str) -> AvailabilityResult: ...
