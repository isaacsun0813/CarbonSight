"""The network speed and energy assumed for moving a job's data between regions."""

from dataclasses import dataclass

# 0.06 kWh/GB in 2015, halving about every two years (Aslan et al. 2018,
# https://doi.org/10.1111/jiec.12630). The 2026 value is our extrapolation, not a published one.
NETWORK_KWH_PER_GB = 0.06 * 0.5 ** ((2026 - 2015) / 2)
BYTES_PER_GB = 1024**3


@dataclass(frozen=True, slots=True)
class AssumedNetwork:
    # AWS's limit for one flow outside a cluster placement group:
    # https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/ec2-instance-network-bandwidth.html
    gbps: float = 5.0
    kwh_per_gb: float = NETWORK_KWH_PER_GB

    def hours(self, gb: float) -> float:
        return gb * BYTES_PER_GB * 8 / (self.gbps * 1e9) / 3600

    def mwh(self, gb: float) -> float:
        return gb * self.kwh_per_gb / 1000

    @property
    def label(self) -> str:
        return (
            f"at an assumed {self.gbps:g} Gbps and {self.kwh_per_gb:.2g} kWh/GB "
            "(our extrapolation of a 2015 figure to 2026)"
        )
