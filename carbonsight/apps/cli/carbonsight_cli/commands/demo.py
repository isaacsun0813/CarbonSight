"""carbonsight demo: a ranking over made-up grid values, needing no account and no network."""

import math
import zlib
from datetime import UTC, datetime, timedelta
from typing import Any

import typer
from carbonsight_core.cloud.aws.prices import packaged_prices
from carbonsight_core.heuristics.base import RankingRequest
from carbonsight_core.models import JobSpec
from carbonsight_core.region_ranking import AwsRegionRankingService

from carbonsight_cli.commands.advise import print_ranking
from carbonsight_cli.commands.job_setup import load_registry, resolve_registry_file

SAMPLE_LABEL = "SAMPLE DATA: made-up grid values. Not real emissions."


class SampleForecasts:
    """A ``ForecastSource`` with a made-up daily curve for each grid."""

    def get_forecast(self, region: str, *, horizon_hours: int) -> dict[str, Any]:
        seed = zlib.crc32(region.encode())
        level, swing = 200 + seed % 900, 20 + seed % 150
        start = datetime.now(UTC) - timedelta(minutes=5)
        points = [start + timedelta(minutes=5 * i) for i in range(horizon_hours * 12 + 2)]
        return {"data": [
            {
                "point_time": point.isoformat(),
                "value": level + swing * math.sin(2 * math.pi * (point.hour + point.minute / 60 + seed % 24) / 24),
            }
            for point in points
        ]}


def demo() -> None:
    """Rank regions for a sample T4 job with made-up grid values (not real emissions)."""
    job = JobSpec(gpu_type="T4", gpu_count=1, duration_hours=2.0)
    request = RankingRequest()
    ranking = AwsRegionRankingService(
        load_registry(resolve_registry_file(None)), SampleForecasts(), prices=packaged_prices(),
    )
    result = ranking.rank(job, request)
    typer.echo(SAMPLE_LABEL)
    typer.echo("Sample job: T4:1 for 2 hours, on-demand.")
    print_ranking(result, job, request.max_cost_premium, title=SAMPLE_LABEL)
    typer.echo(SAMPLE_LABEL)
