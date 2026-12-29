"""Rankings from the hosted CarbonSight service, for users without a WattTime login."""

import re
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
from pydantic import ValidationError

from carbonsight_core.heuristics.base import RankingRequest
from carbonsight_core.mapping.registry import Registry
from carbonsight_core.models import (
    EstimateResult,
    ExcludedRegion,
    ForecastWindow,
    JobSpec,
    RegionRanking,
)
from carbonsight_core.region_ranking import AwsRegionRankingService
from carbonsight_core.watttime import WattTimeError

HOSTED_MINIMUM_HOURS = 1.0
_LOCAL_HOSTS = ("localhost", "127.0.0.1", "::1")
_SENT_JOB_FIELDS = {
    "gpu_type", "gpu_count", "gpu_power_limit_w", "num_nodes", "instance_type",
    "cpu_count", "mem_gib", "gpu_utilization",
}


class HostedError(Exception):
    """The service could not answer. The message is one line and never contains the key."""

    excluded: list[ExcludedRegion] = []
    """Regions that local checks had already left out."""


class HostedConfigError(HostedError):
    """The URL or key cannot be used, so nothing was sent."""


class HostedAuthError(HostedError):
    """The service rejected the key."""


class NoForecasts:
    """The forecast source in hosted mode: the service returns rankings, not forecasts."""

    def get_forecast(self, *args: Any, **kwargs: Any) -> dict:
        raise WattTimeError("needs your own WattTime login")

    get_historical = get_forecast


class HostedApi:
    """Authenticated calls over HTTPS (plain HTTP to this machine only), without redirects."""

    def __init__(self, url: str, key: str, client: httpx.Client | None = None) -> None:
        try:
            parsed = httpx.URL(url)
        except httpx.InvalidURL:
            parsed = httpx.URL("")
        local = parsed.host in _LOCAL_HOSTS
        if not parsed.host or not (parsed.scheme == "https" or (local and parsed.scheme == "http")):
            raise HostedConfigError("CARBONSIGHT_API_URL must use https (http only for localhost).")
        self._key = key.strip()
        # httpx quotes a header it cannot send, so a bad key must not reach it.
        if not re.fullmatch(r"[\x21-\x7e]{1,128}", self._key):
            raise HostedConfigError("The API key is not a valid key. Check CARBONSIGHT_API_KEY.")
        self._url = url.rstrip("/")
        # A proxy from the environment must not see a plain-HTTP request to this machine.
        self._client = client or httpx.Client(trust_env=not local, timeout=30)

    def request(self, method: str, path: str, **kwargs: Any) -> Any:
        try:
            response = self._client.request(
                method, f"{self._url}{path}", follow_redirects=False,
                headers={"Authorization": f"Bearer {self._key}"}, **kwargs,
            )
        except (httpx.HTTPError, ValueError) as err:
            raise HostedError(f"Cannot reach the hosted service ({type(err).__name__}).") from None
        status = response.status_code
        if status == 401:
            raise HostedAuthError("The hosted service rejected the API key.")
        if status == 429:
            wait = response.headers.get("Retry-After", "")
            when = f"in {wait} seconds" if wait.isdecimal() else "later"
            raise HostedError(f"Rate limit reached. Try again {when}.")
        if status in (422, 503):
            raise HostedError(f"The hosted service answered: {self._detail(response)}")
        if status != 200:
            raise HostedError(f"The hosted service failed (HTTP {status}).")
        try:
            return response.json()
        except ValueError:
            raise HostedError("The hosted service sent a response that could not be read.") from None

    def _detail(self, response: httpx.Response) -> str:
        try:
            detail = response.json()["detail"]
        except (ValueError, KeyError, TypeError):
            detail = None
        if not isinstance(detail, str):
            return f"HTTP {response.status_code}"
        printable = "".join(c for c in " ".join(detail.split()) if c.isprintable())
        return printable.replace(self._key, "***")[:200]


def check_hosted(api: HostedApi) -> None:
    """Raise ``HostedError`` unless the service accepts the key and can rank."""
    api.request("GET", "/v1/ready")


class HostedRankingService(AwsRegionRankingService):
    """Local AWS checks, then the service's ranking of the regions that passed them."""

    __slots__ = ("_api",)

    def __init__(self, registry: Registry, api: HostedApi, **kwargs: Any) -> None:
        super().__init__(registry, NoForecasts(), **kwargs)
        self._api = api

    def rank(
        self, job: JobSpec, request: RankingRequest, *, use_spot: bool = False,
    ) -> RegionRanking:
        excluded: list[ExcludedRegion] = []
        eligible = [
            entry.region_code
            for entry in self._candidates(
                job, use_spot, request.region_pin,
                lambda region, reason: excluded.append(
                    ExcludedRegion(region=region, rule="preflight", reason=reason)
                ),
                require_mapping=True,
            )
        ]
        if not eligible:  # the service would only answer 503, hiding these reasons
            start = datetime.now(UTC)
            return RegionRanking(
                regions=[], excluded=excluded, price_source=None,
                forecast_window=ForecastWindow(
                    start_utc=start, end_utc=start + timedelta(hours=job.duration_hours),
                ),
            )
        payload = job.model_dump(include=_SENT_JOB_FIELDS, exclude_none=True)
        payload |= {
            "use_spot": use_spot,
            "regions": eligible,
        }
        # For Spot, the service reads a premium that was sent as one the user chose.
        if not use_spot or request.explicit_premium:
            payload["max_cost_premium"] = request.max_cost_premium
        # Worked out here, where the AWS checks that decide it are.
        if use_spot and (normal := self.normal_region(job, request.region_pin)):
            payload["normal_region"] = normal[0]
        if request.region_pin is not None:
            payload["region_pin"] = request.region_pin
        if request.carbon_budget_kg is not None:
            payload["carbon_budget_kg"] = request.carbon_budget_kg
        if job.has_duration_estimate:
            payload["duration_hours"] = max(job.duration_hours, HOSTED_MINIMUM_HOURS)
        # A shorter job is scaled down afterwards, so its data is scaled up first.
        data_factor = HOSTED_MINIMUM_HOURS / min(job.duration_hours, HOSTED_MINIMUM_HOURS)
        if job.known_data_gb:
            payload["data"] = [
                {"region": region, "size_gb": gb * data_factor}
                for region, gb in job.known_data_gb.items()
            ]
        # The Spot cost rule also needs to know of data whose size could not be read.
        if use_spot and (unsized := dict.fromkeys(s.region for s in job.data if s.size_gb is None)):
            payload["data"] = payload.get("data", []) + [{"region": region} for region in unsized]
        try:
            response = self._api.request("POST", "/v1/recommendations", json=payload)
            try:
                ranking = RegionRanking.model_validate(response)
            except ValidationError:
                raise HostedError("The hosted service sent a response that could not be read.") from None
            if not {row.cloud_region for row in ranking.regions} <= set(eligible):
                raise HostedError("The hosted service ranked regions that were not asked for.")
        except HostedError as err:
            err.excluded = excluded
            raise
        if job.has_duration_estimate and job.duration_hours < HOSTED_MINIMUM_HOURS:
            ranking = _scaled(ranking, job.duration_hours)
        return ranking.model_copy(update={"excluded": excluded + ranking.excluded})


def _scaled(ranking: RegionRanking, hours: float) -> RegionRanking:
    """A one-hour ranking restated for a shorter job."""
    factor = hours / HOSTED_MINIMUM_HOURS

    def scale(row: EstimateResult) -> EstimateResult:
        values = {
            name: None if (value := getattr(row, name)) is None else value * factor
            for name in (
                "expected_cost_usd", "expected_co2_kg_mean",
                "expected_co2_kg_p10", "expected_co2_kg_p90",
                "transfer_cost_usd", "transfer_co2_kg", "transfer_hours",
            )
        }
        note = "estimate:scaled from the service's one-hour minimum"
        return row.model_copy(update={**values, "notes": [*row.notes, note]})

    start = ranking.forecast_window.start_utc
    return ranking.model_copy(update={
        "regions": [scale(row) for row in ranking.regions],
        "forecast_window": ForecastWindow(start_utc=start, end_utc=start + timedelta(hours=hours)),
    })
