"""
WattTime v3 API client.
Design doc: GET /login (basic auth), token cache, /v3/my-access, /v3/region-from-loc,
/v3/forecast, /v3/historical, /v3/signal-index. Units: lbs_co2_per_mwh. 401 refresh, 429 backoff.
"""

import time
from datetime import datetime
from typing import Any, Protocol

import httpx

from carbonsight_core.config import Config

WATTTIME_BASE = "https://api.watttime.org"
MAX_FORECAST_HOURS = 72
SUPPORTED_MOER_UNIT = "lbs_co2_per_mwh"
LB_TO_KG = 0.45359237


class WattTimeError(Exception):
    """WattTime API or usage error."""

    pass


class WattTimeAuthError(WattTimeError):
    """WattTime rejected the login."""


def _require_object(data: Any) -> None:
    if not isinstance(data, dict):
        raise WattTimeError("Invalid WattTime response: expected an object")


def assert_moer_units(data: Any) -> None:
    _require_object(data)
    points = data.get("data", [])
    meta = data.get("meta", {})
    if not isinstance(points, list) or any(not isinstance(point, dict) for point in points):
        raise WattTimeError("Invalid WattTime response: expected a list of sample objects")
    if not isinstance(meta, dict):
        raise WattTimeError("Invalid WattTime response metadata")
    response_units = [units for units in (data.get("units"), meta.get("units")) if units is not None]
    if any(units != SUPPORTED_MOER_UNIT for units in response_units):
        raise WattTimeError(f"Unsupported unit; expected '{SUPPORTED_MOER_UNIT}'. Refusing to compute.")
    if not response_units and (not points or any(point.get("units") is None for point in points)):
        raise WattTimeError("Missing 'units' field in WattTime response; cannot verify CO2 unit safety")
    if any(point.get("units", SUPPORTED_MOER_UNIT) != SUPPORTED_MOER_UNIT for point in points):
        raise WattTimeError(f"Unsupported MOER sample units; expected '{SUPPORTED_MOER_UNIT}'. Refusing to compute.")


class ForecastSource(Protocol):
    """Where rankings get forecasts: WattTime itself, or a server's snapshot of it."""

    def get_forecast(self, region: str, *, horizon_hours: int) -> dict[str, Any]: ...


class WattTimeClient:
    """WattTime v3 client with login, token cache, and MOER endpoints."""

    def __init__(self, config: Config | None = None) -> None:
        self._config = config or Config.from_env()
        self._token: str | None = None
        self._token_expires_at: float = 0.0
        self._timeout = self._config.request_timeout
        self._max_retries = self._config.max_retries

    def _ensure_token(self, client: httpx.Client) -> None:
        if self._config.cache_tokens and self._token and time.time() < self._token_expires_at:
            return
        r = client.get(
            f"{WATTTIME_BASE}/login",
            auth=(self._config.watttime_username, self._config.watttime_password),
            timeout=self._timeout,
        )
        if r.status_code in (401, 403):
            raise WattTimeAuthError(
                "WattTime rejected the login. Check WATTTIME_USERNAME and WATTTIME_PASSWORD."
            )
        r.raise_for_status()
        data = r.json()
        _require_object(data)
        self._token = data.get("token")
        if not self._token:
            raise WattTimeError("No token in login response")
        # Token ~30 min; cache for 25 min to be safe
        self._token_expires_at = time.time() + 25 * 60

    def check_login(self) -> None:
        """Log in once; ``WattTimeAuthError`` if rejected, ``WattTimeError`` if it cannot be checked."""
        try:
            with httpx.Client() as client:
                self._ensure_token(client)
        except (httpx.HTTPError, ValueError) as err:
            raise WattTimeError(f"Could not check the WattTime login ({type(err).__name__}).") from err

    def _request(
        self,
        method: str,
        path: str,
        client: httpx.Client,
        *,
        params: dict[str, Any] | None = None,
        json: dict[str, Any] | None = None,
        retry_on_401: bool = True,
    ) -> httpx.Response:
        self._ensure_token(client)
        url = f"{WATTTIME_BASE}{path}" if path.startswith("/") else f"{WATTTIME_BASE}/{path}"
        headers = {"Authorization": f"Bearer {self._token}"}
        for attempt in range(self._max_retries + 1):
            r = client.request(method, url, headers=headers, params=params, json=json, timeout=self._timeout)
            if r.status_code == 401 and retry_on_401:
                self._token = None
                self._token_expires_at = 0.0
                self._ensure_token(client)
                headers["Authorization"] = f"Bearer {self._token}"
                retry_on_401 = False
                # Not a `continue`, which would use up a try: there may be only one.
                r = client.request(method, url, headers=headers, params=params, json=json, timeout=self._timeout)
            if r.status_code == 429:
                time.sleep(2 ** attempt)
                continue
            return r
        return r

    def _get_json(
        self, path: str, params: dict[str, Any] | None, client: httpx.Client | None,
    ) -> Any:
        try:
            with client or httpx.Client() as c:
                r = self._request("GET", path, c, params=params)
                r.raise_for_status()
                return r.json()
        except httpx.HTTPStatusError as err:
            # A new token was refused too. A 403 is one grid the account may not read.
            refused = err.response.status_code == 401
            error = WattTimeAuthError if refused else WattTimeError
            hint = ". Check your WattTime login." if refused else ""
            # str(err) spans two lines; callers print one.
            raise error(
                f"WattTime {err.request.url.path} failed: HTTP {err.response.status_code}{hint}"
            ) from err
        except (httpx.HTTPError, ValueError) as err:
            raise WattTimeError(f"WattTime {path} failed: {type(err).__name__}") from err

    def my_access(self, client: httpx.Client | None = None) -> dict[str, Any]:
        """GET /v3/my-access: list regions, signal types, models."""
        return self._get_json("/v3/my-access", None, client)

    def region_from_loc(
        self,
        latitude: float,
        longitude: float,
        signal_type: str = "co2_moer",
        client: httpx.Client | None = None,
    ) -> dict[str, Any]:
        """GET /v3/region-from-loc?signal_type=co2_moer&latitude=...&longitude=..."""
        return self._get_json(
            "/v3/region-from-loc",
            {"signal_type": signal_type, "latitude": latitude, "longitude": longitude},
            client,
        )

    def get_forecast(
        self,
        region: str,
        signal_type: str = "co2_moer",
        horizon_hours: int = 24,
        client: httpx.Client | None = None,
    ) -> dict[str, Any]:
        """GET /v3/forecast. Returns data with units (must be lbs_co2_per_mwh for kg)."""
        data = self._get_json(
            "/v3/forecast",
            {"region": region, "signal_type": signal_type, "horizon_hours": min(horizon_hours, MAX_FORECAST_HOURS)},
            client,
        )
        assert_moer_units(data)
        return data

    def get_historical(
        self,
        region: str,
        start: datetime,
        end: datetime,
        signal_type: str = "co2_moer",
        client: httpx.Client | None = None,
    ) -> list[dict[str, Any]]:
        """GET /v3/historical for a time window.

        Returns a list of ``{"point_time": str, "value": float}`` dicts with MOER
        values in lbs CO₂ per MWh, ordered by ``point_time`` ascending.
        """
        data = self._get_json(
            "/v3/historical",
            {
                "region": region,
                "start": start.isoformat(),
                "end": end.isoformat(),
                "signal_type": signal_type,
            },
            client,
        )
        assert_moer_units(data)
        return data.get("data", [])

    def get_signal_index(
        self,
        region: str,
        signal_type: str = "co2_moer",
        client: httpx.Client | None = None,
    ) -> dict[str, Any]:
        """GET /v3/signal-index. Fallback for ranking; percentile, not raw MOER."""
        return self._get_json(
            "/v3/signal-index", {"region": region, "signal_type": signal_type}, client,
        )

    @staticmethod
    def moer_lb_per_mwh_to_kg_co2(lb_per_mwh: float, energy_mwh: float) -> float:
        """CO2_kg = (MOER_lb_per_MWh * energy_MWh) * 0.45359237."""
        return lb_per_mwh * energy_mwh * LB_TO_KG
