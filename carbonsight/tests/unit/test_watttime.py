"""WattTime client unit checks (no live HTTP)."""

from unittest.mock import Mock

import httpx
import pytest
from carbonsight_core.config import Config
from carbonsight_core.watttime import (
    SUPPORTED_MOER_UNIT,
    WattTimeAuthError,
    WattTimeClient,
    WattTimeError,
    assert_moer_units,
)


class TestAssertMoerUnits:
    def test_accepts_top_level_units(self) -> None:
        assert_moer_units({"units": SUPPORTED_MOER_UNIT})

    def test_accepts_v3_meta_units(self) -> None:
        assert_moer_units(
            {
                "meta": {"units": SUPPORTED_MOER_UNIT, "region": "PJM_DC"},
                "data": [{"point_time": "2026-01-01T00:00:00+00:00", "value": 400.0}],
            }
        )

    def test_accepts_units_on_first_data_point(self) -> None:
        assert_moer_units(
            {
                "data": [
                    {"point_time": "2026-01-01T00:00:00+00:00", "value": 400.0, "units": SUPPORTED_MOER_UNIT},
                ],
            }
        )

    def test_rejects_missing_units(self) -> None:
        with pytest.raises(WattTimeError, match="Missing 'units'"):
            assert_moer_units({"data": [{"value": 1.0}]})

    def test_rejects_unsupported_units(self) -> None:
        with pytest.raises(WattTimeError, match="Unsupported unit"):
            assert_moer_units({"meta": {"units": "gco2_per_kwh"}})

    def test_rejects_conflicting_sample_units(self) -> None:
        with pytest.raises(WattTimeError, match="Unsupported MOER sample units"):
            assert_moer_units({"units": SUPPORTED_MOER_UNIT, "data": [{"units": "gco2_per_kwh"}]})

    def test_requires_units_on_each_sample_without_response_units(self) -> None:
        points = [{"units": SUPPORTED_MOER_UNIT}, {"units": SUPPORTED_MOER_UNIT}]
        assert_moer_units({"data": points})
        with pytest.raises(WattTimeError, match="Missing 'units'"):
            assert_moer_units({"data": [points[0], {}]})


def test_forecast_horizon_is_capped_at_the_client_boundary(monkeypatch):
    response = Mock()
    response.json.return_value = {"units": SUPPORTED_MOER_UNIT}
    request = Mock(return_value=response)
    monkeypatch.setattr(WattTimeClient, "_request", request)
    wt = WattTimeClient()
    wt.get_forecast("GRID", horizon_hours=120)
    assert request.call_args.kwargs["params"]["horizon_hours"] == 72


@pytest.mark.parametrize(("failure", "expected"), [
    (401, WattTimeAuthError), (403, WattTimeAuthError), ("timeout", WattTimeError),
])
def test_login_failures_are_typed_and_hide_the_password(failure, expected):
    def handler(request):
        if failure == "timeout":
            raise httpx.ConnectTimeout("timed out", request=request)
        return httpx.Response(failure)

    wt = WattTimeClient(Config(watttime_username="user", watttime_password="hunter2"))
    with pytest.raises(expected) as excinfo:
        wt.get_forecast("GRID", client=httpx.Client(transport=httpx.MockTransport(handler)))
    assert type(excinfo.value) is expected
    assert "hunter2" not in str(excinfo.value)


def test_forbidden_forecast_is_a_region_failure_not_a_login_failure():
    def handler(request):
        if request.url.path == "/v2/login":
            return httpx.Response(200, json={"token": "t"})
        return httpx.Response(403)

    wt = WattTimeClient(Config(watttime_username="user", watttime_password="hunter2"))
    with pytest.raises(WattTimeError) as excinfo:
        wt.get_forecast("GRID", client=httpx.Client(transport=httpx.MockTransport(handler)))
    assert type(excinfo.value) is WattTimeError
    assert str(excinfo.value) == "WattTime /v3/forecast failed: HTTP 403"
