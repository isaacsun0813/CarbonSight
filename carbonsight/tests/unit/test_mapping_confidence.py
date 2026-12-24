"""Derived mapping confidence and the --strict release check."""

import json
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from carbonsight_cli.commands.mappings import mappings_group
from carbonsight_core.heuristics.mapping_recency import MappingRecency
from carbonsight_core.mapping.refresh import refresh_registry_mappings
from carbonsight_core.mapping.registry import (
    CloudRegionEntry,
    CloudSite,
    Registry,
    registry_to_json_dict,
)
from carbonsight_core.watttime import WattTimeAuthError, WattTimeError
from typer.testing import CliRunner

TODAY = date(2026, 6, 1)


def _ago(days):
    return (TODAY - timedelta(days=days)).isoformat()


@pytest.mark.parametrize("dates, score", [
    ([_ago(0)], 1.0), ([_ago(90)], 1.0), ([_ago(91)], 0.5), ([_ago(365)], 0.5), ([_ago(366)], 0.0),
    ([_ago(1), _ago(100)], 0.5), ([], 0.0), ([None], 0.0), ([_ago(1), None], 0.0),
    (["last week"], 0.0), ([_ago(-1)], 0.0),
])
def test_recency_uses_the_oldest_site_date(dates, score):
    assert MappingRecency().score(dates, TODAY) == score


def test_unverified_seed_regions_are_not_high():
    registry = Registry()
    registry.load_json(Path(__file__).parents[2] / "packages/core/carbonsight_core/mapping/seed_registry.json")
    assert all(e.confidence_label != "High" for e in registry.all_regions() if e.s_recency == 0)


def test_unverified_is_capped_and_a_stored_recency_is_dropped(tmp_path):
    path = tmp_path / "registry.json"
    path.write_text(json.dumps({"regions": [{
        "provider": "aws", "region_code": "us-east-1",
        "s_source": 1.0, "s_geo": 1.0, "s_wt_stability": 1.0, "s_recency": 1.0,
    }]}))
    registry = Registry()
    registry.load_json(path)
    result = registry.resolve("aws", "us-east-1")
    assert (result.confidence, result.label) == (pytest.approx(0.85), "Medium")
    assert "s_recency" not in registry_to_json_dict(registry)["regions"][0]


def _validate(tmp_path, monkeypatch, *args, verified=True, loc=None, sites=1, creds=True, command="validate"):
    entry = CloudRegionEntry(
        provider="aws", region_code="us-east-1", display_name="US East",
        wt_regions=[("PJM_DC", 1.0)],
        sites=[
            CloudSite(
                site_id=f"s{i}", provider="aws", region_code="us-east-1", lat=1.0, lon=2.0,
                last_verified_at=date.today().isoformat() if verified else None,
            )
            for i in range(sites)
        ],
    )
    registry = Registry()
    registry._regions[("aws", "us-east-1")] = entry
    path = tmp_path / "registry.json"
    path.write_text(json.dumps(registry_to_json_dict(registry)))
    watt_time = MagicMock()
    watt_time.region_from_loc.side_effect = loc or [{"region": "PJM_DC"}] * sites
    monkeypatch.setattr("carbonsight_cli.commands.mappings.WattTimeClient", lambda config: watt_time)
    for name in ("WATTTIME_USERNAME", "WATTTIME_PASSWORD"):
        monkeypatch.setenv(name, "x" if creds else "")
    return CliRunner().invoke(mappings_group, [command, "--registry", str(path), *args])


@pytest.mark.parametrize("setup, blocker", [
    ({"creds": False}, "skipped"),
    ({"loc": [{"region": "OTHER"}]}, "drifted"),
    ({"sites": 2, "loc": [{"region": "PJM_DC"}, WattTimeError("timeout")]}, "not fully checked"),
    ({"verified": False}, "no current verification date"),
])
def test_strict_blocks_release(tmp_path, monkeypatch, setup, blocker):
    result = _validate(tmp_path, monkeypatch, "--strict", "--json", **setup)
    assert result.exit_code == 1
    [reason] = json.loads(result.stdout)["blockers"]
    assert blocker in reason


def test_strict_passes_a_verified_registry_and_non_strict_skip_passes(tmp_path, monkeypatch):
    result = _validate(tmp_path, monkeypatch, "--strict", "--json")
    assert result.exit_code == 0
    assert json.loads(result.stdout)["blockers"] == []
    assert _validate(tmp_path, monkeypatch, creds=False).exit_code == 0


def test_partial_refresh_leaves_recency_at_zero():
    registry = Registry()
    entry = registry._regions[("aws", "us-east-1")] = CloudRegionEntry(
        provider="aws", region_code="us-east-1", display_name="US East",
        sites=[
            CloudSite(site_id=f"s{i}", provider="aws", region_code="us-east-1", lat=1.0, lon=2.0)
            for i in range(2)
        ],
    )
    watt_time = MagicMock()
    watt_time.region_from_loc.side_effect = [{"region": "PJM_DC"}, WattTimeError("timeout")]
    refresh_registry_mappings(registry, watt_time)
    assert entry.s_recency == 0


@pytest.mark.parametrize("command", ["validate", "refresh"])
def test_rejected_login_prints_once_and_fails(tmp_path, monkeypatch, command):
    result = _validate(
        tmp_path, monkeypatch, sites=2, loc=WattTimeAuthError("bad login"), command=command,
    )
    assert result.exit_code == 1
    assert result.output.strip() == "Error: bad login"
