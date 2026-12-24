"""The default registry, its overwrite guard, and --version."""

from importlib.metadata import version
from types import SimpleNamespace

import pytest
from carbonsight_cli.commands import mappings
from carbonsight_cli.main import app
from typer.testing import CliRunner

runner = CliRunner()


@pytest.mark.parametrize("command", [["advise", "--yaml"], ["mappings", "validate"]])
def test_a_missing_registry_is_named(tmp_path, command):
    job = tmp_path / "job.yaml"
    job.write_text("resources:\n  accelerators: T4:1\n")
    if command[0] == "advise":
        command = [*command, str(job)]
    missing = tmp_path / "missing.json"

    result = runner.invoke(app, [*command, "--registry", str(missing)])

    assert result.exit_code == 1
    assert f"Error: registry file not found: {missing}" in result.output


@pytest.mark.parametrize("via_out", [False, True])
def test_refresh_refuses_to_overwrite_the_bundled_registry(tmp_path, monkeypatch, via_out):
    bundled, other = tmp_path / "bundled.json", tmp_path / "other.json"
    bundled.write_text('{"regions": []}')
    other.write_text('{"regions": []}')
    monkeypatch.setattr(mappings, "DEFAULT_REGISTRY_PATH", bundled)
    monkeypatch.setenv("WATTTIME_USERNAME", "u")
    monkeypatch.setenv("WATTTIME_PASSWORD", "p")
    monkeypatch.setattr(mappings, "WattTimeClient", lambda config: SimpleNamespace())
    paths = ["--registry", str(other), "--out", str(bundled)] if via_out else ["--registry", str(bundled)]

    result = runner.invoke(app, ["mappings", "refresh", "--write", *paths])

    assert result.exit_code == 1
    assert "Refusing to overwrite" in result.output
    assert bundled.read_text() == '{"regions": []}'


def test_version_prints_the_package_version():
    result = runner.invoke(app, ["--version"])

    assert result.exit_code == 0
    assert result.output.strip() == f"carbonsight {version('carbonsight')}"
