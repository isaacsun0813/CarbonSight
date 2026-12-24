"""The READMEs' commands, links and quickstart job, and the no-account demo."""

import re
import shlex
import socket
from pathlib import Path

import pytest
from carbonsight_cli.main import app
from carbonsight_core.watttime import WattTimeClient
from conftest import flat_forecast
from typer.main import get_command
from typer.testing import CliRunner

ROOT = Path(__file__).resolve().parents[3]
READMES = ["README.md", "carbonsight/README.md", "examples/README.md"]
REPO_URL = "https://github.com/isaacsun0813/CarbonSight/blob/main/"


def _code_lines(name: str) -> list[str]:
    blocks = re.findall(r"^ *```(?:bash)?\n(.*?)^ *```", (ROOT / name).read_text(), re.M | re.S)
    return [line.strip() for block in blocks for line in block.splitlines()]


@pytest.mark.parametrize("name", READMES)
def test_every_command_and_flag_exists(name):
    lines = [line for line in _code_lines(name) if line.startswith("carbonsight ")]
    assert lines
    for line in lines:
        command, words = get_command(app), shlex.split(line, comments=True)[1:]
        while words and words[0] in getattr(command, "commands", {}):
            command = command.commands[words.pop(0)]
        assert command is not get_command(app) and not hasattr(command, "commands"), line
        known = {flag for param in command.params for flag in (*param.opts, *param.secondary_opts)}
        assert {word for word in words if word.startswith("--")} <= known, line


@pytest.mark.parametrize("name", READMES)
def test_every_link_to_this_repository_points_to_a_file(name):
    for target in re.findall(r"\]\(([^)]+)\)", (ROOT / name).read_text()):
        path = target.partition("#")[0]
        if path.startswith(REPO_URL):
            assert (ROOT / path.removeprefix(REPO_URL)).exists(), target
        elif path and "://" not in path:
            # PyPI cannot resolve a relative link in the package's page.
            assert name != "carbonsight/README.md", target
            assert ((ROOT / name).parent / path).exists(), target


@pytest.mark.parametrize("name", READMES[:2])
def test_the_quickstart_job_can_be_ranked(name, monkeypatch, tmp_path):
    text = (ROOT / name).read_text()
    job = tmp_path / "job.yaml"
    job.write_text(re.search(r"<<'EOF_JOB'\n(.*?)^EOF_JOB$", text, re.M | re.S).group(1))
    monkeypatch.setattr(WattTimeClient, "get_forecast", lambda *a, **k: flat_forecast(500.0))
    monkeypatch.setenv("WATTTIME_USERNAME", "stub")
    monkeypatch.setenv("WATTTIME_PASSWORD", "stub")

    result = CliRunner().invoke(app, ["advise", "--yaml", str(job), "--static-pricing"])

    assert result.exit_code == 0, f"{result.output}\n{result.exception!r}"
    assert "aws/" in result.output


def test_the_demo_needs_no_account_or_network_and_records_nothing(monkeypatch, tmp_path):
    def no_network(*args, **kwargs):
        raise AssertionError("network access attempted")

    monkeypatch.setattr(socket.socket, "connect", no_network)
    monkeypatch.setenv("HOME", str(tmp_path))

    result = CliRunner().invoke(app, ["demo"])

    assert result.exit_code == 0, f"{result.output}\n{result.exception!r}"
    assert result.output.count("SAMPLE DATA") >= 2
    assert "aws/" in result.output
    assert not list(tmp_path.rglob("*.db"))


def test_region_names_are_whole_in_an_80_column_terminal(monkeypatch):
    monkeypatch.setenv("COLUMNS", "80")

    result = CliRunner().invoke(app, ["demo"])

    assert result.exit_code == 0, f"{result.output}\n{result.exception!r}"
    names = re.findall(r"aws/[^ │┃]+", result.output)
    assert names and all(re.fullmatch(r"aws/[a-z]+-[a-z]+-\d", name) for name in names), names
    assert not any("…" in line for line in result.output.splitlines() if "aws/" in line)
    assert "--max-cost-premium" not in result.output
