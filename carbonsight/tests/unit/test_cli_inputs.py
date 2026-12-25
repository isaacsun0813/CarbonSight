"""Bad arguments are refused by Typer before a command starts."""

import pytest
from carbonsight_cli.main import app
from typer.testing import CliRunner

YAML_COMMANDS = [["advise", "--yaml"], ["plan-static", "--yaml"], ["run"]]


def _refused(args: list[str], option: str) -> None:
    result = CliRunner().invoke(app, args, env={"COLUMNS": "200", "NO_COLOR": "1"})
    assert result.exit_code == 2
    assert f"Invalid value for '{option}" in result.output


@pytest.mark.parametrize("command", YAML_COMMANDS, ids=lambda command: command[0])
@pytest.mark.parametrize("name", ["missing.yaml", "."])
def test_the_job_file_must_be_an_existing_file(command, name, tmp_path):
    _refused([*command, str(tmp_path / name)], "yaml_path" if command == ["run"] else "--yaml")


@pytest.mark.parametrize("command", [*YAML_COMMANDS, ["train"]], ids=lambda command: command[0])
@pytest.mark.parametrize("value", ["-0.1", "1.5", "nan"])
def test_gpu_util_must_be_between_0_and_1(command, value, tmp_path):
    job = tmp_path / "job"
    job.touch()
    _refused([*command, str(job), "--gpu-util", value], "--gpu-util")
