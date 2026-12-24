"""`carbonsight setup`, the config file, and saved preferences. Every test uses its own home folder."""

import json
import os
import stat
import tomllib
from datetime import UTC, datetime, timedelta

import httpx
import pytest
from carbonsight_cli.commands import setup
from carbonsight_cli.commands.job_setup import resolve_preferences
from carbonsight_cli.main import app
from carbonsight_cli.setup_checks import CHECKS
from carbonsight_core import config as config_module
from carbonsight_core.config import Config, ConfigError, save_config
from carbonsight_core.watttime import WattTimeAuthError, WattTimeClient, WattTimeError
from dotenv import load_dotenv
from typer.testing import CliRunner

SECRET = "sentinel-pa55word"
REAL_CHECK_LOGIN = WattTimeClient.check_login
runner = CliRunner()


@pytest.fixture
def home(tmp_path, monkeypatch):
    """An empty home folder, no settings in the environment, and a WattTime that accepts any login."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("CARBONSIGHT_CONFIG", raising=False)
    for env_var, _ in config_module.FILE_SETTINGS.values():
        monkeypatch.delenv(env_var, raising=False)
    monkeypatch.setattr(config_module, "_load_dotenv_files", lambda: None)
    monkeypatch.setattr(WattTimeClient, "check_login", lambda self: None)
    monkeypatch.setattr(WattTimeClient, "get_forecast", _forecast)
    monkeypatch.setattr(setup, "_stdin_is_terminal", lambda: True)
    return tmp_path


def _forecast(self, region, **kwargs):
    now = datetime.now(UTC)
    return {"data": [
        {"point_time": (now + timedelta(minutes=5 * i)).isoformat(), "value": 500.0} for i in range(72 * 12)
    ]}


def _file(home):
    return home / ".carbonsight" / "config.toml"


def _advise(home, *flags):
    job = home / "job.yaml"
    job.write_text("resources:\n  accelerators: T4:1\nduration: 1h\n")
    return runner.invoke(app, ["advise", "--yaml", str(job), *flags])


def test_environment_beats_file_beats_default(home, monkeypatch):
    assert Config.from_env().max_cost_premium == 0.20
    save_config({"max_cost_premium": 0.5, "use_spot": False, "watttime_username": "from-file"})
    config = Config.from_env()
    assert (config.max_cost_premium, config.use_spot, config.watttime_username) == (0.5, False, "from-file")

    monkeypatch.setenv("CARBONSIGHT_MAX_COST_PREMIUM", "0.1")
    monkeypatch.setenv("WATTTIME_USERNAME", "from-env")
    config = Config.from_env()
    assert (config.max_cost_premium, config.watttime_username) == (0.1, "from-env")
    assert resolve_preferences(config, 0.9, True, default_spot=True) == (0.9, True)


@pytest.mark.parametrize("content", [
    f'watttime_password = "{SECRET}\n',
    f'max_cost_premium = "{SECRET}"\n',
    f'use_spot = "{SECRET}"\n',
    "watttime_password = 5551234\n",
    "max_cost_premium = -1\n",
])
def test_a_bad_config_file_is_one_line_without_the_value(home, content):
    _file(home).parent.mkdir()
    _file(home).write_text(content)

    result = _advise(home)

    assert result.exit_code == 1
    [line] = result.stderr.strip().splitlines()[-1:]
    assert str(_file(home)) in line
    assert SECRET not in result.output and "5551234" not in result.output


def test_the_file_is_private_keeps_unknown_keys_and_round_trips(home):
    _file(home).parent.mkdir()
    _file(home).write_text('future_setting = 3\n"a b" = true\n')
    _file(home).chmod(0o644)
    odd = 'q"uote \\slash é \x7f\n\t'

    save_config({"watttime_password": odd})

    assert stat.S_IMODE(_file(home).stat().st_mode) == 0o600
    assert tomllib.loads(_file(home).read_text(encoding="utf-8")) == {
        "future_setting": 3, "a b": True, "watttime_password": odd,
    }
    assert list(_file(home).parent.iterdir()) == [_file(home)]


def test_a_new_file_is_private_before_anything_is_written(home, monkeypatch):
    seen = []
    replace = os.replace

    def spy(source, target):
        seen.append(stat.S_IMODE(os.stat(source).st_mode))
        replace(source, target)

    monkeypatch.setattr(config_module.os, "replace", spy)
    monkeypatch.setattr(config_module.os, "chmod", lambda *a: pytest.fail("mode changed afterwards"))
    previous = os.umask(0)
    try:
        save_config({"watttime_password": SECRET})
    finally:
        os.umask(previous)

    assert seen == [0o600]
    assert stat.S_IMODE(_file(home).parent.stat().st_mode) == 0o700


def test_save_refuses_a_path_that_is_not_a_file(home, monkeypatch):
    monkeypatch.setenv("CARBONSIGHT_CONFIG", os.devnull)
    with pytest.raises(ConfigError, match="not a regular file"):
        save_config({"use_spot": True})


def test_prompts_alone_reach_a_ranked_table_and_a_rerun_changes_nothing(home):
    result = runner.invoke(app, ["setup"], input=f"me\n{SECRET}\nmy-ckpts\n35\non-demand\n")

    assert SECRET not in result.output
    assert result.exit_code == 0, result.output
    assert tomllib.loads(_file(home).read_text()) == {
        "watttime_username": "me", "watttime_password": SECRET, "checkpoint_bucket": "my-ckpts",
        "max_cost_premium": 0.35, "use_spot": False,
    }
    table = _advise(home, "--static-pricing")
    assert table.exit_code == 0, table.output
    assert "Greenest regions within 35%" in table.output

    before = (_file(home).read_bytes(), _file(home).stat().st_mtime_ns)
    again = runner.invoke(app, ["setup"], input="\n\n")
    assert again.exit_code == 0, again.output
    assert "WattTime username" not in again.output and "S3 bucket for checkpoints" not in again.output
    assert (_file(home).read_bytes(), _file(home).stat().st_mtime_ns) == before


def test_the_agent_path_reaches_a_ranking(home, monkeypatch):
    before = runner.invoke(app, ["setup", "--check", "--json"])
    assert before.exit_code == 1
    assert not _file(home).parent.exists()

    monkeypatch.setattr(setup, "_stdin_is_terminal", lambda: False)
    saved = runner.invoke(
        app,
        ["setup", "--non-interactive", "--json", "--watttime-username", "me", "--watttime-password-stdin",
         "--max-cost-premium", "0.3", "--no-spot"],
        input=f"{SECRET}\n",
    )
    assert saved.exit_code == 0, saved.output
    assert SECRET not in saved.output
    report = json.loads(saved.stdout)
    assert set(report) == {"ok", "config_path", "checks", "preferences"}
    assert report["ok"] is True and report["config_path"] == str(_file(home))
    assert report["preferences"] == {"max_cost_premium": 0.3, "use_spot": False}
    assert [c["name"] for c in report["checks"]] == ["rankings", "aws", "skypilot", "checkpoint_bucket", "config_file"]
    for check in report["checks"]:
        assert set(check) == {"name", "required", "status", "message", "fix"}
        assert bool(check["fix"]) is (check["status"] != "ok")
    assert _advise(home, "--static-pricing", "--json").exit_code == 0


@pytest.mark.parametrize(("failure", "status"), [
    (WattTimeAuthError("no"), "invalid"),
    (WattTimeError("offline"), "unverified"),
])
def test_a_login_that_does_not_work_exits_1_and_never_shows_the_password(home, monkeypatch, failure, status):
    def fail(self):
        raise failure

    monkeypatch.setattr(WattTimeClient, "check_login", fail)
    monkeypatch.setenv("WATTTIME_USERNAME", "me")
    monkeypatch.setenv("WATTTIME_PASSWORD", SECRET)

    for args in (["setup"], ["setup", "--check"], ["setup", "--check", "--json"], ["setup", "--non-interactive"]):
        result = runner.invoke(app, args, input="\n\n\n")
        assert result.exit_code == 1, result.output
        assert status in result.output and SECRET not in result.output
    assert SECRET not in (_file(home).read_text() if _file(home).exists() else "")
    assert SECRET not in repr(Config.from_env())


def test_non_interactive_without_a_login_never_prompts(home, monkeypatch):
    monkeypatch.setattr(setup.typer, "prompt", lambda *a, **k: pytest.fail("prompted"))
    result = runner.invoke(app, ["setup", "--non-interactive"])
    assert result.exit_code == 1
    assert "[missing] rankings" in result.output
    assert not _file(home).exists()


@pytest.mark.parametrize("args", [
    ["--json"],
    ["--check", "--spot"],
    ["--watttime-username", "me"],
    ["--non-interactive", "--checkpoint-bucket", "bucket/path"],
    ["--non-interactive", "--max-cost-premium", "nan"],
    ["--non-interactive", "--max-cost-premium", "inf"],
])
def test_bad_arguments_exit_2_and_save_nothing(home, args):
    assert runner.invoke(app, ["setup", *args]).exit_code == 2
    assert not _file(home).exists()


def test_no_terminal_is_an_error_not_a_prompt(home, monkeypatch):
    monkeypatch.setattr(setup, "_stdin_is_terminal", lambda: False)
    result = runner.invoke(app, ["setup"])
    assert result.exit_code == 2
    assert "--non-interactive" in result.output


def test_saved_preferences_apply_and_a_flag_wins(home):
    save_config({"watttime_username": "me", "watttime_password": "p", "max_cost_premium": 0.35, "use_spot": True})

    saved = _advise(home, "--static-pricing")
    assert "Using your saved preference: up to 35% extra cost, Spot." in saved.stderr
    assert "within 35%" in saved.output and "spot estimated" in saved.output

    flagged = _advise(home, "--static-pricing", "--max-cost-premium", "0.1", "--no-spot")
    assert "saved preference" not in flagged.output
    assert "within 10%" in flagged.output and "spot estimated" not in flagged.output


def test_every_check_has_a_name_and_a_fix_when_not_ok(home):
    for check in CHECKS:
        result = check.check(Config())
        assert check.name
        assert result.status == "ok" or result.fix


def test_a_config_path_named_only_in_dotenv_is_where_the_login_is_saved(home, monkeypatch):
    other = home / "other.toml"
    dotenv = home / ".env"
    dotenv.write_text(f"CARBONSIGHT_CONFIG={other}\n")
    monkeypatch.delenv("PYTHON_DOTENV_DISABLED", raising=False)
    monkeypatch.setenv("CARBONSIGHT_CONFIG", "")
    monkeypatch.delenv("CARBONSIGHT_CONFIG")  # so teardown removes what `.env` sets
    monkeypatch.setattr(config_module, "_load_dotenv_files", lambda: load_dotenv(dotenv))
    monkeypatch.setattr(setup, "_stdin_is_terminal", lambda: False)

    result = runner.invoke(
        app,
        ["setup", "--non-interactive", "--json", "--watttime-username", "me", "--watttime-password-stdin"],
        input=f"{SECRET}\n",
    )

    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["config_path"] == str(other)
    assert SECRET in other.read_text() and not _file(home).exists()


def test_blank_variables_do_not_hide_the_saved_setup_or_break_defaults(home, monkeypatch):
    save_config({"watttime_username": "me", "watttime_password": "p", "max_cost_premium": 0.35})
    for name in (
        "WATTTIME_USERNAME", "WATTTIME_PASSWORD", "CARBONSIGHT_MAX_COST_PREMIUM", "REQUEST_TIMEOUT",
        "MAX_RETRIES", "CARBONSIGHT_PRICING_CACHE_TTL", "CARBONSIGHT_LIVE_AWS_PRICING",
    ):
        monkeypatch.setenv(name, "  " if name == "WATTTIME_PASSWORD" else "")

    config = Config.from_env()

    assert (config.watttime_username, config.watttime_password, config.max_cost_premium) == ("me", "p", 0.35)
    assert (config.request_timeout, config.max_retries, config.live_aws_pricing) == (15, 3, True)
    assert runner.invoke(app, ["setup", "--check"]).exit_code == 0


def test_a_wrong_login_from_the_environment_is_named_in_the_fix(home, monkeypatch):
    def reject(self):
        raise WattTimeAuthError("no")

    monkeypatch.setattr(WattTimeClient, "check_login", reject)
    save_config({"watttime_username": "me", "watttime_password": "p"})
    monkeypatch.setenv("WATTTIME_PASSWORD", SECRET)

    rankings = json.loads(runner.invoke(app, ["setup", "--check", "--json"]).stdout)["checks"][0]

    assert rankings["fix"] == "unset or correct WATTTIME_PASSWORD"
    assert "WATTTIME_PASSWORD" in rankings["message"] and SECRET not in rankings["message"]


def test_a_password_is_never_typed_into_an_echoing_terminal(home):
    result = runner.invoke(app, ["setup", "--non-interactive", "--watttime-password-stdin"], input=f"{SECRET}\n")

    assert result.exit_code == 2
    assert "show the password" in " ".join(result.output.replace("│", " ").split())
    assert SECRET not in result.output and not _file(home).exists()


@pytest.mark.parametrize("premium", [float("nan"), float("inf"), -0.1])
def test_an_unusable_premium_is_not_written(home, premium):
    save_config({"use_spot": True})
    before = _file(home).read_bytes()

    with pytest.raises(ConfigError, match="0 or more"):
        save_config({"max_cost_premium": premium})

    assert _file(home).read_bytes() == before


def test_an_unknown_non_finite_number_stays_valid_toml(home):
    _file(home).parent.mkdir()
    _file(home).write_text("future = inf\n")

    save_config({"use_spot": True})

    assert tomllib.loads(_file(home).read_text())["future"] == float("inf")


@pytest.mark.parametrize("args", [["setup", "--non-interactive"], ["setup"]])
def test_setup_makes_a_readable_file_private_and_check_only_reports_it(home, args):
    save_config({"watttime_username": "me", "watttime_password": "p", "checkpoint_bucket": "my-ckpts"})
    _file(home).chmod(0o644)
    before = _file(home).read_bytes()

    checked = runner.invoke(app, ["setup", "--check", "--json"])
    assert checked.exit_code == 1
    assert json.loads(checked.stdout)["checks"][-1]["status"] == "invalid"
    assert stat.S_IMODE(_file(home).stat().st_mode) == 0o644

    result = runner.invoke(app, args, input="\n\n")

    assert result.exit_code == 0, result.output
    assert stat.S_IMODE(_file(home).stat().st_mode) == 0o600
    assert _file(home).read_bytes() == before


def test_a_symlinked_config_is_written_through(home):
    target = home / "dotfiles" / "carbonsight.toml"
    target.parent.mkdir()
    target.write_text("use_spot = true\n")
    _file(home).parent.mkdir()
    _file(home).symlink_to(target)

    save_config({"use_spot": False})

    assert _file(home).is_symlink()
    assert tomllib.loads(target.read_text()) == {"use_spot": False}
    assert stat.S_IMODE(target.stat().st_mode) == 0o600


@pytest.mark.parametrize("body", [[], "token", None])
def test_a_login_response_that_is_not_an_object_is_unverified(home, monkeypatch, body):
    monkeypatch.setattr(WattTimeClient, "check_login", REAL_CHECK_LOGIN)
    monkeypatch.setattr(httpx.Client, "get", lambda self, url, **kwargs: httpx.Response(
        200, content=json.dumps(body), request=httpx.Request("GET", url),
    ))
    save_config({"watttime_username": "me", "watttime_password": "p"})

    result = runner.invoke(app, ["setup", "--check"])

    assert result.exit_code == 1, result.output
    assert "[unverified] rankings: Invalid WattTime response" in result.output
