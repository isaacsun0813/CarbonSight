"""The list of things CarbonSight needs. ``setup`` prompts, reports and saves from ``CHECKS``."""

import shutil
from dataclasses import dataclass
from typing import Literal, Protocol

from carbonsight_core.checkpoint import parse_bucket
from carbonsight_core.cloud.aws.base import HAS_BOTO, BaseAWSProvider
from carbonsight_core.config import (
    FILE_SETTINGS,
    Config,
    config_file_is_shared,
    config_path,
    env_value,
)
from carbonsight_core.hosted import (
    HostedApi,
    HostedAuthError,
    HostedConfigError,
    HostedError,
    check_hosted,
)
from carbonsight_core.watttime import WattTimeAuthError, WattTimeClient, WattTimeError

# By URL: there is no PyPI release, and someone else could register the name.
LAUNCH_INSTALL = (
    'pip install "carbonsight[launch] @ '
    'git+https://github.com/isaacsun0813/CarbonSight.git#subdirectory=carbonsight"'
)


@dataclass(frozen=True, slots=True)
class CheckResult:
    status: Literal["ok", "missing", "invalid", "unverified"]
    message: str
    fix: str = ""


@dataclass(frozen=True, slots=True)
class Setting:
    """A config value ``setup`` may ask for. ``key`` is a ``Config`` field."""

    key: str
    prompt: str
    secret: bool = False
    needs: str = ""
    """Ask only when this ``Config`` field is set."""
    unless: str = ""
    """Do not ask when this ``Config`` field is set."""
    enough: bool = False
    """An answer makes the check's later settings unnecessary."""


class SetupCheck(Protocol):
    name: str
    required: bool
    settings: tuple[Setting, ...]

    def check(self, config: Config) -> CheckResult: ...


def _invalid(message: str, fix: str, *keys: str) -> CheckResult:
    """``invalid``, pointing at the environment when that is where the bad value comes from."""
    names = [FILE_SETTINGS[key][0] for key in keys if env_value(FILE_SETTINGS[key][0]) is not None]
    if names:
        message = f"{message} The environment sets {' and '.join(names)}, which overrides the saved setup."
        fix = f"unset or correct {' and '.join(names)}"
    return CheckResult("invalid", message, fix)


class RankingsCheck:
    name = "rankings"
    required = True
    settings = (
        Setting(
            "api_key", "CarbonSight API key (Enter to use a WattTime login)",
            secret=True, needs="api_url", unless="has_watttime_login", enough=True,
        ),
        Setting("watttime_username", "WattTime username"),
        Setting("watttime_password", "WattTime password", secret=True),
    )

    def check(self, config: Config) -> CheckResult:
        fix = (
            "Get a WattTime account (https://watttime.org), then run `carbonsight setup`. Without prompts: "
            "set WATTTIME_PASSWORD and WATTTIME_USERNAME in the environment, or pipe the password to "
            "`carbonsight setup --non-interactive --watttime-username NAME --watttime-password-stdin`. "
            "With a CarbonSight API key instead: set CARBONSIGHT_API_URL and pipe the key to "
            "`carbonsight setup --non-interactive --api-key-stdin`."
        )
        # The same order as the commands: a WattTime login wins over a key.
        if not config.has_watttime_login:
            return self._check_key(config, fix)
        try:
            WattTimeClient(config).check_login()
        except WattTimeAuthError:
            return _invalid(
                "WattTime rejected the login. It takes priority over an API key, so the login is what is wrong.",
                "Run `carbonsight setup` and enter the right WattTime username and password, or remove "
                "them to use an API key.",
                "watttime_username", "watttime_password",
            )
        except WattTimeError as err:
            return CheckResult("unverified", str(err), "Check the network, then run `carbonsight setup --check`.")
        unused = " It takes priority, so the API key is not used or checked." if config.api_key else ""
        return CheckResult("ok", f"WattTime login works.{unused}")

    def _check_key(self, config: Config, fix: str) -> CheckResult:
        if not config.api_key:
            return CheckResult("missing", "No WattTime login or API key.", fix)
        if not config.api_url:
            return CheckResult("missing", "An API key is set, but no service URL (CARBONSIGHT_API_URL).", fix)
        try:
            check_hosted(HostedApi(config.api_url, config.api_key))
        except (HostedAuthError, HostedConfigError) as err:
            return CheckResult("invalid", str(err), fix)
        except HostedError as err:
            return CheckResult("unverified", str(err), "Try `carbonsight setup --check` again later.")
        return CheckResult("ok", "API key works.")


class AwsCheck:
    name = "aws"
    required = False
    settings = ()

    def check(self, config: Config) -> CheckResult:
        fix = "Run `aws configure`, or `export AWS_PROFILE=<name>`."
        if not HAS_BOTO:
            return CheckResult("missing", "boto3 is not installed; needed to launch.", LAUNCH_INSTALL)
        try:
            found = BaseAWSProvider(config).has_credentials()
        except Exception as err:  # botocore raises many types for a broken profile
            return CheckResult("invalid", f"AWS configuration cannot be read ({type(err).__name__}).", fix)
        if not found:
            return CheckResult("missing", "No AWS credentials; needed to launch.", fix)
        return CheckResult("ok", "AWS credentials found (not checked against AWS).")


class SkyPilotCheck:
    name = "skypilot"
    required = False
    settings = ()

    def check(self, config: Config) -> CheckResult:
        if shutil.which("sky") is None:
            return CheckResult("missing", "SkyPilot is not installed; needed to launch.", LAUNCH_INSTALL)
        return CheckResult("ok", "SkyPilot is installed.")


class CheckpointBucketCheck:
    name = "checkpoint_bucket"
    required = False
    settings = (Setting("checkpoint_bucket", "S3 bucket for checkpoints (Enter to skip)"),)

    def check(self, config: Config) -> CheckResult:
        fix = (
            "Create a bucket just for checkpoints with `aws s3 mb s3://<name>`, then "
            "`carbonsight setup --non-interactive --checkpoint-bucket <name>`."
        )
        if not config.checkpoint_bucket:
            return CheckResult("missing", "No checkpoint bucket; needed only for --checkpoint.", fix)
        try:
            parse_bucket(config.checkpoint_bucket)
        except ValueError as err:
            return _invalid(str(err), fix, "checkpoint_bucket")
        return CheckResult("ok", "Checkpoint bucket is set (not checked against AWS).")


class ConfigFileCheck:
    name = "config_file"
    required = True
    settings = ()

    def check(self, config: Config) -> CheckResult:
        if config_file_is_shared():
            return CheckResult(
                "invalid", f"Other users can access {config_path()}.",
                "Run `carbonsight setup --non-interactive`.",
            )
        return CheckResult("ok", "No other user can access a saved setup.")


CHECKS: tuple[SetupCheck, ...] = (
    RankingsCheck(), AwsCheck(), SkyPilotCheck(), CheckpointBucketCheck(), ConfigFileCheck(),
)
