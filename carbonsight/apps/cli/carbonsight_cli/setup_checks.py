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
from carbonsight_core.watttime import WattTimeAuthError, WattTimeClient, WattTimeError

LAUNCH_INSTALL = 'pip install "carbonsight[launch]"'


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
        Setting("watttime_username", "WattTime username"),
        Setting("watttime_password", "WattTime password", secret=True),
    )

    def check(self, config: Config) -> CheckResult:
        fix = (
            "Get a WattTime account (https://watttime.org), then run `carbonsight setup`. Without prompts: "
            "set WATTTIME_PASSWORD and WATTTIME_USERNAME in the environment, or pipe the password to "
            "`carbonsight setup --non-interactive --watttime-username NAME --watttime-password-stdin`."
        )
        if not config.watttime_username or not config.watttime_password:
            return CheckResult("missing", "No WattTime login.", fix)
        try:
            WattTimeClient(config).check_login()
        except WattTimeAuthError:
            return _invalid("WattTime rejected the login.", fix, "watttime_username", "watttime_password")
        except WattTimeError as err:
            return CheckResult("unverified", str(err), "Check the network, then run `carbonsight setup --check`.")
        return CheckResult("ok", "WattTime login works.")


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
