"""Load config from the environment, then the config file, then defaults."""

import json
import math
import os
import re
import stat
import tempfile
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

CONFIG_PATH_ENV = "CARBONSIGHT_CONFIG"
DEFAULT_API_URL = ""  # no hosted service has an address yet

# The settings the config file can hold: key -> (environment variable, type).
FILE_SETTINGS: dict[str, tuple[str, type]] = {
    "watttime_username": ("WATTTIME_USERNAME", str),
    "watttime_password": ("WATTTIME_PASSWORD", str),
    "api_key": ("CARBONSIGHT_API_KEY", str),
    "api_url": ("CARBONSIGHT_API_URL", str),
    "checkpoint_bucket": ("CARBONSIGHT_CHECKPOINT_BUCKET", str),
    "max_cost_premium": ("CARBONSIGHT_MAX_COST_PREMIUM", float),
    "use_spot": ("CARBONSIGHT_USE_SPOT", bool),
}
_BOOL_WORDS = {"1": True, "true": True, "yes": True, "0": False, "false": False, "no": False}
_BARE_KEY = re.compile(r"[A-Za-z0-9_-]+")


class ConfigError(Exception):
    """The config file or a setting cannot be used. The message never contains a value."""


def env_value(name: str, default: str | None = None) -> str | None:
    """The environment's ``name``; a blank one, as copied from `.env.example`, is not set."""
    value = os.environ.get(name, "")
    return value if value.strip() else default


def config_path() -> Path:
    _load_dotenv_files()  # `.env` may be what names the config file
    override = env_value(CONFIG_PATH_ENV)
    return Path(override).expanduser() if override else Path.home() / ".carbonsight" / "config.toml"


def _read_config_file(path: Path) -> dict:
    try:
        return tomllib.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except OSError as err:
        raise ConfigError(f"Cannot read config file {path}: {err.strerror}.") from None
    except ValueError:  # bad TOML or encoding; the parser's message can quote the file
        raise ConfigError(f"Config file {path} is not valid TOML.") from None


def _checked(value: object, kind: type, source: str) -> object:
    """``value`` as ``kind``; ``ConfigError`` naming ``source`` if it is something else."""
    if kind is float:
        if type(value) in (int, float) and math.isfinite(value) and value >= 0:
            return float(value)
        raise ConfigError(f"{source} must be a number, 0 or more.")
    if type(value) is not kind:
        raise ConfigError(f"{source} must be {'true or false' if kind is bool else 'a string'}.")
    return value


def _from_environment(value: str, kind: type, name: str) -> object:
    if kind is str:
        return value
    if kind is bool:
        return _checked(_BOOL_WORDS.get(value.strip().lower()), bool, name)
    try:
        number = float(value)
    except ValueError:
        number = None
    return _checked(number, float, name)


def _file_settings() -> dict:
    """Each file setting that the environment or the config file provides."""
    path = config_path()
    stored = _read_config_file(path)
    settings = {}
    for key, (env_var, kind) in FILE_SETTINGS.items():
        value = env_value(env_var)
        if value is not None:
            settings[key] = _from_environment(value, kind, env_var)
        elif key in stored:
            settings[key] = _checked(stored[key], kind, f"Config file {path}: {key}")
    return settings


def config_file_is_shared() -> bool:
    """Whether other users have access to the config file."""
    path = config_path()
    return os.name == "posix" and path.is_file() and bool(path.stat().st_mode & 0o077)


def save_config(updates: dict) -> None:
    """Merge ``updates`` into the config file, which only its owner can read."""
    path = config_path()
    if path.exists() and not path.is_file():
        raise ConfigError(f"Cannot write config file {path}: not a regular file.")
    for key, value in updates.items():
        if key in FILE_SETTINGS:
            _checked(value, FILE_SETTINGS[key][1], key)
    try:
        if path.is_file() and stat.S_IMODE(path.stat().st_mode) != 0o600:
            path.chmod(0o600)
    except OSError as err:
        raise ConfigError(f"Cannot make config file {path} private: {err.strerror}.") from None
    stored = _read_config_file(path)
    merged = {**stored, **updates}
    if merged == stored:
        return
    lines = []
    for key, value in merged.items():
        if not isinstance(value, (str, int, float)):
            raise ConfigError(f"Config file {path}: {key} is not a plain value; edit the file by hand.")
        name = key if _BARE_KEY.fullmatch(key) else json.dumps(key)
        # JSON leaves DEL raw, which TOML rejects.
        text = json.dumps(value, ensure_ascii=False).replace("\x7f", "\\u007f")
        if isinstance(value, float):
            text = repr(value)  # TOML spells non-finite floats `inf` and `nan`, unlike JSON
        lines.append(f"{name} = {text}\n")
    try:
        data = "".join(lines).encode("utf-8")
        target = path.resolve()  # write through a symlink instead of replacing it
        target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        # mkstemp creates the file with mode 0600, so the secret is never readable by others.
        handle, temporary = tempfile.mkstemp(dir=target.parent, prefix=".config-")
        try:
            with os.fdopen(handle, "wb") as file:
                file.write(data)
            os.replace(temporary, target)
        finally:
            Path(temporary).unlink(missing_ok=True)
    except UnicodeError:
        raise ConfigError("A setting is not valid text.") from None
    except OSError as err:
        raise ConfigError(f"Cannot write config file {path}: {err.strerror}.") from None


def _load_dotenv_files() -> None:
    """Load `.env` from cwd and common package/repo roots if present."""
    from dotenv import load_dotenv

    load_dotenv()
    here = Path(__file__).resolve()
    for candidate in (here.parents[3] / ".env", here.parents[4] / ".env"):
        load_dotenv(candidate)


@dataclass
class Config:
    """Runtime config."""

    watttime_username: str = ""
    watttime_password: str = field(default="", repr=False)
    api_key: str = field(default="", repr=False)
    api_url: str = DEFAULT_API_URL
    carbon_provider: str = "watttime"
    use_demo_account: bool = False
    log_level: str = "INFO"
    cache_tokens: bool = True
    request_timeout: int = 15
    max_retries: int = 3
    live_aws_pricing: bool = True
    pricing_cache_ttl_seconds: int = 3600
    aws_profile: str | None = None
    checkpoint_bucket: str | None = None
    max_cost_premium: float = 0.20
    max_cost_premium_set: bool = False
    """``max_cost_premium`` came from the config file or environment."""
    use_spot: bool | None = None
    """``None`` means each command's own default."""

    @property
    def has_watttime_login(self) -> bool:
        """A WattTime login takes priority over an API key."""
        return bool(self.watttime_username and self.watttime_password)

    @classmethod
    def from_env(cls) -> "Config":
        def str_to_bool(s: str) -> bool:
            return s.strip().lower() in ("1", "true", "yes")

        settings = _file_settings()  # first: it loads `.env`
        settings["checkpoint_bucket"] = settings.get("checkpoint_bucket") or None
        settings["api_url"] = settings.get("api_url") or DEFAULT_API_URL
        return cls(
            **settings,
            max_cost_premium_set="max_cost_premium" in settings,
            carbon_provider=env_value("CARBON_PROVIDER", "watttime"),
            use_demo_account=str_to_bool(env_value("USE_DEMO_ACCOUNT", "false")),
            log_level=env_value("LOG_LEVEL", "INFO"),
            cache_tokens=str_to_bool(env_value("CACHE_TOKENS", "true")),
            request_timeout=int(env_value("REQUEST_TIMEOUT", "15")),
            max_retries=int(env_value("MAX_RETRIES", "3")),
            live_aws_pricing=str_to_bool(env_value("CARBONSIGHT_LIVE_AWS_PRICING", "true")),
            pricing_cache_ttl_seconds=int(env_value("CARBONSIGHT_PRICING_CACHE_TTL", "3600")),
            aws_profile=env_value("AWS_PROFILE"),
        )
