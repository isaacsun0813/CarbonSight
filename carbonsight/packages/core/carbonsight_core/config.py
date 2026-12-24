"""Load config from environment; no secrets in config files."""

import os
from dataclasses import dataclass
from pathlib import Path


def _load_dotenv_files() -> None:
    """Load `.env` from cwd and common package/repo roots if present."""
    from dotenv import load_dotenv

    load_dotenv()
    here = Path(__file__).resolve()
    for candidate in (here.parents[3] / ".env", here.parents[4] / ".env"):
        load_dotenv(candidate)


@dataclass
class Config:
    """Runtime config from env."""

    watttime_username: str = ""
    watttime_password: str = ""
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

    @classmethod
    def from_env(cls) -> "Config":
        _load_dotenv_files()

        def str_to_bool(s: str) -> bool:
            return s.strip().lower() in ("1", "true", "yes")

        return cls(
            watttime_username=os.environ.get("WATTTIME_USERNAME", ""),
            watttime_password=os.environ.get("WATTTIME_PASSWORD", ""),
            carbon_provider=os.environ.get("CARBON_PROVIDER", "watttime"),
            use_demo_account=str_to_bool(os.environ.get("USE_DEMO_ACCOUNT", "false")),
            log_level=os.environ.get("LOG_LEVEL", "INFO"),
            cache_tokens=str_to_bool(os.environ.get("CACHE_TOKENS", "true")),
            request_timeout=int(os.environ.get("REQUEST_TIMEOUT", "15")),
            max_retries=int(os.environ.get("MAX_RETRIES", "3")),
            live_aws_pricing=str_to_bool(os.environ.get("CARBONSIGHT_LIVE_AWS_PRICING", "true")),
            pricing_cache_ttl_seconds=int(os.environ.get("CARBONSIGHT_PRICING_CACHE_TTL", "3600")),
            aws_profile=os.environ.get("AWS_PROFILE") or None,
            checkpoint_bucket=os.environ.get("CARBONSIGHT_CHECKPOINT_BUCKET") or None,
        )
