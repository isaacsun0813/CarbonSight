"""API keys and rate limits. Only SHA-256 hashes of keys are stored; memory holds the counters."""

import hashlib
import hmac
import logging
import math
import time
from collections import OrderedDict
from collections.abc import Callable, Sequence
from datetime import UTC, date, datetime

from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

MAX_KEY_LENGTH = 128
MAX_TRACKED = 10_000
FAILED_ATTEMPTS_PER_MINUTE = 10

logger = logging.getLogger(__name__)


class ApiKey(BaseModel):
    model_config = ConfigDict(extra="forbid")

    hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    owner: str = Field(pattern=r"^[A-Za-z0-9 ._@-]{1,64}$")
    created: date
    expires: date | None = None
    """The first UTC day on which the key no longer works."""
    per_minute: int = Field(30, gt=0)
    per_day: int = Field(500, gt=0)


def hash_key(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


def load_keys(text: str) -> list[ApiKey]:
    """Parse the JSON list of keys. Errors never include what was in it."""
    if not text.strip():
        return []
    try:
        keys = TypeAdapter(list[ApiKey]).validate_json(text)
    except ValidationError as err:
        location = err.errors()[0]["loc"]
        entry = f" (entry {location[0] + 1})" if location and isinstance(location[0], int) else ""
        raise ValueError(f"CARBONSIGHT_API_KEYS is not a valid list of keys{entry}.") from None
    if len({key.hash for key in keys}) != len(keys):
        raise ValueError("CARBONSIGHT_API_KEYS lists the same hash twice.")
    return keys


class RateLimiter:
    """``limit`` attempts per name in each window of ``seconds``."""

    def __init__(
        self, limit: int, seconds: float, clock: Callable[[], float] = time.monotonic,
        max_entries: int = MAX_TRACKED,
    ) -> None:
        self._limit = limit
        self._seconds = seconds
        self._clock = clock
        self._max_entries = max_entries
        # name -> (window start, attempts), oldest window first
        self._windows: OrderedDict[str, tuple[float, int]] = OrderedDict()

    def retry_after(self, name: str) -> int | None:
        """Count one attempt; if it is over the limit, the seconds to wait."""
        now = self._clock()
        start, count = self._windows.get(name, (now, 0))
        if now - start >= self._seconds:
            del self._windows[name]
            start, count = now, 0
        if name not in self._windows and len(self._windows) >= self._max_entries:
            self._windows.popitem(last=False)
        self._windows[name] = (start, count + 1)
        if count < self._limit:
            return None
        return max(1, math.ceil(start + self._seconds - now))


class Authenticator:
    """Not thread-safe: call it from the event loop only."""

    def __init__(self, keys: Sequence[ApiKey], clock: Callable[[], float] = time.monotonic) -> None:
        self._keys = tuple(keys)
        self._limits = {
            key.hash: (
                RateLimiter(key.per_minute, 60, clock),
                RateLimiter(key.per_day, 86_400, clock),
            )
            for key in self._keys
        }
        self._failures = RateLimiter(FAILED_ATTEMPTS_PER_MINUTE, 60, clock)

    def authorize(self, authorization: str | None, ip: str) -> JSONResponse | str:
        """The key's owner to let the request through, else the 401 or 429 to send."""
        key = self._match(authorization)
        if key is None:
            wait = self._failures.retry_after(ip)
            if wait is not None:
                return _too_many("-", wait)
            logger.warning("refused status=401 owner=-")
            return JSONResponse(
                {"detail": "Invalid or missing API key."}, status_code=401,
                headers={"WWW-Authenticate": "Bearer"},
            )
        # A request refused by the minute limit does not use up the day's allowance.
        for limiter in self._limits[key.hash]:
            wait = limiter.retry_after(key.hash)
            if wait is not None:
                return _too_many(key.owner, wait)
        return key.owner

    def _match(self, authorization: str | None) -> ApiKey | None:
        scheme, _, sent = (authorization or "").partition(" ")
        if scheme.lower() != "bearer" or not 0 < len(sent) <= MAX_KEY_LENGTH:
            return None
        digest = hash_key(sent)
        match = None
        # Every hash is compared, so timing does not show which one matched.
        for key in self._keys:
            if hmac.compare_digest(key.hash, digest):
                match = key
        if match is None or (match.expires and datetime.now(UTC).date() >= match.expires):
            return None
        return match


def _too_many(owner: str, wait: int) -> JSONResponse:
    logger.warning("refused status=429 owner=%s", owner)
    return JSONResponse(
        {"detail": "Rate limit exceeded. Try again later."}, status_code=429,
        headers={"Retry-After": str(wait)},
    )
