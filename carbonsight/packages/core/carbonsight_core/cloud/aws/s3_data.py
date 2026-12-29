"""Read where a job's S3 data is and how big it is. A failed read is "unknown", never zero."""

from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime

import httpx

from carbonsight_core.cloud.aws.base import BaseAWSProvider
from carbonsight_core.config import Config
from carbonsight_core.heuristics.data_transfer import BYTES_PER_GB

MAX_OBJECTS = 20_000


@dataclass(frozen=True, slots=True)
class FolderSize:
    gb: float
    partial: bool
    """True when listing stopped at ``MAX_OBJECTS``, so ``gb`` is a lower bound."""


@dataclass(frozen=True, slots=True)
class LastSave:
    time_utc: datetime | None
    """When the newest file landed, by S3's clock; None when the folder has no files."""


class S3DataReader(BaseAWSProvider):
    def __init__(self, config: Config | None = None, *, http: httpx.Client | None = None) -> None:
        super().__init__(config)
        self._http = http or httpx.Client(timeout=5)

    def bucket_region(self, bucket: str) -> str | None:
        """S3 names the region even when it refuses an anonymous request:
        https://docs.aws.amazon.com/AmazonS3/latest/API/API_HeadBucket.html
        """
        try:
            # Path style, so that a bucket name with dots still matches the certificate.
            response = self._http.head(f"https://s3.us-east-1.amazonaws.com/{bucket}")
        except (httpx.HTTPError, httpx.InvalidURL):
            return None
        return response.headers.get("x-amz-bucket-region")

    def _pages(self, bucket: str, prefix: str, region: str) -> Iterator[tuple[list[dict], bool]]:
        """Each page's objects, and whether more follow it. Stops at ``MAX_OBJECTS``."""
        client = self._client("s3", region)
        listed = 0
        page: dict = {}
        while True:
            response = client.list_objects_v2(Bucket=bucket, Prefix=prefix, **page)
            contents = response.get("Contents", [])
            listed += len(contents)
            more = bool(response.get("IsTruncated"))
            yield contents, more
            if not more or listed >= MAX_OBJECTS:
                return
            page = {"ContinuationToken": response["NextContinuationToken"]}

    def size_gb(self, bucket: str, prefix: str, region: str) -> FolderSize | None:
        """The size of the file or folder at ``prefix``, using the user's AWS login."""
        total = count = 0
        partial = False
        try:
            for contents, partial in self._pages(bucket, prefix, region):
                for item in contents:
                    # A listing of "data" also returns "data2/...".
                    if not prefix or prefix.endswith("/") or item["Key"] == prefix or item["Key"].startswith(f"{prefix}/"):
                        total += item["Size"]
                        count += 1
        except Exception:
            return None
        # No files usually means a wrong path or an output folder, not data of size zero.
        return FolderSize(total / BYTES_PER_GB, partial) if count else None

    def last_save(self, bucket: str, prefix: str) -> LastSave | None:
        """The newest write under the folder ``prefix``; None when it cannot be told."""
        region = self.bucket_region(bucket)
        if region is None:
            return None
        written: list[datetime] = []
        more = False
        try:
            for contents, more in self._pages(bucket, prefix, region):
                # A key ending in "/" marks a directory, which is made before anything is saved.
                written += [item["LastModified"] for item in contents if not item["Key"].endswith("/")]
        except Exception:
            return None
        # Cut short, the newest file may be among those not listed.
        return None if more else LastSave(max(written, default=None))
