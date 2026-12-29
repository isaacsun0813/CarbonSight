"""Finding S3 data in a task, and reading where it is and how big."""

from types import SimpleNamespace

import httpx
import pytest
from carbonsight_core.cloud.aws import s3_data
from carbonsight_core.cloud.aws.s3_data import S3DataReader
from carbonsight_core.config import Config
from carbonsight_core.job_data import s3_paths


@pytest.mark.parametrize(("task", "paths"), [
    ({"file_mounts": {"/d": "s3://b/a"}}, ["s3://b/a"]),
    ({"file_mounts": {"/d": {"source": "s3://b", "mode": "MOUNT"}}}, ["s3://b"]),
    ({"setup": "aws s3 sync s3://b/set /data"}, ["s3://b/set"]),
    ({"run": "python t.py --data=s3://b/run"}, ["s3://b/run"]),
    ({"envs": {"BUCKET": "b", "N": 3}, "run": "python t.py s3://$BUCKET/x/${N}"}, ["s3://b/x/3"]),
    ({"run": "python t.py s3://$UNSET/x"}, []),
    ({"run": "python t.py s3://b/x/$UNSET"}, ["s3://b/x/"]),
    ({"run": "aws s3 sync --exclude '*.tmp' s3://b/in /d && aws s3 cp --region us-east-1 /d s3://b/out"},
     ["s3://b/in"]),
    ({"run": "aws s3 cp s3://b/in \\\n  s3://b/out"}, ["s3://b/in"]),
    ({"run": "python t.py s3://b/shards/part-*.tar s3://c/{0..9}"}, ["s3://b/shards/", "s3://c/"]),
    ({"run": "python t.py s3://b/a/deep s3://b/a s3://b/ab s3://b/a"}, ["s3://b/a", "s3://b/ab"]),
    ({"run": "python -c \"load('s3://b/code')\"  # s3://b/comment"}, ["s3://b/code"]),
    ({"run": "python t.py hf://org/set gs://b/x https://example.com/y"}, []),
])
def test_s3_paths(task, paths):
    assert s3_paths(task) == paths


def test_extra_paths_are_listed():
    assert s3_paths({}, ["s3://ckpts/carbonsight/abc/"]) == ["s3://ckpts/carbonsight/abc/"]


def _reader(handler=lambda request: httpx.Response(403), client=None) -> S3DataReader:
    reader = S3DataReader(Config(), http=httpx.Client(transport=httpx.MockTransport(handler)))
    reader._clients["s3:eu-west-1"] = client
    return reader


def test_the_region_is_read_from_a_refusal():
    def handler(request):
        assert request.method == "HEAD" and request.url.path == "/my.bucket"
        return httpx.Response(403, headers={"x-amz-bucket-region": "eu-west-1"})

    assert _reader(handler).bucket_region("my.bucket") == "eu-west-1"


def test_a_missing_bucket_has_no_region():
    assert _reader(lambda request: httpx.Response(404)).bucket_region("b") is None


def _client(*pages):
    remaining = iter(pages)
    return SimpleNamespace(pages=remaining, list_objects_v2=lambda **kwargs: next(remaining))


def _page(*objects, more=False):
    return {
        "Contents": [{"Key": key, "Size": size} for key, size in objects],
        "IsTruncated": more, "NextContinuationToken": "next",
    }


def test_pages_add_up_without_the_neighbouring_folder():
    client = _client(_page(("data/a", 1024**3), more=True), _page(("data/b", 1024**3), ("data2/c", 5)))
    size = _reader(client=client).size_gb("b", "data", "eu-west-1")
    assert (size.gb, size.partial) == (2.0, False)


def test_listing_stops_at_the_cap(monkeypatch):
    monkeypatch.setattr(s3_data, "MAX_OBJECTS", 1)
    size = _reader(client=_client(_page(("a", 1024**3), more=True))).size_gb("b", "", "eu-west-1")
    assert (size.gb, size.partial) == (1.0, True)


def test_neighbouring_files_count_toward_the_cap(monkeypatch):
    monkeypatch.setattr(s3_data, "MAX_OBJECTS", 1)
    client = _client(_page(("data2/a", 5), more=True), _page(("data/b", 5)))
    assert _reader(client=client).size_gb("b", "data", "eu-west-1") is None
    assert next(client.pages, None) is not None


def test_a_refused_or_empty_listing_is_unknown():
    def refused(**kwargs):
        raise RuntimeError("AccessDenied")

    denied = SimpleNamespace(list_objects_v2=refused)
    assert _reader(client=denied).size_gb("b", "", "eu-west-1") is None
    assert _reader(client=_client(_page())).size_gb("b", "", "eu-west-1") is None
