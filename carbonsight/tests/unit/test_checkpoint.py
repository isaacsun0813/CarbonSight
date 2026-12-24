"""Checkpoint task changes, the CLI options, and the launch mode they run under."""

import copy
import shlex
from pathlib import Path

import pytest
import yaml
from carbonsight_cli.main import app
from carbonsight_core.checkpoint import (
    SHIM_REMOTE_PATH,
    Checkpoint,
    parse_bucket,
    shim_local_path,
)
from carbonsight_core.config import Config
from typer.main import get_command


def test_apply_keeps_the_run_block_and_leaves_the_task_alone():
    block = """export X="a b"\ncd app && python train.py --name 'it''s' $X\n  echo "$SKYPILOT_NODE_RANK"\n"""
    task = {"name": "t", "setup": "pip install x", "envs": {"A": "1"}, "file_mounts": {"/data": "s3://d"}, "run": block}
    before = copy.deepcopy(task)
    patched = yaml.safe_load(yaml.dump(Checkpoint.for_run("my-ckpts", "abc", 7).apply(task)))

    assert shlex.split(patched["run"]) == ["python3", SHIM_REMOTE_PATH, block]
    assert patched["setup"] == "pip install x"
    assert patched["file_mounts"] == {
        "/data": "s3://d",
        "/ckpt": {"source": "s3://my-ckpts", "mode": "MOUNT"},
        SHIM_REMOTE_PATH: shim_local_path(),
    }
    assert patched["envs"] == {"A": "1", "CARBONSIGHT_CKPT_DIR": "/ckpt/carbonsight/abc", "CARBONSIGHT_SAVE_STEPS": "7"}
    assert task == before


@pytest.mark.parametrize("raw", ["my.ckpt-1", "s3://my.ckpt-1", "s3://my.ckpt-1/"])
def test_parse_bucket_accepts_a_name_or_uri(raw):
    assert parse_bucket(raw) == "my.ckpt-1"


@pytest.mark.parametrize(("raw", "message"), [
    ("MyBucket", "Not a valid"),
    ("ab", "Not a valid"),
    ("a" * 64, "Not a valid"),
    ("a..b", "Not a valid"),
    ("-abc", "Not a valid"),
    ("192.168.5.4", "Not a valid"),
    ("xn--bucket", "Not a valid"),
    ("bucket-s3alias", "Not a valid"),
    ("bucket--ol-s3", "Not a valid"),
    ("s3://bucket/path", "without a path"),
    ("gs://bucket", "need an S3 bucket"),
])
def test_parse_bucket_rejects(raw, message):
    with pytest.raises(ValueError, match=message):
        parse_bucket(raw)


def test_bucket_comes_from_the_environment(monkeypatch):
    monkeypatch.setenv("CARBONSIGHT_CHECKPOINT_BUCKET", "from-env")
    assert Config.from_env().checkpoint_bucket == "from-env"


def test_shim_local_path_points_to_the_shim():
    assert Path(shim_local_path()).is_file()


# ---------------------------------------------------------------------------
# CLI wiring smoke (--help only, no HTTP)
# ---------------------------------------------------------------------------

def _command_option_names(command_name: str) -> set[str]:
    """Option flag strings (including --no-* forms) exposed by a top-level CLI command.

    Introspects the registered Click command instead of parsing Rich-rendered
    --help text: help wraps option names by terminal width and renders differently
    across typer/rich versions, which made these substring assertions flaky in CI.
    """
    command = get_command(app).commands[command_name]
    names: set[str] = set()
    for param in command.params:
        names.update(getattr(param, "opts", []) or [])
        names.update(getattr(param, "secondary_opts", []) or [])
    return names


@pytest.fixture(scope="module")
def repo() -> Path:
    return Path(__file__).resolve().parents[2]


class TestCheckpointCliWiring:
    def test_run_exposes_checkpoint_options(self) -> None:
        opts = _command_option_names("run")
        assert "--checkpoint" in opts
        assert "--no-checkpoint" in opts
        assert "--checkpoint-bucket" in opts
        assert "--checkpoint-interval" in opts

    def test_train_exposes_checkpoint_options(self) -> None:
        opts = _command_option_names("train")
        assert "--checkpoint" in opts
        assert "--no-checkpoint" in opts
        assert "--checkpoint-bucket" in opts
        assert "--checkpoint-interval" in opts
