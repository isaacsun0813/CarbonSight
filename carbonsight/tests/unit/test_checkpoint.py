"""Checkpoint task changes, the CLI options, and the launch mode they run under."""

import copy
import shlex
from pathlib import Path

import pytest
import yaml
from carbonsight_cli.main import app
from carbonsight_core.checkpoint import SHIM_REMOTE_PATH, Checkpoint, shim_local_path
from typer.main import get_command


def test_apply_keeps_the_run_block_and_leaves_the_task_alone():
    block = """export X="a b"\ncd app && python train.py --name 'it''s' $X\n  echo "$SKYPILOT_NODE_RANK"\n"""
    task = {"name": "t", "setup": "pip install x", "envs": {"A": "1"}, "file_mounts": {"/data": "s3://d"}, "run": block}
    before = copy.deepcopy(task)
    storage = {"name": "carbonsight-ckpt-t", "mode": "MOUNT"}

    patched = yaml.safe_load(yaml.dump(Checkpoint(storage=storage, directory="/ckpt", save_steps=7).apply(task)))

    assert shlex.split(patched["run"]) == ["python3", SHIM_REMOTE_PATH, block]
    assert patched["setup"] == "pip install x"
    assert patched["file_mounts"] == {"/data": "s3://d", "/ckpt": storage, SHIM_REMOTE_PATH: shim_local_path()}
    assert patched["envs"] == {"A": "1", "CARBONSIGHT_CKPT_DIR": "/ckpt", "CARBONSIGHT_SAVE_STEPS": "7"}
    assert task == before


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
