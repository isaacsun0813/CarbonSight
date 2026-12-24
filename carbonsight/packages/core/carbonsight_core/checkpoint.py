"""Add checkpoint storage and the stop-signal wrapper to a SkyPilot task."""

import posixpath
import re
import shlex
from dataclasses import dataclass
from pathlib import Path

SHIM_REMOTE_PATH = "/carbonsight/shim.py"
DEFAULT_CKPT_MOUNT = "/ckpt"
DEFAULT_SAVE_INTERVAL = 500

_BUCKET_NAME = re.compile(r"[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]")
_IP_ADDRESS = re.compile(r"(?:\d{1,3}\.){3}\d{1,3}")


def parse_bucket(raw: str) -> str:
    """The S3 bucket name in ``name`` or ``s3://name``; ``ValueError`` if it is not one."""
    name = raw.removeprefix("s3://").removesuffix("/")
    if "://" in name:
        raise ValueError(f"Checkpoints need an S3 bucket, not {raw!r}.")
    if "/" in name:
        raise ValueError("Use a bucket name without a path; CarbonSight adds carbonsight/<run-id>/.")
    # The last four are names SkyPilot refuses.
    if (
        not _BUCKET_NAME.fullmatch(name) or ".." in name or _IP_ADDRESS.fullmatch(name)
        or name.startswith("xn--") or name.endswith(("-s3alias", "--ol-s3"))
    ):
        raise ValueError(f"Not a valid S3 bucket name: {name!r}.")
    return name


@dataclass(frozen=True, slots=True)
class Checkpoint:
    """Checkpoint settings for one launch."""

    storage: dict
    """SkyPilot storage mapping, mounted at ``/ckpt``."""
    directory: str
    save_steps: int = DEFAULT_SAVE_INTERVAL

    @classmethod
    def for_run(cls, bucket: str, run_id: str, save_steps: int = DEFAULT_SAVE_INTERVAL) -> "Checkpoint":
        """Checkpoints for one run, in ``carbonsight/<run_id>/`` of the user's bucket."""
        return cls(
            # SkyPilot can only mount a whole bucket, so the run folder is part of the directory.
            storage={"source": f"s3://{parse_bucket(bucket)}", "mode": "MOUNT"},
            directory=f"{DEFAULT_CKPT_MOUNT}/carbonsight/{run_id}",
            save_steps=save_steps,
        )

    @property
    def uri(self) -> str:
        """Where the run's checkpoints are stored."""
        return f"{self.storage['source']}{self.directory.removeprefix(DEFAULT_CKPT_MOUNT)}/"

    def apply(self, task: dict) -> dict:
        """Return a copy of ``task`` that mounts the storage and runs its ``run`` block under the shim."""
        for path in task.get("file_mounts") or {}:
            # normpath keeps a leading "//".
            normal = re.sub(r"^//", "/", posixpath.normpath(path))
            if normal == DEFAULT_CKPT_MOUNT or normal.startswith(f"{DEFAULT_CKPT_MOUNT}/"):
                raise ValueError(f"The task already mounts {path}, and --checkpoint uses {DEFAULT_CKPT_MOUNT}.")
        return {
            **task,
            "file_mounts": {
                **(task.get("file_mounts") or {}),
                DEFAULT_CKPT_MOUNT: self.storage,
                SHIM_REMOTE_PATH: shim_local_path(),
            },
            "envs": {
                **(task.get("envs") or {}),
                "CARBONSIGHT_CKPT_DIR": self.directory,
                "CARBONSIGHT_SAVE_STEPS": str(self.save_steps),
            },
            "run": f"python3 {SHIM_REMOTE_PATH} {shlex.quote(task['run'])}",
        }


def shim_local_path() -> str:
    """Absolute path to ``checkpoint_shim.py`` within this package (for file_mounts upload)."""
    return str(Path(__file__).parent / "checkpoint_shim.py")
