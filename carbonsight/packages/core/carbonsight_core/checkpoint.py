"""Add checkpoint storage and the stop-signal wrapper to a SkyPilot task."""

import shlex
from dataclasses import dataclass
from pathlib import Path

SHIM_REMOTE_PATH = "/carbonsight/shim.py"
DEFAULT_CKPT_MOUNT = "/ckpt"
DEFAULT_SAVE_INTERVAL = 500


@dataclass(frozen=True, slots=True)
class Checkpoint:
    """Checkpoint settings for one launch."""

    storage: dict
    """SkyPilot storage mapping, mounted at ``/ckpt``."""
    directory: str
    save_steps: int = DEFAULT_SAVE_INTERVAL

    def apply(self, task: dict) -> dict:
        """Return a copy of ``task`` that mounts the storage and runs its ``run`` block under the shim."""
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
