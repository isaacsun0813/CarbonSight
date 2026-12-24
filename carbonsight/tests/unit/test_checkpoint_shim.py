"""Run the real checkpoint shim against real bash and Python processes."""

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

SHIM = Path(__file__).parents[2] / "packages/core/carbonsight_core/checkpoint_shim.py"

TRAIN = """\
import os, signal, sys, time
from pathlib import Path

def save(signum, frame):
    time.sleep(0.5)
    Path("saved").write_text(f"{signum} {os.environ.get('X', '')}")
    sys.exit(0)

signal.signal(signal.SIGTERM, save)
signal.signal(signal.SIGINT, save)
Path("ready").touch()
time.sleep(60)
"""


def _shim(tmp_path: Path, block: str, command: tuple[str, ...] = (str(SHIM),)) -> subprocess.Popen:
    env = {**os.environ, "CARBONSIGHT_CKPT_DIR": str(tmp_path / "ckpt" / "run")}
    return subprocess.Popen([sys.executable, *command, block], cwd=tmp_path, env=env)


def _wait_for(path: Path) -> None:
    deadline = time.monotonic() + 20
    while not path.exists():
        assert time.monotonic() < deadline, f"{path} never appeared"
        time.sleep(0.02)


@pytest.mark.parametrize(("block", "x"), [
    ("python3 train.py", ""),
    ("X=1 python3 train.py", "1"),
    ("export X=1\npython3 train.py\n", "1"),
    ("cd . && python3 train.py", ""),
    ("export X=1\ncd app && python3 train.py\n", "1"),
    # bash dies on the signal at once, while the script is still saving
    ("python3 train.py\necho finished\n", ""),
    ("python3 train.py & wait", ""),
])
@pytest.mark.parametrize("signum", [signal.SIGTERM, signal.SIGINT])
def test_stop_signal_reaches_the_training_script(tmp_path, block, x, signum):
    workdir = tmp_path / "app" if "cd app" in block else tmp_path
    workdir.mkdir(exist_ok=True)
    (workdir / "train.py").write_text(TRAIN)
    shim = _shim(tmp_path, block)
    _wait_for(workdir / "ready")

    shim.send_signal(signum)

    assert shim.wait(timeout=20) == 128 + signum
    assert (workdir / "saved").read_text() == f"{int(signum)} {x}"


@pytest.mark.parametrize(("block", "code"), [
    ("true", 0),
    ("python3 -c 'raise SystemExit(3)'", 3),
    ('test -d "$CARBONSIGHT_CKPT_DIR"', 0),
    ("kill -KILL $$", 128 + signal.SIGKILL),
])
def test_exit_code_passes_through(tmp_path, block, code):
    assert _shim(tmp_path, block).wait(timeout=20) == code


def test_a_script_that_ignores_the_signal_is_killed(tmp_path):
    (tmp_path / "train.py").write_text(
        "import os, signal, time\nfrom pathlib import Path\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        "Path('pid').write_text(str(os.getpid()))\nPath('ready').touch()\ntime.sleep(60)\n"
    )
    short_grace = (
        "-c",
        f"import runpy, sys; main = runpy.run_path({str(SHIM)!r})['main'];"
        " main.__globals__['GRACE_SECONDS'] = 1; sys.exit(main())",
    )
    shim = _shim(tmp_path, "python3 train.py\necho finished", short_grace)
    _wait_for(tmp_path / "ready")

    shim.send_signal(signal.SIGTERM)

    assert shim.wait(timeout=20) == 128 + signal.SIGTERM
    pid = int((tmp_path / "pid").read_text())
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.05)
    pytest.fail("the training process survived")
