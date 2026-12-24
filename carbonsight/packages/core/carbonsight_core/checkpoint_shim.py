#!/usr/bin/env python3
"""Run a ``run`` block under bash and pass stop signals to every process it started.

Uploaded to the remote machine, so it uses only the standard library and Python 3.8 syntax.
"""

import os
import signal
import subprocess
import sys
import time

# The longest a signalled block may take to save. A reclaimed Spot machine can allow much less.
GRACE_SECONDS = 110
POLL_SECONDS = 0.1


def _signal_group(pgid, signum):
    # type: (int, int) -> bool
    """Signal the process group. Return False once it has no processes left."""
    try:
        os.killpg(pgid, signum)
    except (ProcessLookupError, PermissionError):  # macOS reports the latter for a dying group
        return False
    return True


def main():
    # type: () -> int
    if len(sys.argv) != 2:
        print("Usage: checkpoint_shim.py <run block>", file=sys.stderr)
        return 2
    os.makedirs(os.environ["CARBONSIGHT_CKPT_DIR"], exist_ok=True)

    proc = None
    received = []

    def forward(signum, frame):
        received.append(signum)
        if proc is not None:
            _signal_group(proc.pid, signum)

    signal.signal(signal.SIGTERM, forward)
    signal.signal(signal.SIGINT, forward)
    proc = subprocess.Popen(["bash", "-c", sys.argv[1]], start_new_session=True)
    if received:  # the signal arrived before there was a group to forward it to
        _signal_group(proc.pid, received[0])

    deadline = None
    # poll() reaps bash; an unreaped bash would keep its group alive.
    # After a signal, bash can exit while the training process is still saving.
    while proc.poll() is None or (received and _signal_group(proc.pid, 0)):
        if received:
            if deadline is None:
                deadline = time.monotonic() + GRACE_SECONDS
            elif time.monotonic() >= deadline:
                _signal_group(proc.pid, signal.SIGKILL)
                break
        time.sleep(POLL_SECONDS)
    code = proc.wait()

    if received:
        # Never 0: SkyPilot treats a managed job that exits 0 as finished and does not relaunch it.
        return 128 + received[0]
    return 128 - code if code < 0 else code


if __name__ == "__main__":
    sys.exit(main())
