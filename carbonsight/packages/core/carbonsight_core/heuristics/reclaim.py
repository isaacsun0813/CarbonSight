"""The time a reclaimed Spot machine is assumed to cost. Our assumptions, not measurements."""

# Saves are counted in training steps, so how long ago the last one was is unknown.
UNSAVED_WORK_HOURS = 0.25

# From the reclaim until the loop has polled it and can launch again.
RECLAIM_NOTICE_HOURS = 5.0 / 60.0
