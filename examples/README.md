# Examples

[`skypilot/`](skypilot/) has a SkyPilot task, [`train.yaml`](skypilot/train.yaml), and a stand-in training script, [`train_stub.py`](skypilot/train_stub.py).

After [installing](../README.md#install) and [setting up](../README.md#rank-your-own-job), from the repository root:

```bash
carbonsight advise --yaml examples/skypilot/train.yaml
carbonsight train examples/skypilot/train_stub.py
carbonsight run examples/skypilot/train.yaml --dry-run
```

CarbonSight reads `resources`, `duration` and `carbonsight` from the YAML, not your Python file. To use your own job, change `run` and `resources`.

`train_stub.py` also shows checkpointing with `run --checkpoint --checkpoint-bucket NAME`: it saves to `CARBONSIGHT_CKPT_DIR` every 10 epochs and resumes from that file. Saving when interrupted is best effort.

Launching bills your AWS account. Read [what gets created](../README.md#what-gets-created-and-how-to-clean-up) first.
