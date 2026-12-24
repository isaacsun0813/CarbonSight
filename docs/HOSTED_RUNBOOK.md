# Hosted service runbook

The service is not deployed. Nothing here makes it safe to expose by itself: the [security audit](https://github.com/isaacsun0813/CarbonSight/issues/41) comes first.

Run **one process**. Rate limits are kept in memory, so each extra process or replica gives every key its limits again, and a restart resets them.

## Keys

The server reads `CARBONSIGHT_API_KEYS` at startup: a JSON list, kept in the host's secret store. It holds only SHA-256 hashes. With no list, every request but `/health` gets `401`.

```json
[{"hash": "<64 hex characters>", "owner": "ana", "created": "2026-01-01", "per_minute": 30, "per_day": 500}]
```

`per_minute` and `per_day` default to 30 and 500. `expires` (optional, `YYYY-MM-DD`) is the first UTC day the key no longer works. `owner` is a label for the logs: letters, digits, spaces and `. _ @ -`.

**Create** (from `carbonsight/`, with `pip install -e ".[api]"`):

```bash
python scripts/create_api_key.py --owner ana --expires 2027-01-01
```

It prints the key once. Send it to the owner over a private channel, add the printed entry to the list, and redeploy.

**Revoke:** remove the entry and redeploy. The key stops working when the old process stops.

**Replace:** create a new key with the same owner and redeploy, so both work. Have the owner switch, then remove the old entry and redeploy.

**Shut everyone out:** set the list to `[]` and redeploy.

A list that does not parse stops startup; the error names the entry, never its contents.

## Logs

Each request logs a status and the owner label (`-` for an unknown key). Keys and hashes are never logged. More than 10 failed attempts a minute from one address get `429`; a valid key from that address still works.
