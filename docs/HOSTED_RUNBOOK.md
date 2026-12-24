# Hosted service runbook

The service is not deployed. Nothing here makes it safe to expose by itself: the [security audit](https://github.com/isaacsun0813/CarbonSight/issues/41) comes first.

Run **one process**, one replica. Forecasts and rate limits are kept in memory, so each extra process or replica fetches from WattTime again and gives every key its limits again, and a restart resets the limits.

## Before anything is public

1. WattTime's written permission to serve what the API returns: rankings, kg estimates and their ranges.
2. The checklist in the [security audit](https://github.com/isaacsun0813/CarbonSight/issues/41), all of it.

The API never returns WattTime's forecast values, but **a kg estimate can be worked back to an approximate MOER**: divide it by the job's energy, which follows from the GPU, size and duration in the request. Rounding to two significant figures blurs one answer; many requests with slightly different jobs can narrow it further, up to the key's limits. If the permission covers rankings only, the kg fields have to be removed first.

## Running it

| Setting | What it is |
| --- | --- |
| `WATTTIME_USERNAME`, `WATTTIME_PASSWORD` | A WattTime account used only by this service |
| `CARBONSIGHT_API_KEYS` | The key list below |
| `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY` | Optional price identity; without it the packaged price list is used |
| `FORWARDED_ALLOW_IPS` | The proxy's address, as the server sees it |

Keep all of them in the host's secret store and pass them as environment variables, never in the image or the repo. Turn on MFA for the host, the registry and the WattTime account, and set a spending cap.

- **HTTPS only.** The container serves plain HTTP, so put it behind a proxy that terminates TLS and refuses or redirects HTTP. Do not publish port 8000.
- **The proxy must time out slow or silent requests and limit connections per address.** The server handles 32 connections at once and waits on silent ones, so 32 of them block everyone.
- **Restart with a delay or a limit.** Every start fetches all forecasts from WattTime again, so a crash loop spends the quota. Compose stops for good after 5 failed restarts in total, even if they are months apart, so alert when the service is down and start it again by hand.
- **Set `FORWARDED_ALLOW_IPS`** to that proxy. Otherwise every caller appears to come from the proxy's address and they share one failed-attempt limit. `*` is safe only if nothing but the proxy can reach the port, and the proxy replaces any `X-Forwarded-For` the caller sent.
- Run it as `infra/docker/docker-compose.yml` does: read-only filesystem, `tmpfs` on `/tmp`, all capabilities dropped, `no-new-privileges`, a memory limit. Compose reads the price identity from `CARBONSIGHT_PRICE_AWS_ACCESS_KEY_ID` and `CARBONSIGHT_PRICE_AWS_SECRET_ACCESS_KEY`, so your own AWS login is not passed in.

### Price identity

Use an AWS identity in an account of its own with only this policy:

```json
{
  "Version": "2012-10-17",
  "Statement": [{
    "Effect": "Allow",
    "Action": ["pricing:GetProducts", "ec2:DescribeSpotPriceHistory", "ec2:DescribeRegions"],
    "Resource": "*"
  }]
}
```

A region that is disabled in this identity's account shows as `no AWS price` and is not ranked, so enable every region you want ranked. A job whose instance has no live price in any region is ranked on the packaged list.

Any AWS error switches every region to the packaged price list until a later refresh succeeds; each response names its price source.

## Deploy and roll back

From `carbonsight/`:

```bash
docker build -f infra/docker/Dockerfile.api -t <registry>/carbonsight-api:<version> .
docker push <registry>/carbonsight-api:<version>
```

Deploy the digest the push prints (`<registry>/carbonsight-api@sha256:…`), not the tag, and write it down. Check `/health` and then `/v1/ready`. To **roll back**, deploy the previous digest.

To **shut access off fast**, stop the service. To keep it running but refuse everyone, empty the key list (below).

## WattTime login

To **rotate** it: change the password at WattTime, update the secret, redeploy, and check that `/v1/ready` answers `200`. Forecasts live in memory, so the new process has none until its first fetch succeeds.

## Alerts

Set these up on the host:

- `/health` does not answer.
- `/v1/ready` (it needs a key) is not `200`.
- A log line `forecasts current=…` at `ERROR`, or at `WARNING` for several passes. A `WARNING` means a grid failed or the login did (`WattTimeAuthError`: act at once). Forecasts stop being served an hour after WattTime issued them.
- A log line `refresh failed`.
- A burst of `401` or `429` for one owner.
- A `prices` warning.

## Updating dependencies and the base image

From `carbonsight/`:

```bash
uv pip compile pyproject.toml infra/docker/build.in --extra api --extra aws --generate-hashes \
  --universal --python-version 3.11 --upgrade \
  --custom-compile-command 'see docs/HOSTED_RUNBOOK.md' -o infra/docker/requirements.txt
docker buildx imagetools inspect python:3.11-slim   # the digest for Dockerfile.api
```

CI builds the image and runs `pip-audit` on the locked list.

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
