"""Create an API key: prints the key once, and the entry to add to CARBONSIGHT_API_KEYS."""

import argparse
import secrets
from datetime import UTC, date, datetime

from carbonsight_api.auth import ApiKey, hash_key


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--owner", required=True, help="Who the key is for; this label is logged.")
    parser.add_argument(
        "--expires", type=date.fromisoformat, help="First day (YYYY-MM-DD, UTC) it no longer works.",
    )
    args = parser.parse_args()

    key = f"cs_{secrets.token_urlsafe(32)}"
    entry = ApiKey(
        hash=hash_key(key), owner=args.owner, created=datetime.now(UTC).date(), expires=args.expires,
    )
    print(f"Key (shown only now; send it to the owner privately):\n{key}\n")
    print(f"Add this entry to the CARBONSIGHT_API_KEYS list:\n{entry.model_dump_json(exclude_none=True)}")


if __name__ == "__main__":
    main()
