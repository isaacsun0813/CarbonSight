"""Rebuild the packaged GPU price file from AWS's public price list. No credentials needed."""

import argparse
import csv
import io
import json
import sys
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path
from urllib.request import urlopen

PACKAGE = Path(__file__).resolve().parents[1] / "packages" / "core" / "carbonsight_core"
SOURCE_URL = "https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonEC2/current/{region}/index.csv"
PREAMBLE_LINES = 5
# The list gives a GPU count but no GPU name.
FAMILY_GPUS = {
    "g4dn": "T4", "g5": "A10G", "g6": "L4", "g6e": "L40S", "p4d": "A100", "p4de": "A100-80GB",
    "p5": "H100", "p5e": "H200", "p5en": "H200", "p6-b200": "B200",
}
# MarketOption drops the $0 Capacity Block rows.
WANTED = {
    "TermType": "OnDemand", "Operating System": "Linux", "Tenancy": "Shared",
    "CapacityStatus": "Used", "Pre Installed S/W": "NA", "MarketOption": "OnDemand",
    "Location Type": "AWS Region", "Unit": "Hrs",
}


def parse_price_list(lines: Iterable[str]) -> tuple[str, dict[str, dict]]:
    """Return the publication date and the GPU instances priced in one region's list."""
    lines = iter(lines)
    published = None
    for _ in range(PREAMBLE_LINES):
        row = next(csv.reader([next(lines)]))
        if row[0] == "Publication Date":
            published = row[1]
    if published is None:
        raise ValueError("price list has no publication date")
    instances: dict[str, dict] = {}
    for row in csv.DictReader(lines):
        if any(row[column] != value for column, value in WANTED.items()):
            continue
        name = row["Instance Type"]
        gpu = FAMILY_GPUS.get(name.split(".")[0])
        price = float(row["PricePerUnit"] or 0)
        if gpu is None or price <= 0:
            continue
        instance = {
            "gpu": gpu,
            "gpus": int(row["GPU"]),
            "vcpus": int(row["vCPU"]),
            "memory_gib": float(row["Memory"].removesuffix(" GiB").replace(",", "")),
            "price": price,
        }
        if instances.setdefault(name, instance) != instance:
            raise ValueError(f"conflicting rows for {name}")
    return published, instances


def build_price_file(regions: Iterable[tuple[str, Iterable[str]]]) -> dict:
    """Merge per-region lists. Raises rather than produce a file with silent gaps."""
    instances: dict[str, dict] = {}
    published: list[str] = []
    for region, lines in regions:
        date, rows = parse_price_list(lines)
        if not rows:
            raise ValueError(f"no GPU prices for {region}")
        published.append(date)
        for name, row in rows.items():
            price = row.pop("price")
            entry = instances.setdefault(name, {**row, "usd_per_hour": {}})
            entry["usd_per_hour"][region] = price
    missing = FAMILY_GPUS.keys() - {name.split(".")[0] for name in instances}
    if missing:
        raise ValueError(f"families missing from the price list: {', '.join(sorted(missing))}")
    return {
        "as_of": min(published),
        "source_url": SOURCE_URL,
        "instances": dict(sorted(instances.items())),
    }


def seed_regions() -> list[str]:
    payload = json.loads((PACKAGE / "mapping" / "seed_registry.json").read_text())
    return [entry["region_code"] for entry in payload["regions"] if entry["provider"] == "aws"]


@contextmanager
def price_list(region: str, source_dir: Path | None) -> Iterator[Iterable[str]]:
    """One region's list as a line stream; the files are too large to load whole."""
    if source_dir is not None:
        with (source_dir / f"{region}.csv").open(encoding="utf-8", newline="") as lines:
            yield lines
    else:
        with urlopen(SOURCE_URL.format(region=region), timeout=300) as response:
            yield io.TextIOWrapper(response, encoding="utf-8", newline="")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, help="read <region>.csv files already downloaded")
    parser.add_argument("--output", type=Path, default=PACKAGE / "cloud" / "aws" / "gpu_prices.json")
    args = parser.parse_args(argv)

    def regions() -> Iterator[tuple[str, Iterable[str]]]:
        for region in seed_regions():
            print(f"reading {region}", file=sys.stderr)
            with price_list(region, args.source_dir) as lines:
                yield region, lines

    document = build_price_file(regions())
    args.output.write_text(json.dumps(document, indent=1) + "\n")


if __name__ == "__main__":
    main()
