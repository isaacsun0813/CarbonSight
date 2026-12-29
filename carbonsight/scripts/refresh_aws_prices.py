"""Rebuild the packaged price files from AWS's public price list. No credentials needed."""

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
TRANSFER_URL = "https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AWSDataTransfer/current/index.csv"
PREAMBLE_LINES = 5
# A blank "Cross-Region DT Type" leaves out the dearer Multipath Resilience rows.
TRANSFER_WANTED = {
    "TermType": "OnDemand", "Transfer Type": "InterRegion Outbound", "Unit": "GB",
    "From Location Type": "AWS Region", "To Location Type": "AWS Region",
    "Cross-Region DT Type": "",
}
# A Local Zone that the list files as a region.
NOT_A_REGION = "us-west-2-lax-1"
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


def publication_date(lines: Iterator[str]) -> str:
    """Read the lines above the CSV header."""
    published = None
    for _ in range(PREAMBLE_LINES):
        row = next(csv.reader([next(lines)]))
        if row[0] == "Publication Date":
            published = row[1]
    if published is None:
        raise ValueError("price list has no publication date")
    return published


def parse_price_list(lines: Iterable[str]) -> tuple[str, dict[str, dict]]:
    """Return the publication date and the GPU instances priced in one region's list."""
    lines = iter(lines)
    published = publication_date(lines)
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


def build_transfer_file(lines: Iterable[str], destinations: Iterable[str]) -> dict:
    """Price per GB from every AWS region. Raises on a conflict or a gap between ``destinations``."""
    lines = iter(lines)
    published = publication_date(lines)
    destinations = set(destinations)
    prices: dict[str, dict[str, float]] = {}
    for row in csv.DictReader(lines):
        if any(row[column] != value for column, value in TRANSFER_WANTED.items()):
            continue
        source, destination = row["From Region Code"], row["To Region Code"]
        if source == NOT_A_REGION or destination not in destinations:
            continue
        price = float(row["PricePerUnit"])
        if prices.setdefault(source, {}).setdefault(destination, price) != price:
            raise ValueError(f"conflicting prices from {source} to {destination}")
    missing = [
        f"{source} to {destination}"
        for source in sorted(destinations)
        for destination in sorted(destinations - {source})
        if destination not in prices.get(source, {})
    ]
    if missing:
        raise ValueError(f"no transfer price for: {', '.join(missing[:5])}")
    return {
        "as_of": published,
        "source_url": TRANSFER_URL,
        "usd_per_gb": {source: dict(sorted(prices[source].items())) for source in sorted(prices)},
    }


def transfer_json(document: dict) -> str:
    """One line per source region, so that a price change is easy to read in a diff."""
    prices = document["usd_per_gb"]
    rows = ",\n".join(f"  {json.dumps(source)}: {json.dumps(prices[source])}" for source in prices)
    head = json.dumps({**document, "usd_per_gb": {}}, indent=1)
    return head.replace('"usd_per_gb": {}', f'"usd_per_gb": {{\n{rows}\n }}') + "\n"


def seed_regions() -> list[str]:
    payload = json.loads((PACKAGE / "mapping" / "seed_registry.json").read_text())
    return [entry["region_code"] for entry in payload["regions"] if entry["provider"] == "aws"]


@contextmanager
def price_list(url: str, filename: str, source_dir: Path | None) -> Iterator[Iterable[str]]:
    """One price list as a line stream; the files are too large to load whole."""
    if source_dir is not None:
        with (source_dir / filename).open(encoding="utf-8", newline="") as lines:
            yield lines
    else:
        with urlopen(url, timeout=300) as response:
            yield io.TextIOWrapper(response, encoding="utf-8", newline="")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-dir", type=Path,
        help="read <region>.csv and dt.csv (data transfer) files already downloaded",
    )
    parser.add_argument("--output", type=Path, default=PACKAGE / "cloud" / "aws" / "gpu_prices.json")
    args = parser.parse_args(argv)

    def regions() -> Iterator[tuple[str, Iterable[str]]]:
        for region in seed_regions():
            print(f"reading {region}", file=sys.stderr)
            url = SOURCE_URL.format(region=region)
            with price_list(url, f"{region}.csv", args.source_dir) as lines:
                yield region, lines

    document = build_price_file(regions())
    args.output.write_text(json.dumps(document, indent=1) + "\n")
    print("reading data transfer prices", file=sys.stderr)
    with price_list(TRANSFER_URL, "dt.csv", args.source_dir) as lines:
        document = build_transfer_file(lines, seed_regions())
    args.output.with_name("transfer_prices.json").write_text(transfer_json(document))


if __name__ == "__main__":
    main()
