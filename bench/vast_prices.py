"""Record what Vast is asking for our cards right now. Run it hourly from cron.

Prices for the same card differ by a factor of three or more between hosts,
and the cheap offers come and go. A week of hourly snapshots says how low the
price gets, how often, and for how long, which is what decides whether
waiting for a cheap box and training in short bursts is worth arranging.

Each run writes one file, OUT/YYYY-MM-DDTHH.jsonl.gz: every verified,
rentable offer of each card, on-demand and interruptible, one JSON object a
line with the fields in FIELDS. Nothing is filtered here beyond that, so the
analysis can apply whatever acceptance rule it likes (reliability, network,
cores, single or multiple cards). The search needs no account.

    7 * * * *  python3 vast_prices.py --out ~/vast-prices --until 2027-01-04T09

Usage: python bench/vast_prices.py --out DIR [--until YYYY-MM-DDTHH]
"""

from __future__ import annotations

import argparse
import datetime as dt
import gzip
import json
import os
import sys
import time
import urllib.request

URL = "https://console.vast.ai/api/v0/bundles/"
CARDS = ("RTX 3090", "RTX 4090", "RTX 5090")
KINDS = ("on-demand", "bid")
PAGE = 64
FIELDS = (
    "id", "machine_id", "host_id", "gpu_name", "num_gpus", "gpu_ram", "dph_total", "min_bid",
    "storage_cost", "inet_up_cost", "inet_down_cost", "reliability2", "verification",
    "geolocation", "inet_up", "inet_down", "cpu_name", "cpu_cores", "cpu_cores_effective",
    "cpu_ghz", "cpu_ram", "cuda_max_good", "disk_space", "dlperf", "duration", "rented",
    "hosting_type",
    # The power limit the host has set on each card, as nvidia-smi reports it on the
    # box (checked on three machines). A 3090 ships at 350 W, a 5090 at 575 or 600 W;
    # hosts cap them as low as 160 W and 400 W, and a capped card is a slower card.
    "gpu_max_power", "gpu_max_temp",
)


def page(card: str, kind: str, at_least: float | None) -> list[dict]:
    body = {
        "verified": {"eq": True}, "external": {"eq": False}, "rentable": {"eq": True},
        "gpu_name": {"eq": card}, "order": [["dph_total", "asc"]], "type": kind,
        "allocated_storage": 40.0, "limit": PAGE,
    }
    if at_least is not None:
        body["dph_total"] = {"gte": at_least}
    req = urllib.request.Request(
        URL, json.dumps(body).encode(),
        {"Content-Type": "application/json", "User-Agent": "price-snapshot/1"})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.load(r)["offers"]
        except (OSError, ValueError, KeyError):
            if attempt == 2:
                raise
            time.sleep(20)


def offers(card: str, kind: str) -> list[dict]:
    """Every offer, cheapest first. Without an account a search returns at
    most PAGE offers, so this walks up the price: each call asks for what
    costs at least as much as the dearest offer seen so far."""
    seen, floor = {}, None
    for _ in range(100):
        got = page(card, kind, floor)
        seen.update((o["id"], o) for o in got)
        if len(got) < PAGE:
            break
        top = got[-1]["dph_total"]
        # A whole page at one price would ask the same question again.
        floor = top if floor is None or top > floor else floor + 1e-4
    return sorted(seen.values(), key=lambda o: o["dph_total"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--until", default=None, help="do nothing from this local hour on")
    a = ap.parse_args()
    now = dt.datetime.now()
    if a.until and now >= dt.datetime.fromisoformat(a.until):
        return
    out = os.path.expanduser(a.out)
    os.makedirs(out, exist_ok=True)
    rows, failed = [], []
    for card in CARDS:
        for kind in KINDS:
            try:
                got = offers(card, kind)
            except Exception as e:  # one card failing should not lose the others
                failed.append(f"{card} {kind}: {e}")
                continue
            rows += [{"card": card, "kind": kind, **{k: o.get(k) for k in FIELDS}} for o in got]
    stamp = now.strftime("%Y-%m-%dT%H")
    tmp = os.path.join(out, f".{stamp}.tmp")
    with gzip.open(tmp, "wt") as f:
        f.write(json.dumps({"time": now.astimezone().isoformat(timespec="seconds"),
                            "rows": len(rows), "failed": failed}) + "\n")
        for r in rows:
            f.write(json.dumps(r, separators=(",", ":")) + "\n")
    os.replace(tmp, os.path.join(out, f"{stamp}.jsonl.gz"))
    print(f"{stamp} {len(rows)} offers" + (f"; FAILED {failed}" if failed else ""))
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
