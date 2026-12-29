"""What the rented boxes cost: Vast's own charges, by box, with the run each was rented for.

    python bench/rental_ledger.py [--since 2026-12-01] > bench/rentals.tsv

Reads `vastai show invoices` (the account's charges; nothing else is kept from it) and the
instance ids `bench/rent_bench.sh` writes to runs/rentbench/<run>/log.txt. A box with no such
log was rented by hand or by another project on the same account, and is listed as such.
"""
import argparse
import collections
import datetime
import glob
import json
import os
import re
import subprocess

ap = argparse.ArgumentParser()
ap.add_argument("--since", default="2026-12-01")
ap.add_argument("--runs", default=os.path.expanduser("~/repos/chessbot-headbench/runs/rentbench"))
a = ap.parse_args()

run_of = {}
for log in glob.glob(os.path.join(a.runs, "*", "log.txt")):
    for inst in re.findall(r"instance (\d+)", open(log, errors="replace").read()):
        run_of[int(inst)] = os.path.basename(os.path.dirname(log))

rows = json.loads(subprocess.run(["vastai", "show", "invoices", "-s", a.since, "--raw"],
                                 capture_output=True, text=True, check=True).stdout)
cost, hours, day = collections.Counter(), collections.Counter(), {}
for r in rows:
    if r["type"] != "charge":
        continue
    i = r.get("instance_id")
    cost[i] += float(r["amount"] or 0)
    if "GPU" in r.get("description", ""):
        hours[i] += float(r.get("quantity") or 0)
    stamp = datetime.datetime.fromtimestamp(r["timestamp"]).strftime("%F")
    day[i] = min(day.get(i, stamp), stamp)

print("day\tinstance\trun\thours\tusd")
total = ours = 0.0
for i in sorted(cost, key=lambda i: (day[i], i)):
    run = run_of.get(i, "(no rent_bench log)")
    print(f"{day[i]}\t{i}\t{run}\t{hours[i]:.2f}\t{cost[i]:.2f}")
    total += cost[i]
    ours += cost[i] if i in run_of else 0.0
print(f"# since {a.since}: ${total:.2f} charged, ${ours:.2f} of it on boxes with a rent_bench log")
