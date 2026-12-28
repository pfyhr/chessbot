"""Scores of a fastchess round robin from its log: each engine against the field, and pair by pair."""
import math, re, sys, collections
games = collections.defaultdict(list)   # engine -> list of points
pairs = collections.defaultdict(lambda: [0, 0.0])
for line in open(sys.argv[1]):
    m = re.match(r"Finished game \d+ \((.+) vs (.+)\): (\S+)", line)
    if not m: continue
    a, b, r = m.groups()
    pa = {"1-0": 1.0, "0-1": 0.0, "1/2-1/2": 0.5}.get(r)
    if pa is None: continue
    games[a].append(pa); games[b].append(1 - pa)
    for x, y, p in ((a, b, pa), (b, a, 1 - pa)):
        pairs[(x, y)][0] += 1; pairs[(x, y)][1] += p
def elo(s): return -400 * math.log10(1 / s - 1) if 0 < s < 1 else float("nan")
names = sorted(games, key=lambda n: -sum(games[n]) / len(games[n]))
print(f"{sum(len(v) for v in games.values()) // 2} games")
for n in names:
    v = games[n]; s = sum(v) / len(v)
    sd = math.sqrt(sum((x - s) ** 2 for x in v) / len(v) / len(v))
    lo, hi = elo(max(1e-3, s - 1.96 * sd)), elo(min(1 - 1e-3, s + 1.96 * sd))
    print(f"  {n:14s} {len(v):3d} games  {100*s:5.1f} %  Elo vs field {elo(s):+5.0f}  ({lo:+.0f} to {hi:+.0f})")
print("pairs (row scores against column, %):")
print(" " * 16 + "".join(f"{n[:12]:>13s}" for n in names))
for a in names:
    print(f"  {a:14s}" + "".join(f"{(100*pairs[(a,b)][1]/pairs[(a,b)][0]):12.0f} " if pairs[(a, b)][0] else " " * 13 for b in names))
