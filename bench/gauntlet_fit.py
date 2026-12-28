"""Ratings from a gauntlet: one logistic fit over the pool, then a net against it.

    python bench/gauntlet_fit.py pool bench/gauntlet/pool.tsv
    python bench/gauntlet_fit.py rate bench/gauntlet/pool.tsv bench/gauntlet/runs/A2-g1@800.tsv

A results file has one pairing a line: `a b wins draws losses`, counted for `a`.
Lines that start with `#` are notes.

The model is the usual one: the expected score of `a` against `b` is
`1 / (1 + 10 ** ((r_b - r_a) / 400))`, a draw counting half. `pool` fits every
member's rating at once from the round robin, with the anchor at zero. `rate` holds
those fixed and fits one number for the net.

Errors are 95 % and come from the spread of the game results (a draw is less noisy
than a win and a loss), not from the model's own variance. `rate` leaves the pool's
ratings out of its error: that part is the same for every net rated against the
pool, so it cancels when two nets are compared.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np

ANCHOR = "lc0-96x8@800"
C = math.log(10) / 400
Z95 = 1.959964

Row = tuple[str, str, int, int, int]


def read(path: str | Path) -> list[Row]:
    rows: list[Row] = []
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        a, b, w, d, l = line.split()
        rows.append((a, b, int(w), int(d), int(l)))
    return rows


def expected(ra: float, rb: float) -> float:
    return 1 / (1 + 10 ** ((rb - ra) / 400))


def spread(w: int, d: int, l: int) -> float:
    """Variance of one game's score in this pairing."""
    n = w + d + l
    mean = (w + d / 2) / n
    return (w + d / 4) / n - mean * mean


def fit_pool(rows: list[Row], anchor: str = ANCHOR) -> tuple[dict[str, float], dict[str, float]]:
    """Ratings of every name in `rows`, the anchor at zero, with 95 % errors."""
    names = sorted({n for a, b, *_ in rows for n in (a, b)})
    if anchor not in names:
        raise ValueError(f"the anchor {anchor} is not in the results")
    for name in names:
        won = sum(w + d / 2 if a == name else l + d / 2
                  for a, b, w, d, l in rows if name in (a, b))
        played = sum(w + d + l for a, b, w, d, l in rows if name in (a, b))
        if won in (0, played):
            raise ValueError(f"{name} scored {won:g} of {played}: no rating fits")
    free = [n for n in names if n != anchor]
    at = {n: i for i, n in enumerate(free)}
    r = np.zeros(len(free))

    def rating(name: str) -> float:
        return 0.0 if name == anchor else float(r[at[name]])

    def sums() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        grad = np.zeros(len(free))
        info = np.zeros((len(free), len(free)))
        noise = np.zeros((len(free), len(free)))
        for a, b, w, d, l in rows:
            n = w + d + l
            e = expected(rating(a), rating(b))
            side = np.zeros(len(free))
            if a != anchor:
                side[at[a]] = 1
            if b != anchor:
                side[at[b]] = -1
            grad += C * (w + d / 2 - n * e) * side
            info += C * C * n * e * (1 - e) * np.outer(side, side)
            noise += C * C * n * spread(w, d, l) * np.outer(side, side)
        return grad, info, noise

    for _ in range(200):
        grad, info, _ = sums()
        step = np.linalg.solve(info, grad)
        r += np.clip(step, -200, 200)
        if np.abs(step).max() < 1e-7:
            break
    else:
        raise RuntimeError("the pool fit did not settle")
    _, info, noise = sums()
    inv = np.linalg.inv(info)
    cov = inv @ noise @ inv
    ratings = {n: rating(n) for n in names}
    errors = {n: 0.0 if n == anchor else Z95 * math.sqrt(cov[at[n], at[n]]) for n in names}
    return ratings, errors


def rate(rows: list[Row], pool: dict[str, float]) -> tuple[float, float]:
    """The rating of the one name in `rows` that is not in the pool, and its 95 % error."""
    games = []
    for a, b, w, d, l in rows:
        if b in pool and a not in pool:
            games.append((pool[b], w, d, l))
        elif a in pool and b not in pool:
            games.append((pool[a], l, d, w))
        else:
            raise ValueError(f"{a} against {b}: one of the two has to be in the pool")
    won = sum(w + d / 2 for _, w, d, _ in games)
    played = sum(w + d + l for _, w, d, l in games)
    if won in (0, played):
        raise ValueError(f"scored {won:g} of {played}: no rating fits")
    r = 0.0
    for _ in range(200):
        grad = info = 0.0
        for opp, w, d, l in games:
            n = w + d + l
            e = expected(r, opp)
            grad += C * (w + d / 2 - n * e)
            info += C * C * n * e * (1 - e)
        step = max(-200.0, min(200.0, grad / info))
        r += step
        if abs(step) < 1e-7:
            break
    else:
        raise RuntimeError("the fit did not settle")
    info = sum(C * C * (w + d + l) * expected(r, opp) * (1 - expected(r, opp))
               for opp, w, d, l in games)
    noise = sum(C * C * (w + d + l) * spread(w, d, l) for _, w, d, l in games)
    return r, Z95 * math.sqrt(noise) / info


def elo_of(score: float) -> float:
    score = min(max(score, 1e-4), 1 - 1e-4)
    return -400 * math.log10(1 / score - 1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("what", choices=("pool", "rate"))
    ap.add_argument("pool", help="the pool's round robin")
    ap.add_argument("net", nargs="?", help="the net's games against the pool (rate)")
    ap.add_argument("--anchor", default=ANCHOR)
    args = ap.parse_args()

    ratings, errors = fit_pool(read(args.pool), args.anchor)
    if args.what == "pool":
        print(f"{'member':<16}{'rating':>8}{'±':>6}{'games':>7}{'score':>8}")
        rows = read(args.pool)
        for name in sorted(ratings, key=ratings.get):
            n = sum(w + d + l for a, b, w, d, l in rows if name in (a, b))
            s = sum(w + d / 2 if a == name else l + d / 2
                    for a, b, w, d, l in rows if name in (a, b))
            print(f"{name:<16}{ratings[name]:>8.0f}{errors[name]:>6.0f}{n:>7}{100 * s / n:>7.1f}%")
        return

    if not args.net:
        ap.error("rate needs the net's results file")
    rows = read(args.net)
    r, err = rate(rows, ratings)
    print(f"{'against':<16}{'rating':>8}{'games':>7}{'score':>8}{'fit':>8}{'alone':>8}")
    for a, b, w, d, l in rows:
        opp, w, l = (b, w, l) if b in ratings else (a, l, w)
        n = w + d + l
        s = (w + d / 2) / n
        print(f"{opp:<16}{ratings[opp]:>8.0f}{n:>7}{100 * s:>7.1f}%"
              f"{100 * expected(r, ratings[opp]):>7.1f}%{ratings[opp] + elo_of(s):>8.0f}")
    total = sum(w + d + l for _, _, w, d, l in rows)
    print(f"rating {r:.0f} ± {err:.0f} over {total} games (zero is {args.anchor})")


if __name__ == "__main__":
    main()
