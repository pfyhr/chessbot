"""Make a match book: a fixed sample of the positions a PGN opening book ends in.

    python -I bench/make_book.py 8moves_v3.pgn bench/openings-8moves-4000.epd

Each game in the PGN is one opening; its last position is one line of the book.
Lines are the first four FEN fields, as fastchess reads them with `format=epd`.
Positions are deduplicated, a seeded sample is drawn, and the sample is written
sorted, so the same PGN gives the same file.

The book in the repository comes from `8moves_v3.pgn` in
https://github.com/official-stockfish/books (CC0 1.0), commit 37751b0, zip sha256
7e1e9dd118b4bb97d8a8b5b8a790c86e21f8509d59a27d2883767d94477be02e: 34,700 openings of
eight moves a side.
"""

from __future__ import annotations

import argparse
import random

import chess
import chess.pgn


def positions(pgn_path: str) -> list[str]:
    seen: dict[str, None] = {}
    with open(pgn_path, encoding="utf-8", errors="replace") as fh:
        while (game := chess.pgn.read_game(fh)) is not None:
            if game.errors:
                continue
            board = game.end().board()
            if board.is_game_over():
                continue
            seen.setdefault(" ".join(board.fen().split()[:4]))
    return list(seen)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("pgn")
    ap.add_argument("out")
    ap.add_argument("--lines", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=20261228)
    args = ap.parse_args()

    pool = positions(args.pgn)
    sample = sorted(random.Random(args.seed).sample(pool, min(args.lines, len(pool))))
    with open(args.out, "w", encoding="utf-8") as fh:
        fh.write("\n".join(sample) + "\n")
    print(f"{len(pool)} distinct positions, {len(sample)} written to {args.out}")


if __name__ == "__main__":
    main()
