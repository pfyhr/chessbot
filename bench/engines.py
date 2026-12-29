"""Where the two reference engines are.

Stockfish and Lc0 make the pool of `bench/gauntlet.sh` and the reference values of
`value_offline.py` and `move_loss.py`. A package manager replaces a binary when it
likes (Homebrew rebuilds Lc0 with every change of a library it links), and a pool
is frozen only while its engines are. So copies of our own keeping come first:
`$CHESSBOT_ENGINES`, by default `~/repos/chessbot-engines/bin`, and only then PATH.
`bench/gauntlet/README.md` says how that folder is made.

A Stockfish score becomes win/draw/loss shares through python-chess, whose model
called "sf" is whichever was newest when that python-chess was released: 1.11.2
and 2.1.0 differ by a few thousandths of value error on the same positions. `wdl`
names the model, and stops if this python-chess does not have it.
"""

from __future__ import annotations

import os
import shutil
import typing

import chess.engine

WDL_MODEL = "sf19"

HOME = os.environ.get("CHESSBOT_ENGINES", os.path.expanduser("~/repos/chessbot-engines/bin"))


def find(name: str) -> str:
    """The path of `stockfish` or `lc0`: our own copy if there is one, else the one on PATH."""
    own = os.path.join(HOME, name)
    if os.access(own, os.X_OK):
        return own
    path = shutil.which(name)
    if path is None:
        raise SystemExit(f"no {name} in {HOME} or on PATH")
    return path


def wdl(score: chess.engine.PovScore) -> chess.engine.Wdl:
    """The side to move's win/draw/loss shares by Stockfish 19's model."""
    if WDL_MODEL not in typing.get_args(chess.engine.WdlModel):
        raise SystemExit(f"python-chess {chess.__version__} has no {WDL_MODEL} model; the references "
                         "were made with 2.1.0")
    return score.relative.wdl(model=WDL_MODEL)
