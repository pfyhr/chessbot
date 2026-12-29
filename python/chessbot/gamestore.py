"""Games stored as moves, replayed into training positions on demand.

A position costs ~150 bytes here instead of the ~29 KB of float16 planes,
policy and masks the self-play replay buffer holds: the store keeps the start
FEN, the policy index of each move played, a sparse policy over the legal
moves, and the value targets. `chessbot_core.replay_packed` rebuilds every
position of a game (history and repetition planes included) as bitboards in
one call, and the device expands them with `pipeline.unpack_obs`.

A shard is a directory of .npy files, memory-mapped on read:

- `fens`        (G,)     start FEN per game
- `game_off`    (G+1,)   position offsets; game g has positions [off[g], off[g+1])
- `played`      (P-G,)   policy index of the move played from each position
                         but a game's last; game g's run starts at off[g] - g
- `pol_off`     (P+1,)   sparse policy offsets per position
- `pol_idx`     (E,)     our policy index of each legal move (uint16)
- `pol_p`       (E,)     its target probability (float16)
- `wdl`         (P, 3)   game result, side to move, as win/draw/loss
- `search_wdl`  (P, 3)   the search's root value at that position, same form

A shard of lines (`write_lines`) has one more file, `line_off` (G+1,). There a
game is a line of moves that ends in the one position worth training on: a
position next to a game, say, labelled by a teacher. `played[line_off[g]:
line_off[g+1]]` is the whole line, the game holds one position in `game_off`
and the per-position fields, and replaying keeps only the line's end.
"""

from __future__ import annotations

import os
import shutil
import sys
import time
from dataclasses import dataclass

import numpy as np

import chessbot_core as core

FIELDS = ("fens", "game_off", "played", "pol_off", "pol_idx", "pol_p", "wdl", "search_wdl")


@dataclass
class Game:
    fen: str
    played: np.ndarray      # (P-1,) uint16
    pol_off: np.ndarray     # (P+1,) int64, local
    pol_idx: np.ndarray     # (E,) uint16
    pol_p: np.ndarray       # (E,) float16
    wdl: np.ndarray         # (P, 3) float16
    search_wdl: np.ndarray  # (P, 3) float16


def write_shard(path: str, games: list[Game]) -> None:
    """Write atomically: a shard directory either exists whole or not at all."""
    tmp = path + ".tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    sizes = np.array([len(g.wdl) for g in games], np.int64)
    game_off = np.zeros(len(games) + 1, np.int64)
    np.cumsum(sizes, out=game_off[1:])
    pol_off = [np.zeros(1, np.int64)]
    base = 0
    for g in games:
        pol_off.append(g.pol_off[1:] + base)
        base += int(g.pol_off[-1])
    cat = lambda xs, dt, shape=(0,): np.concatenate(xs).astype(dt) if xs else np.zeros(shape, dt)
    arrays = {
        "fens": np.array([g.fen for g in games]),
        "game_off": game_off,
        "played": cat([g.played for g in games], np.uint16),
        "pol_off": np.concatenate(pol_off),
        "pol_idx": cat([g.pol_idx for g in games], np.uint16),
        "pol_p": cat([g.pol_p for g in games], np.float16),
        "wdl": cat([g.wdl for g in games], np.float16, (0, 3)),
        "search_wdl": cat([g.search_wdl for g in games], np.float16, (0, 3)),
    }
    for k, v in arrays.items():
        np.save(os.path.join(tmp, k + ".npy"), v)
    shutil.rmtree(path, ignore_errors=True)
    os.rename(tmp, path)


def write_lines(path: str, fens, lines: list[np.ndarray], pol_idx: list[np.ndarray],
                pol_p: list[np.ndarray], wdl: np.ndarray, search_wdl: np.ndarray | None = None) -> None:
    """A shard of lines: line g is `lines[g]` played from `fens[g]`, and the
    targets given are for the position it ends in. Written atomically."""
    tmp = path + ".tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    n = len(lines)
    off = lambda xs: np.concatenate([[0], np.cumsum([len(x) for x in xs])]).astype(np.int64)
    cat = lambda xs, dt: np.concatenate(xs).astype(dt) if xs else np.zeros(0, dt)
    wdl = np.asarray(wdl, np.float16).reshape(n, 3)
    arrays = {
        "fens": np.array(list(fens)),
        "game_off": np.arange(n + 1, dtype=np.int64),
        "line_off": off(lines),
        "played": cat(lines, np.uint16),
        "pol_off": off(pol_idx),
        "pol_idx": cat(pol_idx, np.uint16),
        "pol_p": cat(pol_p, np.float16),
        "wdl": wdl,
        "search_wdl": wdl if search_wdl is None else np.asarray(search_wdl, np.float16).reshape(n, 3),
    }
    for k, v in arrays.items():
        np.save(os.path.join(tmp, k + ".npy"), v)
    shutil.rmtree(path, ignore_errors=True)
    os.rename(tmp, path)


class Shard:
    def __init__(self, path: str):
        self.path = path
        for k in FIELDS:
            mode = None if k == "fens" else "r"
            setattr(self, k, np.load(os.path.join(path, k + ".npy"), mmap_mode=mode))
        lines = os.path.join(path, "line_off.npy")
        self.line_off = np.load(lines, mmap_mode="r") if os.path.exists(lines) else None
        self.games = len(self.fens)
        self.positions = int(self.game_off[-1])

    def game(self, g: int) -> tuple[str, np.ndarray, int, int]:
        """Start FEN, the moves to replay, and the game's rows [lo, hi) in the
        per-position fields: the last hi - lo positions of the replay."""
        lo, hi = int(self.game_off[g]), int(self.game_off[g + 1])
        if self.line_off is None:
            played = np.asarray(self.played[lo - g: hi - g - 1])
        else:
            played = np.asarray(self.played[int(self.line_off[g]): int(self.line_off[g + 1])])
        return str(self.fens[g]), played, lo, hi


def open_shards(roots: list[str], skip: set[str] | frozenset = frozenset(),
                allow_empty: bool = False) -> list[Shard]:
    """Open every shard under `roots`, except paths in `skip`.

    Each shard holds one file descriptor per memory-mapped field (Python's mmap
    keeps a dup of the fd), so a rescan must not re-open what is already open.
    """
    out = []
    for root in roots:
        if os.path.exists(os.path.join(root, "game_off.npy")):
            if root not in skip:
                out.append(Shard(root))
            continue
        for name in sorted(os.listdir(root)):
            p = os.path.join(root, name)
            if (p not in skip and not name.endswith(".tmp")
                    and os.path.exists(os.path.join(p, "game_off.npy"))):
                out.append(Shard(p))
    if not out and not allow_empty:
        raise FileNotFoundError(f"no shards under {roots}")
    return out


class Sampler:
    """A shuffle buffer of replayed positions.

    Whole games go in (consecutive positions are near-duplicates, so they are
    scattered over random slots), and each batch drawn is paid for by replaying
    about as many new positions as it took out. At the default 500k slots the
    buffer is ~1 GB and a position is drawn about once before it is replaced.

    `width` caps the stored legal moves per position. Real games almost never
    exceed it; when one does, the lowest-probability moves are dropped.
    """

    def __init__(self, shards: list[Shard], capacity: int = 500_000, width: int = 128,
                 seed: int = 0):
        self.shards = shards
        self.rng = np.random.default_rng(seed)
        self.cap, self.width = capacity, width
        c = core.Position().encode().shape[0]
        self.bits = np.zeros((capacity, c), np.uint64)
        self.scale = np.zeros((capacity, c), np.float32)
        self.idx = np.zeros((capacity, width), np.uint16)
        self.p = np.zeros((capacity, width), np.float16)
        self.wdl = np.zeros((capacity, 3), np.float16)
        self.swdl = np.zeros((capacity, 3), np.float16)
        self._reweight()
        self.filled = 0
        self.truncated = 0
        self.replayed = 0
        while self.filled < capacity:
            self._add_game(fill=True)

    def _reweight(self) -> None:
        weights = np.array([s.games for s in self.shards], np.float64)
        self.shard_p = weights / weights.sum()

    def add_shards(self, shards: list[Shard]) -> int:
        """Take on shards that appeared since the sampler was built (e.g. a
        conversion running alongside training). Returns how many were new."""
        known = {s.path for s in self.shards}
        new = [s for s in shards if s.path not in known]
        if new:
            self.shards = self.shards + new
            self._reweight()
        return len(new)

    def _pick(self) -> tuple[Shard, int]:
        s = self.shards[self.rng.choice(len(self.shards), p=self.shard_p)]
        return s, int(self.rng.integers(s.games))

    def _add_game(self, fill: bool = False) -> int:
        s, g = self._pick()
        fen, played, lo, hi = s.game(g)
        bits, scale = core.replay_packed(fen, played)
        n = hi - lo
        bits, scale = bits[len(bits) - n:], scale[len(scale) - n:]  # all of a game, the end of a line
        if fill:
            k = min(n, self.cap - self.filled)
            slots = np.arange(self.filled, self.filled + k)
            self.filled += k
            n = k
        else:
            slots = self.rng.integers(self.cap, size=n)
        self.bits[slots] = bits[:n]
        self.scale[slots] = scale[:n]
        self.wdl[slots] = s.wdl[lo:lo + n]
        self.swdl[slots] = s.search_wdl[lo:lo + n]
        self.idx[slots] = 0
        self.p[slots] = 0
        off = np.asarray(s.pol_off[lo:lo + n + 1])
        e_idx = np.asarray(s.pol_idx[off[0]:off[-1]])
        e_p = np.asarray(s.pol_p[off[0]:off[-1]])
        for j in range(n):
            a, b = off[j] - off[0], off[j + 1] - off[0]
            if b - a > self.width:
                keep = np.argsort(-e_p[a:b].astype(np.float32))[: self.width] + a
                self.truncated += 1
                self.idx[slots[j]] = e_idx[keep]
                self.p[slots[j]] = e_p[keep]
            else:
                self.idx[slots[j], : b - a] = e_idx[a:b]
                self.p[slots[j], : b - a] = e_p[a:b]
        self.replayed += n
        return n

    def batch_raw(self, n: int) -> dict[str, np.ndarray]:
        """A batch in the storage dtypes: half the bytes to ship between processes."""
        rows = self.rng.integers(self.cap, size=n)
        out = {
            "bits": self.bits[rows], "scale": self.scale[rows], "idx": self.idx[rows],
            "p": self.p[rows], "wdl": self.wdl[rows], "search_wdl": self.swdl[rows],
        }
        added = 0
        while added < n:
            added += self._add_game()
        return out

    def batch(self, n: int) -> dict[str, np.ndarray]:
        return widen(self.batch_raw(n))


def widen(raw: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Storage dtypes -> the dtypes the trainer moves to the device."""
    return {
        "bits": raw["bits"].view(np.int64),
        "scale": raw["scale"],
        "idx": raw["idx"].astype(np.int64),
        "p": raw["p"].astype(np.float32),
        "wdl": raw["wdl"].astype(np.float32),
        "search_wdl": raw["search_wdl"].astype(np.float32),
    }


class StreamSampler(Sampler):
    """One pass over a growing, ordered list of shards.

    `stream_dir/order.txt` names shard directories (relative to stream_dir), one
    per line, in the order to read them; something else (a relay) may append to
    it and copy shards in while training runs. Each game is drawn exactly once:
    a window of `window` shards is open at a time, games are taken from a
    random permutation of each, and a shard that runs out is closed and its
    name appended to `consumed-<part>.txt`, so the relay can delete it.

    `part=(k, n)` takes every n-th line starting at k, so n worker processes
    read disjoint data. Shards already listed in a consumed file are skipped,
    which is what makes a restart resume rather than repeat.
    """

    def __init__(self, stream_dir: str, window: int = 4, capacity: int = 500_000,
                 width: int = 128, seed: int = 0, part: tuple[int, int] = (0, 1),
                 poll: float = 10.0):
        self.dir, self.window_n, self.part, self.poll = stream_dir, window, part, poll
        self.win: list[list] = []          # [shard, permutation, cursor]
        self.order: list[str] = []
        self.next_line = 0
        self.consumed_path = os.path.join(stream_dir, f"consumed-{part[0]}.txt")
        self.done = set()
        for name in os.listdir(stream_dir):
            if name.startswith("consumed-"):
                self.done |= set(open(os.path.join(stream_dir, name)).read().split())
        self.games_read = 0
        self.stalled_s = 0.0
        super().__init__([], capacity=capacity, width=width, seed=seed + 7919 * part[0])

    def _reweight(self) -> None:
        pass

    def _reread_order(self) -> None:
        path = os.path.join(self.dir, "order.txt")
        if os.path.exists(path):
            self.order = open(path).read().split()

    def _open_next(self) -> bool:
        k, n = self.part
        while True:
            if self.next_line >= len(self.order):
                self._reread_order()
                if self.next_line >= len(self.order):
                    return False
            i = self.next_line
            self.next_line += 1
            name = self.order[i]
            if i % n != k or name in self.done:
                continue
            path = os.path.join(self.dir, name)
            if not os.path.exists(os.path.join(path, "game_off.npy")):
                # Listed before it finished copying: come back to this line later.
                self.next_line = i
                return False
            shard = Shard(path)
            self.win.append([shard, self.rng.permutation(shard.games), 0])
            return True

    def _pick(self) -> tuple[Shard, int]:
        while len(self.win) < self.window_n and self._open_next():
            pass
        while not self.win:
            t = time.time()
            time.sleep(self.poll)
            self.stalled_s += time.time() - t
            print(f"stream part {self.part}: waiting for shards ({self.stalled_s:.0f}s so far)",
                  file=sys.stderr, flush=True)
            while len(self.win) < self.window_n and self._open_next():
                pass
        left = np.array([len(w[1]) - w[2] for w in self.win], np.float64)
        i = int(self.rng.choice(len(self.win), p=left / left.sum()))
        w = self.win[i]
        g = int(w[1][w[2]])
        w[2] += 1
        self.games_read += 1
        if w[2] == len(w[1]):
            self.win.pop(i)
            name = os.path.relpath(w[0].path, self.dir)
            self.done.add(name)
            with open(self.consumed_path, "a") as f:
                f.write(name + "\n")
        return w[0], g
