"""What the moves a net picks cost, by Stockfish's count.

    python bench/move_loss.py VAL_SHARD NAME=CHECKPOINT [NAME=CHECKPOINT ...]
        [--count 1000] [--nodes 0 800] [--sf-nodes 40000] [--cache FILE] [--workers 2]

A match of 200 games places two nets within about ±39 Elo of each other, and a
match is the only thing that said whether a training arm plays better. This
asks a narrower question of many more moves. On each position every net picks
its move, and Stockfish says what the move gives up:

    nodes 0   the policy's first choice
    nodes N   the move a PUCT search of N nodes plays (8 leaves a call, no
              noise: the search the gauntlet's engine runs at fixed nodes)

Stockfish searches the position once freely and once for each move picked,
with the root held to that move, `--sf-nodes` each, and its win/draw/loss
model turns each score into an expected score for the side to move. A move's
loss is the best of those less its own, so it is zero for the best move found
and never negative.

Two sets of positions, from the games of a held-out shard:

    game      a position of the game
    one off   that position after one legal move chosen at random: the side
              to move has usually been handed something, and has to take it

The table gives, per net and node count, the mean loss in points per hundred
moves, the share of moves that lose more than 0.1, and the difference to the
first net named on the same positions with a 95 % interval from resampling
them. Stockfish's values and each net's picks (by the checkpoint file's hash)
are kept in `--cache`, so a net added later costs only its own searches and is
scored on exactly the same positions.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
from concurrent.futures import ThreadPoolExecutor

import chess
import chess.engine
import numpy as np
import torch

import chessbot_core as core
import engines
from chessbot import gamestore
from chessbot.net import net_from_checkpoint, wdl_to_scalar

from value_offline import forward, game_positions, live

SETS = ("game", "one off")


def positions_of(shard, count: int, seed: int) -> dict[str, list]:
    """`count` game positions and, for each, the position one random move on."""
    rng = random.Random(seed)
    sets: dict[str, list] = {name: [] for name in SETS}
    for pos in game_positions(shard, rng):
        one = pos.after(rng.choice(pos.legal_moves()))
        if len(pos.legal_moves()) < 2 or not live(one) or len(one.legal_moves()) < 2:
            continue
        sets["game"].append(pos)
        sets["one off"].append(one)
        if len(sets["game"]) == count:
            return sets
    raise AssertionError("unreachable: the source never ends")


@torch.no_grad()
def picks(net, positions, device, nodes: int, at_once: int = 256) -> list[str]:
    """The move the net plays on each position: its first choice, or a search's."""
    if nodes == 0:
        logits, _ = forward(net, positions, device)
        return [max(p.legal_moves(), key=lambda m: row[p.policy_index(m)])
                for p, row in zip(positions, logits)]
    out: list[str] = []
    for i in range(0, len(positions), at_once):
        search = core.ChessSearch(positions[i:i + at_once], sims=nodes, root_noise=False,
                                  leaves=8, puct=True)
        while (obs := search.next_batch()) is not None:
            logits, wdl = net(torch.from_numpy(np.asarray(obs)).to(device))
            search.submit(np.ascontiguousarray(logits.float().cpu().numpy()),
                          np.ascontiguousarray(wdl_to_scalar(wdl.float()).cpu().numpy().astype(np.float32)))
        out.extend(search.moves())
    return out


class Reference:
    """Stockfish's expected score of a position, freely or with the root held to one move."""

    def __init__(self, nodes: int, path: str | None, workers: int):
        self.nodes, self.path, self.workers = nodes, path, workers
        self.known: dict = {}  # Stockfish's values, and the nets' picks
        if path and os.path.exists(path):
            self.known = json.load(open(path))
        self.name = None

    def fill(self, wanted: list[tuple[str, str]]) -> None:
        """Value every (fen, move or '') pair not yet known."""
        todo = sorted({w for w in wanted if self.key(*w) not in self.known})
        if not todo:
            return
        shares = [todo[k::self.workers] for k in range(self.workers)]

        def work(share):
            sf = chess.engine.SimpleEngine.popen_uci(engines.find("stockfish"))
            sf.configure({"Threads": 1, "Hash": 64})
            self.name = sf.id.get("name", "Stockfish")
            got = {}
            for fen, move in share:
                board = chess.Board(fen)
                held = [board.parse_uci(move)] if move else None
                info = sf.analyse(board, chess.engine.Limit(nodes=self.nodes), root_moves=held)
                got[self.key(fen, move)] = engines.wdl(info["score"]).expectation()
            sf.quit()
            return got

        with ThreadPoolExecutor(self.workers) as pool:
            for got in pool.map(work, shares):
                self.known.update(got)
        self.save()

    def save(self) -> None:
        if self.path:
            json.dump(self.known, open(self.path + ".tmp", "w"))
            os.replace(self.path + ".tmp", self.path)

    def key(self, fen: str, move: str) -> str:
        return f"{self.nodes} {fen} {move}"

    def __call__(self, fen: str, move: str = "") -> float:
        return self.known[self.key(fen, move)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("val")
    ap.add_argument("nets", nargs="+", help="NAME=CHECKPOINT; the first is what the others are compared with")
    ap.add_argument("--count", type=int, default=1000)
    ap.add_argument("--nodes", type=int, nargs="+", default=[0, 800])
    ap.add_argument("--sf-nodes", type=int, default=40_000)
    ap.add_argument("--cache", default=None, help="a JSON file of Stockfish's values, read and added to")
    ap.add_argument("--workers", type=int, default=2, help="Stockfish processes")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()

    device = a.device or ("mps" if torch.backends.mps.is_available() else (
        "cuda" if torch.cuda.is_available() else "cpu"))
    sets = positions_of(gamestore.open_shards([a.val])[0], a.count, a.seed)
    fens = {name: [p.fen() for p in ps] for name, ps in sets.items()}

    ref = Reference(a.sf_nodes, a.cache, a.workers)
    picked: dict[tuple[str, int, str], list[str]] = {}
    for spec in a.nets:
        label, path = spec.split("=", 1)
        mark = hashlib.sha256(open(path, "rb").read()).hexdigest()[:16]
        net = None
        for nodes in a.nodes:
            for name, ps in sets.items():
                keys = [f"pick {mark} {nodes} {f}" for f in fens[name]]
                if not all(k in ref.known for k in keys):
                    if net is None:
                        net, _ = net_from_checkpoint(path, core.OBS_PLANES, (8, 8), core.POLICY_LEN, device)
                        net.eval()
                    ref.known.update(zip(keys, picks(net, ps, device, nodes)))
                picked[label, nodes, name] = [ref.known[k] for k in keys]
        del net
        ref.save()

    wanted = [(f, "") for fs in fens.values() for f in fs]
    wanted += [(f, m) for (_, _, name), moves in picked.items() for f, m in zip(fens[name], moves)]
    ref.fill(wanted)

    # The best known for each position: Stockfish's free search and every move valued there.
    best = {name: np.array([ref(f) for f in fs]) for name, fs in fens.items()}
    for (_, _, name), moves in picked.items():
        best[name] = np.maximum(best[name], [ref(f, m) for f, m in zip(fens[name], moves)])

    print(f"{a.count} positions a set from {a.val}; reference {ref.name or 'Stockfish (cached)'} "
          f"at {a.sf_nodes} nodes")
    print("loss: points per 100 moves; in brackets the share of moves losing more than 0.1; "
          "then the difference to the first net, with a 95 % interval")
    boot = np.random.default_rng(a.seed)
    first = a.nets[0].split("=", 1)[0]
    print(f"{'net':16s}{'nodes':>6s}" + "".join(f"{n:>44s}" for n in SETS))
    for nodes in a.nodes:
        for spec in a.nets:
            label = spec.split("=", 1)[0]
            cells = []
            for name in SETS:
                loss = best[name] - [ref(f, m) for f, m in zip(fens[name], picked[label, nodes, name])]
                base = best[name] - [ref(f, m) for f, m in zip(fens[name], picked[first, nodes, name])]
                cell = f"{100 * loss.mean():.2f} ({100 * (loss > 0.1).mean():.1f} %)"
                if label != first:
                    d = 100 * (loss - base)
                    means = d[boot.integers(len(d), size=(2000, len(d)))].mean(axis=1)
                    lo, hi = np.percentile(means, [2.5, 97.5])
                    cell += f" {d.mean():+.2f} [{lo:+.2f}, {hi:+.2f}]"
                cells.append(cell)
            print(f"{label:16s}{nodes:>6d}" + "".join(f"{c:>44s}" for c in cells), flush=True)


if __name__ == "__main__":
    main()
