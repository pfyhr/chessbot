"""Value accuracy on game positions and on the positions next to them.

    python bench/value_offline.py VAL_SHARD CHECKPOINT LC0_NET.onnx [--count 1200] [--sf-nodes 40000]

A search spends most of its leaves on moves the game did not play. For each
game position sampled from a held-out shard this takes four positions:

    game        the position itself
    alternative after one of our net's second to fifth choices there (by
                prior): the moves a PUCT search tries next to its first
    one off     after one legal move chosen at random
    two off     after two

and asks Stockfish for a reference value of each: fixed nodes, its own
win/draw/loss model, as P(win) - P(loss) for the side to move. Our net and an
Lc0 net (`chessbot.lc0_net.Lc0Module`) are scored against that reference by
mean squared error and correlation. The last line is the difference of the two
errors with a 95 % interval from resampling the positions.

Positions where the game is over are skipped, with their whole group.

`--search N [N ...]` adds a row for our net with a search on top: the root value
of a PUCT search of N nodes from each position (8 leaves a call, no noise). It
says what our own search would be worth as the teacher of these positions.
"""

from __future__ import annotations

import argparse
import random

import chess
import chess.engine
import numpy as np
import torch

import chessbot_core as core
import engines
from chessbot import gamestore
from chessbot.lc0_net import Lc0Module
from chessbot.net import net_from_checkpoint, wdl_to_scalar

SETS = ("game", "alternative", "one off", "two off")


def live(pos) -> bool:
    return pos.outcome() is None and bool(pos.legal_moves())


def game_positions(shard, rng):
    """Positions from random games of `shard`, at a random ply past the tenth."""
    while True:
        fen, played, _, _ = shard.game(rng.randrange(shard.games))
        if len(played) < 30:
            continue
        pos = core.Position.from_fen(fen) if fen else core.Position()
        for i in range(rng.randrange(10, len(played) - 4)):
            legal = {pos.policy_index(m): m for m in pos.legal_moves()}
            if int(played[i]) not in legal:
                break
            pos = pos.after(legal[int(played[i])])
        else:
            if live(pos):
                yield pos


@torch.no_grad()
def forward(net, positions, device):
    obs = np.stack([np.asarray(p.encode()) for p in positions]).astype(np.float32)
    logits, values = [], []
    for i in range(0, len(obs), 256):
        l, w = net(torch.from_numpy(obs[i:i + 256]).to(device))
        logits.append(l.float().cpu())
        values.append(wdl_to_scalar(w.float()).cpu())
    return torch.cat(logits).numpy(), torch.cat(values).numpy()


@torch.no_grad()
def searched(net, positions, device, nodes: int, at_once: int = 256) -> np.ndarray:
    """The root value of a PUCT search of `nodes` nodes from each position."""
    out = []
    for i in range(0, len(positions), at_once):
        search = core.ChessSearch(positions[i:i + at_once], sims=nodes, root_noise=False,
                                  leaves=8, puct=True)
        while (obs := search.next_batch()) is not None:
            logits, wdl = net(torch.from_numpy(np.asarray(obs)).to(device))
            search.submit(np.ascontiguousarray(logits.float().cpu().numpy()),
                          np.ascontiguousarray(wdl_to_scalar(wdl.float()).cpu().numpy().astype(np.float32)))
        out.append(np.asarray(search.values(), np.float32))
    return np.concatenate(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("val")
    ap.add_argument("checkpoint")
    ap.add_argument("lc0_net")
    ap.add_argument("--count", type=int, default=1200)
    ap.add_argument("--sf-nodes", type=int, default=40_000)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--search", type=int, nargs="*", default=[],
                    help="also score our net's search value at these node counts")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    device = "mps" if torch.backends.mps.is_available() else (
        "cuda" if torch.cuda.is_available() else "cpu")
    ours, _ = net_from_checkpoint(args.checkpoint, core.OBS_PLANES, (8, 8), core.POLICY_LEN, device)
    ours.eval()

    shard = gamestore.open_shards([args.val])[0]
    sets: dict[str, list] = {name: [] for name in SETS}
    source = game_positions(shard, rng)
    while len(sets["game"]) < args.count:
        batch = [next(source) for _ in range(256)]
        logits, _ = forward(ours, batch, device)
        for pos, row in zip(batch, logits):
            moves = pos.legal_moves()
            if len(moves) < 3:
                continue
            ranked = sorted(moves, key=lambda m: -row[pos.policy_index(m)])
            alt = pos.after(rng.choice(ranked[1:5]))
            one = pos.after(rng.choice(moves))
            two = one.after(rng.choice(one.legal_moves())) if live(one) else one
            group = (pos, alt, one, two)
            if all(live(p) for p in group) and len(sets["game"]) < args.count:
                for name, p in zip(SETS, group):
                    sets[name].append(p)

    sf = chess.engine.SimpleEngine.popen_uci(engines.find("stockfish"))
    sf.configure({"Threads": 1, "Hash": 64})
    name = sf.id.get("name", "Stockfish")

    def reference(p) -> float:
        info = sf.analyse(chess.Board(p.fen()), chess.engine.Limit(nodes=args.sf_nodes))
        w = engines.wdl(info["score"])
        return (w.wins - w.losses) / 1000.0

    ref = {n: np.array([reference(p) for p in ps], np.float32) for n, ps in sets.items()}
    sf.quit()

    nets = {"ours": ours, "Lc0 net": Lc0Module(args.lc0_net).to(device).eval()}
    print(f"{args.count} game positions from {args.val}; reference {name} at {args.sf_nodes} nodes")
    print(f"{'':14s}" + "".join(f"{n:>26s}" for n in SETS))
    print(f"{'reference |v|':14s}" + "".join(f"{np.abs(ref[n]).mean():>26.3f}" for n in SETS))
    errors = {}
    for label, net in nets.items():
        cells = []
        for n in SETS:
            _, v = forward(net, sets[n], device)
            errors[label, n] = (v - ref[n]) ** 2
            cells.append(f"MSE {errors[label, n].mean():.3f} r {np.corrcoef(v, ref[n])[0, 1]:.3f}")
        print(f"{label:14s}" + "".join(f"{c:>26s}" for c in cells))
    for nodes in args.search:
        cells = []
        for n in SETS:
            v = searched(ours, sets[n], device, nodes)
            cells.append(f"MSE {((v - ref[n]) ** 2).mean():.3f} r {np.corrcoef(v, ref[n])[0, 1]:.3f}")
        print(f"{f'ours, {nodes}':14s}" + "".join(f"{c:>26s}" for c in cells), flush=True)
    # Ours less the Lc0 net's, on the same positions: resample the positions.
    boot = np.random.default_rng(args.seed)
    cells = []
    for n in SETS:
        d = errors["ours", n] - errors["Lc0 net", n]
        means = d[boot.integers(len(d), size=(2000, len(d)))].mean(axis=1)
        lo, hi = np.percentile(means, [2.5, 97.5])
        cells.append(f"{d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]")
    print(f"{'ours - Lc0':14s}" + "".join(f"{c:>26s}" for c in cells))


if __name__ == "__main__":
    main()
