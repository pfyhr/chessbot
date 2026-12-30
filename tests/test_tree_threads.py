"""Tree threads: the bridge's `tree_threads` and the engine's `TreeThreads`.

With two or more a PUCT batch is gathered level by level on that many threads
(`az-core`, `mcts/levels.rs`). The core's tests hold the walk itself to its
requirement, tree for tree. Here: that the setting reaches the search through
the bridge, that every thread count asks for the same leaves and leaves the
same tree, call after call, by both bridges, with the cache, with the tree
kept and with batches waiting, that a node budget is still that budget, and
that an engine left at one thread is the engine it was.
"""

from __future__ import annotations

import re

import chessbot_core as cc
import numpy as np
import pytest
import torch

from chessbot import uci
from chessbot.net import Net, save_checkpoint, wdl_to_scalar
from chessbot.pipeline import unpack_obs

MIDGAME = "r2q1rk1/1b2bppp/p1np1n2/1p2p3/4P3/1BP2N1P/PP1N1PP1/R1BQR1K1 w - - 2 13"
QUEEN_ENDING = "7k/8/5K2/8/8/8/8/1Q6 w - - 0 1"  # mates and stalemates a few moves down


def tiny_net() -> Net:
    planes, h, w = cc.OBS_SHAPE
    torch.manual_seed(0)
    return Net(planes, (h, w), cc.POLICY_LEN, blocks=1, channels=8, policy_head="conv").eval()


def evaluate(net, batch, packed: bool):
    """The network's answer to one batch, as the bridge that gave it takes it."""
    if packed:
        bits, scale, legal = batch
        obs = unpack_obs(torch.from_numpy(bits.view(np.int64)), torch.from_numpy(scale), cc.OBS_SHAPE)
    else:
        obs = torch.from_numpy(batch)
    with torch.no_grad():
        logits, wdl = net(obs)
    values = wdl_to_scalar(wdl).numpy().astype(np.float32)
    if packed:
        logits = logits.gather(1, torch.from_numpy(batch[2]).long())
    return np.ascontiguousarray(logits.numpy()), values


def drive(search, net, packed: bool = True, out: int = 1) -> list:
    """Answer a search to its end with up to `out` batches out at a time.
    Returns what was asked and what the tree was after every call."""
    record, waiting = [], []
    while True:
        batch = None
        if len(waiting) < out:
            batch = search.next_batch_packed() if packed else search.next_batch()
            record.append(search.tree_digest())
        if batch is not None:
            arrays = batch if packed else (batch,)
            record.append([a.tobytes() for a in arrays])
            waiting.append(evaluate(net, batch, packed))
            if len(waiting) < out:
                continue
        if waiting:
            answer = waiting.pop(0)
            search.submit_packed(*answer) if packed else search.submit(*answer)
            record.append(search.tree_digest())
        elif not search.resting():
            return record


def puct(fen=None, sims=600, leaves=32, **options):
    pos = cc.Position.from_fen(fen) if fen else cc.Position()
    return cc.ChessSearch([pos], sims=sims, puct=True, leaves=leaves, **options)


def summary(search) -> tuple:
    return (search.moves(), search.root_visits(), search.simulations(), search.nodes(),
            search.proven(), search.tree_digest())


# --- the bridge --------------------------------------------------------------


def test_the_setting_reaches_the_search():
    plain = puct()
    assert (plain.tree_threads, plain.level_walk) == (1, False)
    assert (puct(tree_threads=1).tree_threads, puct(tree_threads=1).level_walk) == (1, False)
    three = puct(tree_threads=3)
    assert (three.tree_threads, three.level_walk) == (3, True)
    alone = puct(tree_threads=1, level_walk=True)
    assert (alone.tree_threads, alone.level_walk) == (1, True)
    assert puct(tree_threads=4, level_walk=False).level_walk is False
    # The halving search has one walk.
    halving = cc.ChessSearch([cc.Position()], sims=64, leaves=8, tree_threads=4)
    assert halving.level_walk is False


@pytest.mark.parametrize("fen", [None, MIDGAME, QUEEN_ENDING])
@pytest.mark.parametrize("sims, leaves, cached, packed, out", [
    (500, 32, False, True, 1),
    (500, 32, True, True, 1),
    (500, 32, True, False, 1),
    (1500, 128, True, True, 1),
    (1500, 256, False, True, 1),
    (900, 32, True, True, 2),
    (900, 16, False, True, 3),
    (333, 100, True, True, 1),  # a budget that ends inside a call
])
def test_every_thread_count_is_the_same_search(fen, sims, leaves, cached, packed, out):
    """The same leaves asked for and the same tree after every call, on one
    thread, two, three and eight, and the same answer at the end."""
    net = tiny_net()
    seen = []
    for options in [dict(tree_threads=1, level_walk=True), dict(tree_threads=2),
                    dict(tree_threads=3), dict(tree_threads=8)]:
        cache = cc.EvalCache() if cached else None
        search = puct(fen, sims, leaves, cache=cache, **options)
        record = drive(search, net, packed, out)
        done = search.simulations()[0]
        assert done == sims or search.proven()[0] is not None, (options, done)
        seen.append((record, summary(search), cache.stats() if cached else None, len(cache or [])))
    for other in seen[1:]:
        assert other == seen[0]


def test_one_thread_is_the_search_it_was():
    """`tree_threads=1` and no `tree_threads` at all are one search, and the
    level walk is another."""
    net = tiny_net()
    records = []
    for options in [dict(), dict(tree_threads=1), dict(tree_threads=1, level_walk=False),
                    dict(tree_threads=2)]:
        search = puct(MIDGAME, 800, 32, cache=cc.EvalCache(), **options)
        records.append((drive(search, net), summary(search)))
    assert records[0] == records[1] == records[2]
    assert records[3] != records[0]


@pytest.mark.parametrize("sims", [1, 2, 31, 33, 257, 1000])
@pytest.mark.parametrize("leaves, cached", [(32, False), (256, True)])
def test_a_node_budget_is_that_budget(sims, leaves, cached):
    net = tiny_net()
    cache = cc.EvalCache() if cached else None
    for threads in (2, 4):
        search = puct(MIDGAME, sims, leaves, cache=cache, tree_threads=threads)
        drive(search, net)
        assert search.simulations() == [sims]
        assert sum(v for _, v in search.root_visits()[0]) == sims


def test_the_tree_is_kept_the_same_on_any_thread_count():
    """A game with the tree kept from move to move, each side's search going
    on from the last one's: the same moves, the same visits kept and the
    same trees whatever the threads."""
    net = tiny_net()
    games = []
    for options in [dict(tree_threads=1, level_walk=True), dict(tree_threads=2), dict(tree_threads=5)]:
        search = puct(None, 500, 32, cache=cc.EvalCache(), **options)
        record = drive(search, net)
        carried = 0
        for _ in range(8):
            best = search.moves()[0]
            kept = search.advance([best], 500)
            assert kept is not None and search.simulations() == [kept]
            carried += kept
            record.append(("kept", best, kept, search.tree_digest()))
            record += drive(search, net)
            assert search.simulations() == [500]
        assert carried > 0
        games.append((record, summary(search)))
    assert games[1] == games[0] and games[2] == games[0]


# --- the engine --------------------------------------------------------------


@pytest.fixture()
def make_engine(tmp_path):
    save_checkpoint(tmp_path / "gen1.pt", tiny_net())

    def make(threads: int | None = None, leaves: int = 32):
        eng = uci.Engine(tmp_path, 1, 8, "cpu")
        eng.pending_input = lambda: []  # pytest's stdin cannot be polled
        eng.leaves = leaves
        if threads is not None:
            eng.handle(f"setoption name TreeThreads value {threads}")
        return eng

    return make


def said(capsys) -> list[str]:
    """What an engine wrote since the last look, without the times and speeds."""
    lines = capsys.readouterr().out.strip().splitlines()
    return [re.sub(r" time \d+ nps \d+", "", line) for line in lines]


def game(eng, capsys, commands) -> list[list[str]]:
    """Play the engine against itself, a command a move. Returns what it said."""
    moves, heard = [], []
    for command in commands:
        capsys.readouterr()
        eng.handle("position startpos" + (" moves " + " ".join(moves) if moves else ""))
        eng.handle(command)
        lines = said(capsys)
        moves.append(lines[-1].split()[1])
        heard.append(lines)
    return heard


def test_the_option_is_offered_and_one(make_engine, capsys):
    eng = make_engine()
    assert eng.tree_threads == 1
    eng.handle("uci")
    assert "option name TreeThreads type spin default 1 min 1 max 16" in capsys.readouterr().out
    eng.handle("setoption name TreeThreads value 4")
    assert eng.tree_threads == 4
    eng.handle("setoption name TreeThreads value 99")
    assert eng.tree_threads == 16
    eng.handle("setoption name TreeThreads value 0")
    assert eng.tree_threads == 1


COMMANDS = ["go nodes 400", "go nodes 250", "go nodes 400", "go nodes 1000", "go nodes 37"]


def test_left_at_one_the_engine_says_what_it_said(make_engine, capsys):
    """Unset, and set to 1, the engine's output is the same line for line."""
    unset = game(make_engine(), capsys, COMMANDS)
    assert game(make_engine(threads=1), capsys, COMMANDS) == unset


@pytest.mark.parametrize("keep", [False, True])
def test_the_engine_plays_the_same_game_on_any_thread_count(make_engine, capsys, keep):
    """`go nodes N` searches N, and two threads, three and eight say the
    same, line for line: moves, scores, lines and node counts."""
    heard = []
    for threads in (2, 3, 8):
        eng = make_engine(threads=threads)
        eng.handle(f"setoption name KeepTree value {str(keep).lower()}")
        spent = []
        run_search = eng.run_search

        def counted(*a, _run=run_search, _eng=eng, _spent=spent, **k):
            got = _run(*a, **k)
            _spent.append((_eng.last["done"], _eng.last["kept"]))
            return got

        eng.run_search = counted
        heard.append(game(eng, capsys, COMMANDS))
        # The budget to the node; a kept tree that already holds more
        # answers as it stands.
        asked = [int(c.split()[-1]) for c in COMMANDS]
        assert [done for done, _ in spent] == [max(n, kept) for n, (_, kept) in zip(asked, spent)]
        assert any(kept for _, kept in spent) == keep
    assert heard[1] == heard[0] and heard[2] == heard[0]


def test_a_clock_search_runs_on_tree_threads(make_engine, capsys):
    eng = make_engine(threads=2)
    eng.handle("position startpos")
    capsys.readouterr()
    eng.handle("go movetime 300")
    lines = capsys.readouterr().out.strip().splitlines()
    assert lines[-1].startswith("bestmove ")
    assert eng.last["done"] > 0
