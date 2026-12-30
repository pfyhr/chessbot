"""Collisions: how many simulations of a network call may run into leaves
that are waiting before the call goes out (`ChessSearch(collisions=)`, the
engine's `Collisions`), for the walk that runs one simulation after another
and for the level walk of `TreeThreads`.

The core's tests hold a call to its allowance and hold the visits in flight
to the leaves that are out (`az-core`, `mcts/tests/collisions.rs`). Here:
that the setting reaches the search, that 25 is what a search does unasked,
that fewer make narrower calls, that the level walk is still one search for
every thread count, and that the engine offers the option and plays the
same unless it is changed.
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

OLD = dict()
LEVEL = dict(tree_threads=1, level_walk=True)


def tiny_net() -> Net:
    planes, h, w = cc.OBS_SHAPE
    torch.manual_seed(0)
    return Net(planes, (h, w), cc.POLICY_LEN, blocks=1, channels=8, policy_head="conv").eval()


def keen(net):
    """`net` with its policy sharpened. An untrained net likes every move
    about as much, a search by it spreads thin, and its simulations seldom
    meet; with a few favourites they do, as with a trained one."""

    def forward(x):
        logits, wdl = net(x)
        return 12.0 * logits, wdl

    return forward


def drive(search, net, out: int = 1) -> tuple[list, list[int]]:
    """Answer a search to its end with up to `out` batches out at a time.
    Returns the tree after every call and the size of every batch."""
    record, sizes, waiting = [], [], []
    while True:
        batch = None
        if len(waiting) < out:
            batch = search.next_batch_packed()
            record.append(search.tree_digest())
        if batch is not None:
            bits, scale, legal = batch
            sizes.append(len(legal))
            obs = unpack_obs(torch.from_numpy(bits.view(np.int64)), torch.from_numpy(scale), cc.OBS_SHAPE)
            with torch.no_grad():
                logits, wdl = net(obs)
            compact = logits.gather(1, torch.from_numpy(legal).long())
            waiting.append((np.ascontiguousarray(compact.numpy()),
                            wdl_to_scalar(wdl).numpy().astype(np.float32)))
            if len(waiting) < out:
                continue
        if waiting:
            search.submit_packed(*waiting.pop(0))
            record.append(search.tree_digest())
        elif not search.resting():
            return record, sizes


def puct(sims=1500, leaves=64, **options):
    return cc.ChessSearch([cc.Position.from_fen(MIDGAME)], sims=sims, puct=True, leaves=leaves, **options)


# --- the bridge --------------------------------------------------------------


def test_the_setting_reaches_the_search():
    assert puct().collisions == 25
    assert puct(collisions=7).collisions == 7
    assert puct(collisions=7, tree_threads=3).collisions == 7
    # Held between 1 and 100.
    assert puct(collisions=0).collisions == 1
    assert puct(collisions=1000).collisions == 100


@pytest.mark.parametrize("walk", [OLD, LEVEL, dict(tree_threads=3)])
@pytest.mark.parametrize("out", [1, 2])
def test_a_quarter_is_what_a_search_allows_unasked(walk, out):
    net = keen(tiny_net())
    unasked = drive(puct(**walk), net, out)
    assert drive(puct(collisions=25, **walk), net, out) == unasked
    assert drive(puct(collisions=5, **walk), net, out) != unasked


@pytest.mark.parametrize("walk", [OLD, LEVEL])
@pytest.mark.parametrize("out", [1, 2])
def test_fewer_collisions_make_narrower_calls(walk, out):
    """The same nodes in more calls of fewer leaves, and never a call wider
    than asked."""
    net = keen(tiny_net())
    calls = {}
    for percent in (2, 25, 100):
        search = puct(4000, 256, collisions=percent, **walk)
        _, sizes = drive(search, net, out)
        assert search.simulations() == [4000]
        assert max(sizes) <= 256
        calls[percent] = len(sizes)
    assert calls[2] > calls[25] >= calls[100], calls


@pytest.mark.parametrize("percent, leaves, out", [(1, 64, 1), (5, 256, 1), (10, 128, 2), (100, 64, 3)])
def test_the_level_walk_is_one_search_whatever_may_collide(percent, leaves, out):
    """The level walk has to stop handing visits out when a call has
    collided as often as it may. It stops in the same place on one thread,
    two and five."""
    net = keen(tiny_net())
    seen = []
    for walk in (LEVEL, dict(tree_threads=2), dict(tree_threads=5)):
        search = puct(1500, leaves, collisions=percent, cache=cc.EvalCache(), **walk)
        seen.append((drive(search, net, out), search.root_visits(), search.nodes()))
        assert search.simulations() == [1500]
    assert seen[1] == seen[0] and seen[2] == seen[0]


# --- the engine --------------------------------------------------------------


@pytest.fixture()
def make_engine(tmp_path):
    save_checkpoint(tmp_path / "gen1.pt", tiny_net())

    def make(*options: str, leaves: int = 64):
        eng = uci.Engine(tmp_path, 1, 8, "cpu")
        eng.pending_input = lambda: []  # pytest's stdin cannot be polled
        eng.leaves = leaves
        eng.cache[eng.generation] = keen(eng.net())
        for option in options:
            eng.handle(f"setoption name {option}")
        return eng

    return make


def game(eng, capsys, commands) -> tuple[list[list[str]], list[int]]:
    """Play the engine against itself, a command a move. Returns what it
    said, without the times and speeds, and the network calls of each move."""
    moves, heard, calls = [], [], []
    for command in commands:
        capsys.readouterr()
        eng.handle("position startpos" + (" moves " + " ".join(moves) if moves else ""))
        eng.handle(command)
        lines = capsys.readouterr().out.strip().splitlines()
        lines = [re.sub(r" time \d+ nps \d+", "", line) for line in lines]
        moves.append(lines[-1].split()[1])
        heard.append(lines)
        calls.append(eng.last["batches"])
        assert eng.last["done"] == int(command.split()[-1])
    return heard, calls


COMMANDS = ["go nodes 600", "go nodes 250", "go nodes 1500", "go nodes 37"]


def test_the_option_is_offered_and_a_quarter(make_engine, capsys):
    eng = make_engine()
    assert eng.collisions == 25
    eng.handle("uci")
    assert "option name Collisions type spin default 25 min 1 max 100" in capsys.readouterr().out
    eng.handle("setoption name Collisions value 10")
    assert eng.collisions == 10
    eng.handle("setoption name Collisions value 0")
    assert eng.collisions == 1
    eng.handle("setoption name Collisions value 400")
    assert eng.collisions == 100


@pytest.mark.parametrize("threads", [1, 3])
def test_the_engine_plays_as_it_did_unless_the_option_is_changed(make_engine, capsys, threads):
    """Unset and set to 25 the engine says the same, line for line. Set
    lower it searches the same nodes in more calls."""
    walk = f"TreeThreads value {threads}"
    unset, calls = game(make_engine(walk), capsys, COMMANDS)
    said, same_calls = game(make_engine(walk, "Collisions value 25"), capsys, COMMANDS)
    assert (said, same_calls) == (unset, calls)
    _, more_calls = game(make_engine(walk, "Collisions value 2"), capsys, COMMANDS)
    assert sum(more_calls) > sum(calls)


def test_the_option_reaches_the_search(make_engine, capsys, monkeypatch):
    built = []
    made = cc.ChessSearch

    def build(*a, **k):
        built.append(k.get("collisions"))
        return made(*a, **k)

    monkeypatch.setattr(cc, "ChessSearch", build)
    eng = make_engine("Collisions value 12")
    eng.handle("position startpos")
    eng.handle("go nodes 100")
    assert built == [12]
