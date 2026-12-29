"""Evaluations kept by position: the bridge's `EvalCache` and the engine's use of it.

What the cache does to a search is tested in the core (`az-core`, `mcts.rs`).
Here: that it reaches Python whole, and that the engine keeps one for as long
as its entries are true and no longer.
"""

from __future__ import annotations

import chessbot_core as cc
import numpy as np
import pytest
import torch

from chessbot import uci
from chessbot.net import Net, save_checkpoint, wdl_to_scalar
from chessbot.pipeline import unpack_obs

FEN = "r1bq1rk1/pp2bppp/2n1pn2/2pp4/3P1B2/2PBPN2/PP1N1PPP/R2QK2R w KQ - 4 8"


def tiny_net() -> Net:
    planes, h, w = cc.OBS_SHAPE
    torch.manual_seed(0)
    return Net(planes, (h, w), cc.POLICY_LEN, blocks=1, channels=8, policy_head="conv").eval()


def drive(search, net) -> tuple[int, int]:
    """Answer a search until it is done. Returns `(calls, positions asked for)`."""
    calls = rows = 0
    while True:
        obs = search.next_batch()
        if obs is None:
            if search.resting():
                continue
            return calls, rows
        with torch.no_grad():
            logits, wdl = net(torch.from_numpy(obs))
        search.submit(np.ascontiguousarray(logits.numpy()),
                      wdl_to_scalar(wdl).numpy().astype(np.float32))
        calls += 1
        rows += len(obs)


def puct(cache, sims=600, leaves=8):
    return cc.ChessSearch([cc.Position.from_fen(FEN)], sims=sims, puct=True, leaves=leaves,
                          root_noise=False, cache=cache)


@pytest.mark.parametrize("leaves", [1, 8])
def test_a_search_repeated_asks_for_nothing(leaves):
    net, cache = tiny_net(), cc.EvalCache(100_000)
    first = puct(cache, leaves=leaves)
    _, rows = drive(first, net)
    assert 0 < rows <= 601
    # Two leaves of one call can be the same position by two roads: both are
    # asked for and one answer is kept.
    assert rows - 8 < len(cache) <= rows
    lookups, hits = cache.stats()
    assert lookups == rows + hits  # every leaf was looked up; these were not there

    again = puct(cache, leaves=leaves)
    _, asked = drive(again, net)
    assert again.simulations() == first.simulations() == [600]
    if leaves == 1:
        # With the answers in hand the walk is the first one, leaf for leaf.
        assert asked == 0
        assert again.moves() == first.moves() and again.root_detail() == first.root_detail()
        assert cache.stats()[1] - hits == 601  # the root and every simulation
    else:
        # A wide call chose its leaves without each other's answers; with
        # them the walk goes a little elsewhere.
        assert asked < rows // 5


def test_the_packed_bridge_reads_the_cache_too():
    net, cache = tiny_net(), cc.EvalCache(100_000)
    drive(puct(cache), net)
    search = puct(cache, sims=900)
    asked = 0
    while True:
        batch = search.next_batch_packed()
        if batch is None:
            if search.resting():
                continue
            break
        bits, scale, legal = batch
        planes = unpack_obs(torch.from_numpy(bits.view(np.int64)), torch.from_numpy(scale),
                            cc.OBS_SHAPE)
        with torch.no_grad():
            logits, wdl = net(planes)
        compact = logits.gather(1, torch.from_numpy(legal).long())
        search.submit_packed(np.ascontiguousarray(compact.numpy()),
                             wdl_to_scalar(wdl).numpy().astype(np.float32))
        asked += len(legal)
    assert search.simulations() == [900]
    assert 0 < asked <= 300 + 8  # the first 600 simulations were the old search


def test_only_puct_reads_a_cache():
    net, cache = tiny_net(), cc.EvalCache(100_000)
    for _ in range(2):
        search = cc.ChessSearch([cc.Position.from_fen(FEN)], sims=64, root_noise=False,
                                leaves=8, cache=cache)
        calls, rows = drive(search, net)
        assert rows >= 64 and not search.resting()
    assert len(cache) == 0 and cache.stats() == (0, 0)


def test_a_cache_can_be_emptied_and_has_a_size():
    net, cache = tiny_net(), cc.EvalCache(50)
    _, rows = drive(puct(cache), net)
    assert rows > 50 and len(cache) == 50  # the oldest were dropped
    cache.clear()
    assert len(cache) == 0
    assert drive(puct(cache), net)[1] > 50


@pytest.fixture()
def engine(tmp_path):
    save_checkpoint(tmp_path / "gen1.pt", tiny_net())
    save_checkpoint(tmp_path / "gen2.pt", tiny_net())
    eng = uci.Engine(tmp_path, 1, 8, "cpu")
    # One leaf a call: a search repeated is then the same walk, leaf for leaf.
    eng.root_noise, eng.search, eng.leaves = False, "puct", 1
    eng.pending_input = lambda: []  # pytest's stdin cannot be polled
    eng.handle(f"position fen {FEN}")
    return eng


def test_the_engine_keeps_its_evaluations_between_searches(engine, capsys):
    engine.handle("go nodes 600")
    first, rows = capsys.readouterr().out.strip().splitlines()[-1], engine.last["rows"]
    assert first.startswith("bestmove ") and 0 < rows <= 601
    assert engine.last["cached"] + rows == 601

    engine.handle("go nodes 600")
    assert engine.last["rows"] == 0 and engine.last["batches"] == 0
    assert engine.last["cached"] == 601 and engine.last["done"] == 600

    # The next move of the game starts inside the old tree.
    move = first.split()[1]
    engine.handle(f"position fen {FEN} moves {move}")
    engine.handle("go nodes 200")
    assert engine.last["cached"] > 0 and engine.last["done"] == 200
    # A new game keeps what the net said: it does not depend on the game.
    engine.handle("ucinewgame")
    engine.handle(f"position fen {FEN}")
    engine.handle("go nodes 600")
    assert engine.last["rows"] == 0


def test_the_cache_goes_with_what_its_entries_depend_on(engine):
    engine.run_search(200)
    cache = engine.eval_cache()
    assert len(cache) > 0 and engine.eval_cache() is cache
    engine.handle("setoption name Generation value 1")  # another net: other answers
    assert engine.eval_cache() is not cache and len(engine.eval_cache()) == 0
    engine.run_search(200)
    assert engine.last["rows"] > 0

    engine.handle("setoption name NNCacheSize value 0")
    assert engine.eval_cache() is None
    engine.run_search(200)
    assert engine.last["cached"] == 0 and engine.last["rows"] == 201
    engine.handle("setoption name NNCacheSize value 1000")
    engine.handle("setoption name Search value gumbel")  # the halving search reads none
    assert engine.eval_cache() is None


def test_the_clock_is_watched_in_cached_ground(engine):
    """A search that finds everything in the cache makes no network call, and
    the clock used to be looked at between calls only."""
    engine.run_search(5000)
    assert engine.last["rows"] > 1000
    engine.run_search(5000, deadline=engine.now() - 1.0)  # no time at all
    assert engine.last["cut"] == "clock" and engine.last["batches"] == 0
    assert engine.last["done"] <= 64  # one stretch of cached leaves, then the clock
    # With time to spare the same search runs to its end without a call.
    engine.run_search(5000, deadline=engine.now() + 60.0)
    assert engine.last["cut"] is None and engine.last["done"] == 5000
    assert engine.last["batches"] == 0
