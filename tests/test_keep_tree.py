"""The tree kept from one move to the next: the bridge's `advance` and the
engine's `KeepTree`.

What keeping a subtree does to a search is tested in the core (`az-core`,
`mcts.rs`): one leaf at a time, the search that goes on from a kept tree is
the search of its position, to the bit. Here: that it reaches Python whole,
that the engine keeps a tree exactly as long as it is the tree of the game
in hand, and that an engine that is not asked to keep one is the engine it
was.

The engine runs in-process on a clock the test controls, as in
`test_uci_clock.py`: every network call costs a fixed fake time.
"""

from __future__ import annotations

import re

import chessbot_core as cc
import numpy as np
import pytest
import torch

from chessbot import uci
from chessbot.net import Net, save_checkpoint, wdl_to_scalar

CALL = 0.010  # fake seconds per network call


def tiny_net() -> Net:
    planes, h, w = cc.OBS_SHAPE
    torch.manual_seed(0)
    return Net(planes, (h, w), cc.POLICY_LEN, blocks=1, channels=8, policy_head="conv").eval()


# --- the bridge --------------------------------------------------------------


def answer(search, net, packed: bool = False) -> int:
    """Answer a search until it is done. Returns the positions asked for."""
    rows = 0
    while True:
        batch = search.next_batch_packed() if packed else search.next_batch()
        if batch is None:
            if search.resting():
                continue
            return rows
        if packed:
            bits, scale, legal = batch
            squares = (bits[:, :, None] >> np.arange(64, dtype=np.uint64)) & np.uint64(1)
            obs = (squares * scale[:, :, None]).astype(np.float32).reshape(len(bits), *cc.OBS_SHAPE)
        else:
            obs = batch
        with torch.no_grad():
            logits, wdl = net(torch.from_numpy(obs))
        logits = np.ascontiguousarray(logits.numpy())
        values = wdl_to_scalar(wdl).numpy().astype(np.float32)
        if packed:
            search.submit_packed(np.take_along_axis(logits, legal, axis=1), values)
        else:
            search.submit(logits, values)
        rows += len(obs)


def puct(pos=None, sims=400, leaves=8, cache=None, **options):
    return cc.ChessSearch([pos or cc.Position()], sims=sims, puct=True, leaves=leaves,
                          cache=cache, **options)


def searched_reply(net, best: str) -> str:
    """The reply to `best` the same search would play: one the first search looked at."""
    reply = puct(cc.Position().after(best))
    answer(reply, net)
    return reply.moves()[0]


@pytest.mark.parametrize("leaves, cached, packed", [(1, False, False), (1, True, True),
                                                    (8, True, False), (8, False, True)])
def test_advance_keeps_what_was_searched_and_goes_on(leaves, cached, packed):
    net = tiny_net()
    search = puct(leaves=leaves, cache=cc.EvalCache(100_000) if cached else None)
    assert answer(search, net, packed) > 0
    best = search.moves()[0]
    visits = dict(search.root_visits()[0])
    reply = searched_reply(net, best)
    nodes = search.nodes()[0]

    kept = search.advance([best, reply], 500)
    assert kept is not None and 0 < kept < visits[best]
    assert search.simulations() == [kept]
    assert kept < search.nodes()[0] < nodes  # the root, and a node for most simulations
    assert search.resting() == (leaves > 1 or cached)  # one leaf at a time never rests
    assert sum(v for _, v in search.root_visits()[0]) == kept
    legal = cc.Position().after(best).after(reply).legal_moves()
    assert sorted(m for m, _ in search.root_visits()[0]) == sorted(legal)

    asked = answer(search, net, packed)
    assert search.simulations() == [500]
    assert 0 < asked <= 500 - kept, "the simulations kept were run again"
    assert sum(v for _, v in search.root_visits()[0]) == 500
    assert search.moves()[0] in legal

    # No moves: the position it has, to a larger budget.
    assert search.advance([], 600) == 500
    answer(search, net, packed)
    assert search.simulations() == [600]


def test_one_leaf_at_a_time_the_kept_tree_is_the_search_of_its_position():
    """The core's own claim, seen from Python through a real network."""
    net = tiny_net()
    search = puct(leaves=1)
    answer(search, net)
    best = search.moves()[0]
    reply = searched_reply(net, best)
    kept = search.advance([best, reply], 700)
    assert answer(search, net) <= 700 - kept

    fresh = puct(cc.Position().after(best).after(reply), sims=700, leaves=1)
    assert answer(fresh, net) > 700 - kept
    assert search.root_detail() == fresh.root_detail()
    assert (search.moves(), search.nodes()) == (fresh.moves(), fresh.nodes())


def test_advance_says_when_there_is_no_tree_to_keep():
    net = tiny_net()
    search = puct(sims=40)
    answer(search, net)
    best = search.moves()[0]
    before = (search.root_detail(), search.nodes(), search.simulations())
    unsearched = [m for m, v in search.root_visits()[0] if v == 0][0]
    assert search.advance([unsearched], 40) is None
    assert search.advance(["e2e5"], 40) is None  # not a move here
    assert search.advance(["nonsense"], 40) is None
    assert search.advance([best, "e2e4"], 40) is None  # not a reply to it
    assert (search.root_detail(), search.nodes(), search.simulations()) == before
    assert search.advance([best], 40) is not None

    # Not with a batch out, either way of asking for one.
    for packed in (False, True):
        search = puct(sims=40)
        assert (search.next_batch_packed() if packed else search.next_batch()) is not None
        assert search.advance([], 40) is None

    # Not under the halving search, and not for several positions at once.
    halving = cc.ChessSearch([cc.Position()], sims=64, leaves=8, root_noise=False)
    answer(halving, net)
    assert halving.advance([], 64) is None and halving.advance([halving.moves()[0]], 64) is None
    two = cc.ChessSearch([cc.Position(), cc.Position()], sims=40, puct=True, leaves=8)
    answer(two, net)
    assert two.advance([], 40) is None


# --- the engine --------------------------------------------------------------


class FakeClock:
    def __init__(self):
        self.t = 100.0

    def __call__(self) -> float:
        return self.t


@pytest.fixture()
def make_engine(tmp_path, monkeypatch):
    """Engines on one tiny network and one fake clock, each counting the
    `ChessSearch`es it builds in `built`."""
    save_checkpoint(tmp_path / "gen1.pt", tiny_net())
    clock = FakeClock()
    made = cc.ChessSearch
    building = []

    def build(*a, **k):
        building[-1].built += 1
        return made(*a, **k)

    monkeypatch.setattr(cc, "ChessSearch", build)

    def make(keep: bool = True, leaves: int = 32):
        eng = uci.Engine(tmp_path, 1, 8, "cpu")
        eng.now = clock
        eng.pending_input = lambda: []  # pytest's stdin cannot be polled
        eng.leaves = leaves
        eng.built = 0
        real = eng.net()

        def slow(x):
            clock.t += CALL
            return real(x)

        eng.cache[eng.generation] = slow
        eng.sps, eng.slow_batch = 1 / CALL, CALL
        run_search = eng.run_search

        def counted(*a, **k):
            building.append(eng)
            return run_search(*a, **k)

        eng.run_search = counted
        if keep:
            eng.handle("setoption name KeepTree value true")
        return eng

    return make


def said(capsys) -> list[str]:
    """What an engine wrote since the last look, without the times and speeds."""
    lines = capsys.readouterr().out.strip().splitlines()
    return [re.sub(r" time \d+ nps \d+", "", line) for line in lines]


def played(eng, capsys, command: str, moves: list[str]) -> list[str]:
    """Search the game so far and add the move chosen to it. Returns what was said."""
    capsys.readouterr()
    eng.handle("position startpos" + (" moves " + " ".join(moves) if moves else ""))
    eng.handle(command)
    lines = said(capsys)
    moves.append(lines[-1].split()[1])
    return lines


def test_the_option_is_offered_and_off(make_engine, capsys):
    eng = make_engine(keep=False)
    assert eng.keep_tree is False
    eng.handle("uci")
    assert "option name KeepTree type check default false" in capsys.readouterr().out
    eng.handle("setoption name KeepTree value true")
    assert eng.keep_tree is True


def test_a_game_goes_on_from_the_last_tree(make_engine, capsys):
    """Our move and a reply that was searched: the next search starts with
    the visits under them and runs only the rest of its nodes."""
    ours, theirs, moves = make_engine(), make_engine(), []
    played(ours, capsys, "go nodes 400", moves)
    first = dict(ours.last)
    assert (first["kept"], first["done"], ours.built) == (0, 400, 1)

    for move in range(1, 6):
        played(theirs, capsys, "go nodes 400", moves)
        lines = played(ours, capsys, "go nodes 400", moves)
        last = ours.last
        assert 0 < last["kept"] < 400, f"move {move}: {last}"
        assert last["done"] == last["budget"] == 400
        # A simulation run is a position asked for, one found in the cache,
        # or the odd one that ends on a mate or a draw; one kept is none.
        new = last["done"] - last["kept"]
        assert new - 10 <= last["rows"] + last["cached"] <= new, f"move {move}: {last}"
        assert ours.built == 1, "a new search was built"
        # The kept nodes are in the count a GUI sees and not in the speed.
        nodes = int(re.search(r"info string node N: (\d+)", "\n".join(lines)).group(1))
        assert ours.reused > last["kept"] and new - 10 <= nodes - ours.reused <= new
    assert theirs.built == 1 and theirs.last["kept"] > 0  # it kept its own, the same way
    assert first["rows"] + first["cached"] == 401  # where a search from nothing has the root too


def test_one_leaf_at_a_time_the_game_is_the_same_game(make_engine, capsys):
    """With one leaf a call a kept tree is the search of its position, so an
    engine that keeps its tree says of every position, move for move and
    visit for visit, what one that starts from nothing says -- having asked
    the network for less. One move since the last search, two, and none.

    Without the cache: its answer for a position is the one from the first
    way there, and the two engines do not come to every position the same
    way first."""
    kept, fresh = make_engine(leaves=1), make_engine(keep=False, leaves=1)
    for eng in (kept, fresh):
        eng.handle("setoption name NNCacheSize value 0")
    moves = []
    for ply in range(9):
        so_far = list(moves)
        expected = played(fresh, capsys, "go nodes 300", moves)
        assert fresh.last["kept"] == 0
        if ply in (3, 6):
            continue  # the other side's move: two plies to the next search
        again = played(kept, capsys, "go nodes 300", so_far)
        assert again == expected, f"ply {ply}"
        carried = kept.last["kept"]
        assert (ply == 0) == (carried == 0)
        # What it did not ask for: the root, and a position for every
        # simulation kept but the odd one that ended on a mate or a draw.
        saved = fresh.last["rows"] - kept.last["rows"]
        assert saved == 0 if ply == 0 else carried - 4 <= saved <= carried + 1, f"ply {ply}"
    assert kept.built == 1 and fresh.built == 9

    # The same position again: all of it is kept, and that is the budget.
    capsys.readouterr()
    kept.handle("go nodes 300")
    assert (kept.last["kept"], kept.last["done"], kept.last["batches"]) == (300, 300, 0)
    line = [ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("info multipv 1 ")][-1]
    assert " nps 0 " in line and " nodes 0 " not in line
    kept.handle("go nodes 450")
    assert (kept.last["kept"], kept.last["done"]) == (300, 450)


def start_of_a_game(eng, capsys, theirs) -> list[str]:
    """Our first move searched and a searched reply played: the next search may go on."""
    moves = []
    played(eng, capsys, "go nodes 300", moves)
    played(theirs, capsys, "go nodes 300", moves)
    return moves


@pytest.mark.parametrize("between, goes_on", [
    ([], True),
    (["isready"], True),
    (["ucinewgame"], False),
    (["setoption name CPuct value 2.5"], False),
    (["setoption name MultiPV value 2"], False),  # any option at all
    (["setoption name KeepTree value false"], False),
    (["setoption name Search value gumbel"], False),
    (["go infinite"], False),  # a search of the same position that is not a move's
])
def test_what_ends_a_kept_tree(make_engine, capsys, between, goes_on):
    eng, theirs = make_engine(), make_engine()
    moves = start_of_a_game(eng, capsys, theirs)
    eng.pending_input = lambda: ["stop"]  # for `go infinite`
    for command in between:
        eng.handle(command)
    built = eng.built
    played(eng, capsys, "go nodes 300", moves)
    assert (eng.last["kept"] > 0) == goes_on
    assert eng.built == built + (0 if goes_on else 1)


START = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"


@pytest.mark.parametrize("position", [
    "startpos",  # both moves taken back
    "startpos moves {ours}",  # one of them
    "startpos moves {other} {reply} {third}",  # another line from the same start
    "fen " + START + " moves {ours} {theirs}",  # the same position, set up as another game
    "fen r1bq1rk1/pp2bppp/2n1pn2/2pp4/3P1B2/2PBPN2/PP1N1PPP/R2QK2R w KQ - 4 8",
])
def test_a_position_that_does_not_continue_starts_from_nothing(make_engine, capsys, position):
    eng, theirs = make_engine(), make_engine()
    moves = start_of_a_game(eng, capsys, theirs)
    ours, reply = moves
    played(eng, capsys, "go nodes 300", moves)  # its tree is now two moves into the game
    assert (eng.last["kept"] > 0, eng.built) == (True, 1)

    other = next(m for m in cc.Position().legal_moves() if m != ours)
    after = cc.Position().after(other)
    line = dict(ours=ours, theirs=reply, other=other, reply=after.legal_moves()[0])
    line["third"] = after.after(line["reply"]).legal_moves()[0]
    eng.handle("position " + position.format(**line))
    eng.handle("go nodes 300")
    assert (eng.last["kept"], eng.last["done"], eng.built) == (0, 300, 2)
    # And that search's tree is kept in its turn.
    eng.handle("go nodes 350")
    assert (eng.last["kept"], eng.last["done"], eng.built) == (300, 350, 2)


def test_a_reply_that_was_not_searched_starts_from_nothing(make_engine, capsys):
    eng, moves = make_engine(), []
    played(eng, capsys, "go nodes 2", moves)  # the root and two of its moves: no replies
    reply = cc.Position().after(moves[0]).legal_moves()[0]
    eng.handle(f"position startpos moves {moves[0]} {reply}")
    eng.handle("go nodes 300")
    assert (eng.last["kept"], eng.last["done"], eng.built) == (0, 300, 2)


def test_what_the_tree_depends_on_is_checked_without_an_option_being_set(make_engine, capsys):
    """Tools set the engine's fields and its position themselves."""
    for change in ("cpuct", "leaves", "search", "pos", "keep_tree"):
        eng, theirs = make_engine(), make_engine()
        moves = start_of_a_game(eng, capsys, theirs)
        eng.handle("position startpos moves " + " ".join(moves))
        if change == "pos":
            eng.pos = cc.Position().after(moves[0]).after(moves[1])  # the same position, not `position`'s
        else:
            setattr(eng, change, {"cpuct": 3.0, "leaves": 8, "search": "gumbel", "keep_tree": False}[change])
        eng.handle("go nodes 300")
        assert (eng.last["kept"], eng.built) == (0, 2), change


def test_a_search_of_a_position_set_by_hand_leaves_no_tree(make_engine, capsys):
    """Its line is not known, so the next `position` cannot be said to continue it."""
    eng, theirs = make_engine(), make_engine()
    moves = start_of_a_game(eng, capsys, theirs)
    eng.handle("position startpos moves " + " ".join(moves))
    eng.pos = cc.Position.from_fen("r1bq1rk1/pp2bppp/2n1pn2/2pp4/3P1B2/2PBPN2/PP1N1PPP/R2QK2R w KQ - 4 8")
    eng.handle("go nodes 300")
    assert (eng.last["kept"], eng.built, eng.tree) == (0, 2, None)
    played(eng, capsys, "go nodes 300", moves)
    assert (eng.last["kept"], eng.built) == (0, 3)
    assert moves[-1] in cc.Position().after(moves[0]).after(moves[1]).legal_moves()


def test_measuring_the_speed_leaves_no_tree(make_engine, capsys):
    eng = make_engine()
    eng.warm_up()  # three searches of the start position
    built = eng.built
    assert eng.tree is None
    played(eng, capsys, "go nodes 300", [])
    assert (eng.last["kept"], eng.last["done"], eng.built) == (0, 300, built + 1)


def test_with_the_option_off_every_search_is_the_one_it_was(make_engine, capsys):
    """Off, a move's search is `run_search` as it was before trees were kept:
    the same moves, visits and nodes as that call gives, one search built
    for each, and no tree left behind."""
    off, before, moves = make_engine(keep=False), make_engine(keep=False), []
    for ply, command in enumerate(["go nodes 300", "go nodes 200", "go movetime 1500", "go nodes 300",
                                   "go", "go wtime 40000 btime 40000"]):
        so_far = list(moves)
        lines = played(off, capsys, command, moves)
        assert off.tree is None and off.reused == 0 and off.last["kept"] == 0
        assert off.built == ply + 1

        before.handle("position startpos" + (" moves " + " ".join(so_far) if so_far else ""))
        capsys.readouterr()
        if "time" in command:
            seconds = before.seconds_available(command.split()[1:])
            got = before.run_search(uci.MAX_TIMED_SIMS, before.now() + seconds)
        else:
            got = before.run_search(int(command.split()[-1]) if "nodes" in command else before.sims)
        best, detail, _, done, nodes = got
        before.report(detail, 1.0, done, nodes, best)
        assert best == moves[-1], f"ply {ply}"
        assert said(capsys) == lines[:-1], f"ply {ply}"
        assert off.last["done"] == done
        assert {**off.last, "elapsed": 0} == {**before.last, "elapsed": 0}, f"ply {ply}"
        assert off.sps == pytest.approx(before.sps)


def test_a_clock_search_goes_on_from_the_tree_and_says_so(make_engine, capsys, tmp_path, monkeypatch):
    monkeypatch.setattr(uci, "LOG", str(tmp_path / "uci.log"))
    eng = make_engine(leaves=1)
    eng.handle("setoption name NNCacheSize value 0")  # every simulation is a network call
    eng.handle("setoption name KeepTree value true")
    moves = []
    played(eng, capsys, "go movetime 3000", moves)
    assert eng.last["kept"] == 0 and eng.last["cut"] == "clock"
    # Its own move played, and then the same position again.
    for most in (30, 100):
        start = eng.now()
        played(eng, capsys, "go movetime 500", list(moves))
        assert eng.now() - start <= 0.5
        last = eng.last
        assert 5 < last["kept"] < most and last["cut"] == "clock" and eng.built == 1, last
        assert 35 <= last["done"] - last["kept"] <= 50  # half a second of calls
    # The speed is what was run in the time, not what was carried into it.
    assert eng.sps == pytest.approx(1 / CALL, rel=0.1)
    logged = [ln for ln in (tmp_path / "uci.log").read_text().splitlines() if " clock allowed " in ln]
    assert len(logged) == 3 and logged[0].endswith(" cut clock kept 0")
    assert logged[2].endswith(f" sims {last['done']}/{uci.MAX_TIMED_SIMS} sps {eng.sps:.0f}"
                              f" cut clock kept {last['kept']}")


def test_early_stop_reads_the_speed_of_this_search(make_engine, capsys):
    """The visits to come are sized from the simulations run, not kept: a
    tree carried in whole does not make the search look fast and the move
    look open."""
    eng = make_engine(leaves=1)
    eng.handle("setoption name EarlyStop value 100")
    eng.handle("setoption name KeepTree value true")
    # A network with a favourite, so that one move leads.
    flat, favourite = eng.cache[eng.generation], cc.Position().policy_index("e2e4")

    def keen(x):
        logits, wdl = flat(x)
        logits[:, favourite] += 4.0
        return logits, wdl

    eng.cache[eng.generation] = keen
    played(eng, capsys, "go nodes 600", [])
    lead = sorted((v for _, v in eng.tree[-1].root_visits()[0]), reverse=True)
    assert lead[0] - lead[1] > 100
    # Half a second is 50 more visits at this speed: the move is settled.
    # With the 600 kept counted as run in the first tenth of it, 3000 more
    # would seem to be on their way.
    eng.handle("go movetime 500")
    assert eng.last["kept"] == 600 and eng.last["cut"] == "settled", eng.last
    assert eng.last["done"] - eng.last["kept"] < 20
