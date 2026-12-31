"""The clock search, run in-process on a clock the test controls.

Every network call advances a fake clock by a fixed amount, so the engine's
speed is whatever the test says it is and nothing here depends on how busy
the machine is. A tiny random network stands in for a trained one: these
tests are about time, not about moves.
"""

from __future__ import annotations

import chessbot_core as cc
import numpy as np
import pytest
import torch

from chessbot import uci
from chessbot.net import Net, save_checkpoint

CALL = 0.010  # fake seconds per network call


class FakeClock:
    def __init__(self):
        self.t = 100.0

    def __call__(self) -> float:
        return self.t


@pytest.fixture()
def engine(tmp_path, monkeypatch):
    planes, h, w = cc.OBS_SHAPE
    torch.manual_seed(0)
    net = Net(planes, (h, w), cc.POLICY_LEN, blocks=1, channels=8, policy_head="conv")
    save_checkpoint(tmp_path / "gen1.pt", net)

    eng = uci.Engine(tmp_path, 1, 8, "cpu")
    eng.root_noise = False
    # Most of these tests are about laying out the halving search's schedule
    # for the time allowed. PUCT has no schedule; its tests ask for it by name.
    eng.search = "gumbel"
    eng.leaves = 1  # one simulation per network call, so the fake clock counts simulations
    eng.now = clock = FakeClock()
    eng.pending_input = lambda: []  # pytest's stdin cannot be polled

    real = eng.net()

    def slow(x):
        clock.t += CALL * getattr(eng, "call_cost", 1.0)
        return real(x)

    eng.cache[eng.generation] = slow
    searches = []
    made = cc.ChessSearch
    monkeypatch.setattr(cc, "ChessSearch", lambda *a, **k: searches.append(k["sims"]) or made(*a, **k))
    eng.searches = searches
    eng.sps = 1 / CALL  # the true speed: one simulation per call
    eng.slow_batch = CALL
    return eng


def go(eng, command: str) -> float:
    """Run one `go`, returning the fake seconds it took."""
    start = eng.now()
    eng.handle(command)
    return eng.now() - start


def test_a_clock_move_is_one_search(engine, capsys):
    took = go(engine, "go movetime 2000")
    assert len(engine.searches) == 1, f"searched {len(engine.searches)} times: {engine.searches}"
    assert took <= 2.0
    assert capsys.readouterr().out.strip().splitlines()[-1].startswith("bestmove ")


def test_it_uses_the_time_it_is_given(engine):
    """With a correct speed estimate nearly all of the move time is searched.

    The old loop of doubling rounds finished somewhere between 50% and 100%
    of the limit and played the move of its last round, so between a quarter
    and a half of the simulations the time allowed went into the move.
    """
    go(engine, "go movetime 2000")
    allowed = 2.0 / CALL
    assert engine.last["done"] >= 0.85 * allowed, engine.last


def test_an_optimistic_estimate_is_cut_at_the_deadline(engine):
    engine.sps = 5 / CALL  # believes it is five times faster than it is
    took = go(engine, "go movetime 1000")
    assert took <= 1.0, f"overran a hard limit: {took:.3f}s"
    assert engine.last["cut"] == "clock"
    assert took >= 0.9, "stopped long before the deadline"


def test_a_pessimistic_estimate_returns_early_and_then_corrects(engine):
    engine.sps = 0.2 / CALL
    first = go(engine, "go movetime 1000")
    assert first < 0.5 and engine.last["cut"] is None
    for _ in range(8):
        go(engine, "go movetime 1000")
    assert engine.last["elapsed"] >= 0.8, "the speed estimate never recovered"


def test_a_slow_call_is_held_back_from_a_hard_limit(engine):
    """After one slow network call, `movetime` leaves room for another."""
    engine.call_cost = 8.0  # 80 ms calls
    go(engine, "go movetime 1000")
    took = go(engine, "go movetime 1000")
    assert took <= 1.0, f"overran after a slow call: {took:.3f}s"


def test_the_root_is_searched_even_with_no_time(engine, capsys):
    go(engine, "go wtime 1 btime 1")
    line = capsys.readouterr().out.strip().splitlines()[-1]
    assert line.startswith("bestmove ") and line != "bestmove None"
    assert engine.last["batches"] >= 1


@pytest.mark.parametrize(
    "command, most",
    [
        # An even share of the clock: 60 s over 30 moves.
        ("go wtime 60000 btime 60000", 2.0),
        # Share plus increment.
        ("go wtime 60000 btime 60000 winc 1000 binc 1000", 3.0),
        # The increment is larger than the clock: half of what is left, no more.
        ("go wtime 400 btime 400 winc 1000 binc 1000", 0.2),
        ("go movetime 500", 0.5),
    ],
)
def test_time_allowed(engine, command, most):
    seconds = engine.seconds_available(command.split()[1:])
    assert 0.0 < seconds <= most
    assert seconds >= most - uci.MOVE_OVERHEAD - 2 * engine.slow_batch - 1e-9


def test_stop_ends_a_clock_search(engine, capsys):
    said = iter([[], [], ["stop"]])
    engine.pending_input = lambda: next(said, [])
    took = go(engine, "go movetime 5000")
    assert engine.last["cut"] == "stop" and took < 1.0
    assert capsys.readouterr().out.strip().splitlines()[-1].startswith("bestmove ")


def test_a_fixed_node_search_ignores_the_clock(engine):
    go(engine, "go nodes 64")
    assert engine.searches == [64] and engine.last["cut"] is None


@pytest.mark.parametrize("fen", [
    None,  # the start position: 20 legal moves
    "r1bq1rk1/pp2bppp/2n1pn2/2pp4/3P1B2/2PBPN2/PP1N1PPP/R2Q1RK1 w - - 0 9",
])
@pytest.mark.parametrize("sims", [1, 7, 31, 64, 128, 196, 500, 1000])
def test_the_predicted_spend_is_what_the_search_runs(engine, fen, sims):
    """`halving_spend` restates the Rust schedule; this holds the two together."""
    engine.handle("position " + (f"fen {fen}" if fen else "startpos"))
    legal = len(engine.pos.legal_moves())
    engine.handle(f"go nodes {sims}")
    assert engine.last["done"] == uci.halving_spend(sims, legal, engine.root_actions)


@pytest.mark.parametrize("target", [1, 5, 40, 150, 180, 196, 258, 333, 2000, 30000])
@pytest.mark.parametrize("legal", [1, 2, 3, 20, 37, 60])
def test_the_budget_asked_for_runs_about_the_target(target, legal):
    sims = uci.budget_for(target, legal, 32)
    spend = uci.halving_spend(sims, legal, 32)
    if legal == 1:
        return  # nothing to search
    m = min(32, legal)
    last_phase_visits = max(sims // ((m - 1).bit_length() * 2), 1)
    # Over: only the tail of the last phase is left for the deadline to cut.
    assert spend - target <= last_phase_visits
    # Under: at most one visit per contender per phase is lost to rounding.
    assert target - spend <= (m - 1).bit_length() * m
    assert spend >= uci.halving_spend(target, legal, 32), "worse than asking for the target"


@pytest.mark.parametrize("command", ["go movetime 300", "go movetime 1500", "go nodes 40", "go nodes 300"])
@pytest.mark.parametrize("fen", [
    None,
    "r1bq1rk1/pp2bppp/2n1pn2/2pp4/3P1B2/2PBPN2/PP1N1PPP/R2Q1RK1 w - - 0 9",
    "8/5pk1/6p1/8/3R4/6P1/5PK1/3r4 b - - 0 40",
])
def test_the_first_line_names_the_move_played(engine, capsys, command, fen):
    engine.handle("position " + (f"fen {fen}" if fen else "startpos"))
    capsys.readouterr()
    engine.handle(command)
    lines = capsys.readouterr().out.strip().splitlines()
    played = lines[-1].split()[1]
    last_pv = [ln for ln in lines if ln.startswith("info multipv 1 ")][-1].split(" pv ")[1]
    assert last_pv == played


def test_leaves_share_network_calls(engine):
    """With `Leaves` above 1 the same simulations take far fewer network calls."""
    engine.handle("go nodes 320")
    one = dict(engine.last)
    engine.handle("setoption name Leaves value 32")
    engine.handle("setoption name LeavesPerMove value 1")
    engine.handle("go nodes 320")
    many = engine.last
    assert many["done"] == one["done"] == uci.halving_spend(320, 20, engine.root_actions)
    # One call per simulation and one for the root, less the few simulations
    # that end on a mate or a draw and need no network.
    assert one["done"] - 20 < one["batches"] <= one["done"] + 1
    assert many["batches"] * 3 < one["batches"], (many["batches"], one["batches"])


def test_a_clock_search_with_leaves_stops_in_time(engine):
    engine.handle("setoption name Leaves value 32")
    for _ in range(12):  # let the speed estimate find the batched speed
        took = go(engine, "go movetime 1000")
        assert took <= 1.0, f"overran: {took:.3f}s"
    assert engine.last["elapsed"] >= 0.75, engine.last


def test_leaves_per_move_fill_the_late_calls(engine):
    """Several leaves per root move: the same simulations in fewer calls again."""
    engine.handle("setoption name Leaves value 32")
    engine.handle("setoption name LeavesPerMove value 1")
    engine.handle("go nodes 800")
    exact = dict(engine.last)
    engine.handle("setoption name LeavesPerMove value 16")
    engine.handle("go nodes 800")
    wide = engine.last
    assert wide["done"] == exact["done"] == uci.halving_spend(800, 20, engine.root_actions)
    assert wide["batches"] * 2 < exact["batches"], (wide["batches"], exact["batches"])


def test_a_clock_search_with_leaves_per_move_stops_in_time(engine):
    engine.handle("setoption name Leaves value 32")
    engine.handle("setoption name LeavesPerMove value 16")
    for _ in range(12):
        took = go(engine, "go movetime 1000")
        assert took <= 1.0, f"overran: {took:.3f}s"
    assert engine.last["elapsed"] >= 0.75, engine.last



def test_the_value_transform_constants_reach_the_search(engine, monkeypatch):
    """`CVisit` and `CScale` are passed on; unset, the core keeps its defaults."""
    seen = []
    made = cc.ChessSearch
    monkeypatch.setattr(cc, "ChessSearch", lambda *a, **k: seen.append((k["c_visit"], k["c_scale"])) or made(*a, **k))
    engine.handle("go nodes 64")
    engine.handle("setoption name CVisit value 25")
    engine.handle("setoption name CScale value 0.4")
    engine.handle("go nodes 64")
    assert seen == [(None, None), (25.0, 0.4)]


def test_the_value_transform_constants_change_the_search():
    """The defaults are 50 and 0.1; another scale gives another tree."""
    weights = np.random.default_rng(0).standard_normal(cc.OBS_SHAPE).astype(np.float32)

    def searched(**constants):
        search = cc.ChessSearch([cc.Position()], sims=400, max_considered=32, seed=1, root_noise=False, **constants)
        while (obs := search.next_batch()) is not None:
            key = (obs * weights).sum(axis=(1, 2, 3))  # one number per position, whatever the order
            logits = np.sin(np.outer(1.0 + key, np.arange(cc.POLICY_LEN))).astype(np.float32)
            search.submit(logits, np.tanh(key).astype(np.float32))
        # Root visits are fixed by the halving schedule; what the constants
        # change is where each move's simulations go below it, so its value.
        return search.root_detail()

    assert searched() == searched(c_visit=50.0, c_scale=0.1)
    assert searched() != searched(c_scale=1.0)
    assert searched() != searched(c_visit=500.0)


def test_search_selects_the_puct_rule(engine, monkeypatch):
    """`Search` switches the rule; its constants are passed on only when set."""
    seen = []
    made = cc.ChessSearch
    keys = ("puct", "cpuct", "fpu_reduction", "policy_temperature")
    monkeypatch.setattr(cc, "ChessSearch", lambda *a, **k: seen.append(tuple(k[x] for x in keys)) or made(*a, **k))
    engine.handle("go nodes 64")
    engine.handle("setoption name Search value puct")
    engine.handle("go nodes 64")
    engine.handle("setoption name CPuct value 2.5")
    engine.handle("setoption name FpuReduction value 0.2")
    engine.handle("setoption name PolicyTemperature value 1.0")
    engine.handle("go nodes 64")
    engine.handle("setoption name Search value nonsense")  # ignored
    engine.handle("setoption name Search value gumbel")
    engine.handle("go nodes 64")
    assert seen == [
        (False, None, None, None),
        (True, None, None, None),
        (True, 2.5, 0.2, 1.0),
        (False, 2.5, 0.2, 1.0),
    ]


def test_puct_runs_the_nodes_it_is_asked_for(engine):
    """No halving schedule, so nothing of the budget is left over."""
    engine.handle("setoption name Search value puct")
    for leaves in (1, 32):
        engine.leaves = leaves
        engine.handle("go nodes 300")
        assert engine.last["done"] == 300, f"leaves {leaves}"
        assert engine.last["batches"] < 300 or leaves == 1


def test_a_puct_clock_search_runs_to_the_deadline(engine):
    """On a clock the search is not sized from a speed estimate: a wrong one costs nothing."""
    engine.handle("setoption name Search value puct")
    engine.sps = 5.0  # a twentieth of the true speed
    took = go(engine, "go movetime 2000")
    assert 1.8 <= took <= 2.0, f"used {took:.2f} of 2.00 s"
    assert engine.last["cut"] == "clock"
    assert engine.last["done"] > 150


def test_early_stop_leaves_a_settled_move_and_keeps_the_time(engine):
    """With EarlyStop a clock search ends once the leader cannot be caught."""
    assert uci.settled([10], 1e9) and uci.settled([3, 40, 9], 30.5)
    assert not uci.settled([3, 40, 9], 31) and not uci.settled([5, 5], 0)

    engine.handle("setoption name Search value puct")
    engine.handle("setoption name EarlyStop value 1")  # a hundred times the visits to come
    took = go(engine, "go movetime 2000")
    assert engine.last["cut"] == "clock" and took >= 1.8

    # One legal move: the search ends by itself, as it did before.
    engine.handle("setoption name EarlyStop value 133")
    engine.handle("position fen k7/8/8/8/8/8/6q1/7K w - - 0 1")
    took = go(engine, "go movetime 2000")
    assert engine.last["cut"] in (None, "settled") and took < 0.5

    # A search for a number of nodes is never cut short.
    engine.handle("position startpos")
    engine.handle("go nodes 300")
    assert engine.last["done"] == 300 and engine.last["cut"] is None


def test_the_puct_constants_change_the_search():
    weights = np.random.default_rng(0).standard_normal(cc.OBS_SHAPE).astype(np.float32)

    def searched(**options):
        search = cc.ChessSearch([cc.Position()], **{"sims": 400, "seed": 1, "puct": True, **options})
        while (obs := search.next_batch()) is not None:
            key = (obs * weights).sum(axis=(1, 2, 3))
            logits = np.sin(np.outer(1.0 + key, np.arange(cc.POLICY_LEN))).astype(np.float32)
            search.submit(logits, np.tanh(key).astype(np.float32))
        return search.root_detail()

    default = searched()
    assert default == searched(cpuct=1.745, fpu_reduction=0.330, policy_temperature=1.359)
    assert default == searched(seed=5, root_noise=False, max_considered=2)  # none of these is read
    assert default != searched(cpuct=4.0)
    assert default != searched(fpu_reduction=0.0)
    assert default != searched(policy_temperature=1.0)
    visits = [row[3] for row in default]
    assert sum(visits) == 400 and visits[0] == max(visits)


def test_puct_is_the_search_that_plays(tmp_path, capsys):
    planes, h, w = cc.OBS_SHAPE
    torch.manual_seed(0)
    save_checkpoint(tmp_path / "gen1.pt",
                    Net(planes, (h, w), cc.POLICY_LEN, blocks=1, channels=8, policy_head="conv"))
    eng = uci.Engine(tmp_path, 1, 8, "cpu")
    assert eng.search == "puct"
    eng.handle("uci")
    said = capsys.readouterr().out
    assert "option name Search type combo default puct" in said
    assert "option name Leaves type spin default 0 min 0" in said


def test_the_call_width_follows_the_path_the_network_takes(engine):
    engine.leaves, engine.search = 0, "puct"
    assert engine.width() == 32  # an eager call, as on the CPU here
    engine.device = "cuda"  # only the name is read
    assert engine.width() == 128
    engine.inference = "tensorrt"
    assert engine.width() == 64
    engine.inference = "eager"
    assert engine.width() == 32
    engine.inference, engine.search = "auto", "gumbel"
    assert engine.width() == 32
    engine.handle("setoption name Leaves value 48")
    assert engine.width() == 48
    engine.handle("setoption name Leaves value 0")
    assert engine.width() == 32


def test_the_time_early_stops_leave_is_spent_on_later_moves(engine):
    """The clock share of a move is divided by the share of it moves have been using."""
    clock = "wtime 60000 btime 60000 winc 1000 binc 1000".split()
    plain = engine.seconds_available(clock)
    assert plain == pytest.approx(3.0 - uci.MOVE_OVERHEAD)

    engine.handle("setoption name Search value puct")
    engine.handle("setoption name EarlyStop value 133")
    assert engine.time_use == 1.0 and engine.seconds_available(clock) == plain

    # One legal move: the search uses next to nothing of its two seconds.
    engine.handle("position fen k7/8/8/8/8/8/6q1/7K w - - 0 1")
    go(engine, "go movetime 2000")
    once = engine.time_use
    assert 1.0 - uci.TIME_USE_RATE <= once < 1.0 - 0.9 * uci.TIME_USE_RATE
    assert engine.seconds_available(clock) == pytest.approx(3.0 / once - uci.MOVE_OVERHEAD)
    for _ in range(12):
        go(engine, "go movetime 2000")
    assert engine.time_use == uci.TIME_USE_FLOOR

    # Never more than `CLOCK_SHARE` of the clock, and a hard `movetime` is not stretched.
    low = "wtime 2000 btime 2000 winc 1000 binc 1000".split()
    assert engine.seconds_available(low) == pytest.approx(1.0 - uci.MOVE_OVERHEAD)
    assert engine.seconds_available(["movetime", "2000"]) <= 2.0

    # Setting the option starts the estimate again; with it off nothing is scaled or learnt.
    engine.handle("setoption name EarlyStop value 0")
    assert engine.time_use == 1.0
    go(engine, "go movetime 300")
    assert engine.time_use == 1.0 and engine.seconds_available(clock) == plain
