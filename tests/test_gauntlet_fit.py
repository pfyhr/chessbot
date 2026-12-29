"""The gauntlet's rating fit, on results made from known ratings."""

from __future__ import annotations

import importlib.util
import itertools
import math
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "gauntlet_fit", Path(__file__).parent.parent / "bench" / "gauntlet_fit.py")
fit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fit)

TRUE = {"lc0-96x8@800": 0.0, "a": -210.0, "b": -60.0, "c": 130.0, "d": 320.0}


def pairing(a: str, b: str, ra: float, rb: float, games: int, draws: float = 0.3):
    """Whole-number results whose score is the model's, a share of them drawn."""
    e = fit.expected(ra, rb)
    d = round(games * min(draws, 2 * e, 2 * (1 - e)))
    w = round(games * e - d / 2)
    return (a, b, w, d, games - w - d)


def round_robin(games: int):
    return [pairing(a, b, TRUE[a], TRUE[b], games)
            for a, b in itertools.combinations(TRUE, 2)]


def test_the_pool_fit_finds_the_ratings_it_was_made_from():
    ratings, errors = fit.fit_pool(round_robin(100_000))
    for name, true in TRUE.items():
        assert ratings[name] == pytest.approx(true, abs=0.5)
    assert errors["lc0-96x8@800"] == 0


def test_a_net_is_rated_against_the_fixed_pool():
    rows = [pairing("net", opp, 45.0, r, 100_000) for opp, r in TRUE.items()]
    r, err = fit.rate(rows, TRUE)
    assert r == pytest.approx(45.0, abs=0.5)
    assert 0 < err < 3


def test_it_does_not_matter_which_side_of_the_line_the_net_is_on():
    rows = [pairing("net", opp, 45.0, r, 2000) for opp, r in TRUE.items()]
    flipped = [(b, a, l, d, w) for a, b, w, d, l in rows]
    assert fit.rate(flipped, TRUE) == pytest.approx(fit.rate(rows, TRUE))


def test_the_error_shrinks_with_the_root_of_the_games():
    few = fit.rate([pairing("net", o, 45.0, r, 400) for o, r in TRUE.items()], TRUE)[1]
    many = fit.rate([pairing("net", o, 45.0, r, 1600) for o, r in TRUE.items()], TRUE)[1]
    assert few / many == pytest.approx(2.0, rel=0.05)


def test_one_pairing_gives_the_usual_match_error():
    # 100 games, 64 won, 30 drawn, 6 lost: +230 Elo. The error from the three
    # outcomes, pushed through the slope of the Elo curve at that score.
    r, err = fit.rate([("net", "lc0-96x8@800", 64, 30, 6)], {"lc0-96x8@800": 0.0})
    score = 0.79
    assert r == pytest.approx(-400 * math.log10(1 / score - 1), abs=0.01)
    sd = math.sqrt((0.64 + 0.30 / 4 - score * score) / 100)
    assert err == pytest.approx(1.959964 * sd / (fit.C * score * (1 - score)), rel=1e-6)


def test_draws_make_the_error_smaller_than_wins_and_losses():
    drawn = fit.rate([("net", "lc0-96x8@800", 20, 60, 20)], {"lc0-96x8@800": 0.0})[1]
    decided = fit.rate([("net", "lc0-96x8@800", 50, 0, 50)], {"lc0-96x8@800": 0.0})[1]
    assert drawn < 0.7 * decided


def test_a_clean_sweep_has_no_rating():
    with pytest.raises(ValueError, match="no rating fits"):
        fit.rate([("net", "a", 40, 0, 0)], TRUE)
    with pytest.raises(ValueError, match="no rating fits"):
        fit.fit_pool([("a", "lc0-96x8@800", 0, 0, 40), ("a", "b", 0, 0, 40),
                      ("b", "lc0-96x8@800", 20, 0, 20)])


def test_a_pairing_outside_the_pool_is_refused():
    with pytest.raises(ValueError, match="has to be in the pool"):
        fit.rate([("net", "stranger", 10, 10, 10)], TRUE)


def test_the_file_format_round_trips(tmp_path):
    path = tmp_path / "pool.tsv"
    rows = round_robin(200)
    path.write_text("# made for the test\n" + "".join(
        f"{a}\t{b}\t{w}\t{d}\t{l}\n" for a, b, w, d, l in rows))
    assert fit.read(path) == rows
