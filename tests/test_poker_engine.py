"""Engine tests. Exact expectations come from the original PokerStove C++ engine (ps-eval)."""

import pytest

from poker_engine import (
    EquityError, category_of, enumerate_equity, enumeration_size, evaluate, monte_carlo_equity,
    parse_cards,
)


def hands(*texts):
    """'AhKh' -> [[(card, card)]] ranges, one specific hand per player."""
    return [[tuple(sorted(parse_cards(t)))] for t in texts]


@pytest.mark.parametrize("cards, category", [
    ("AhKhQhJhTh", "Straight flush"),
    ("Ac2c3c4c5c", "Straight flush"),
    ("AsAdAhAcKs", "Four of a kind"),
    ("KsKdKhQcQs", "Full house"),
    ("2s7s9sJsKs", "Flush"),
    ("2c3d4h5s6c", "Straight"),
    ("Ac2d3h4s5c", "Straight"),
    ("2s2d2h9cKs", "Three of a kind"),
    ("2s2d9h9cKs", "Two pair"),
    ("2s2d8h9cKs", "Pair"),
    ("2s4d8h9cKs", "High card"),
    ("2h3h4h5h7h2c2d", "Flush"),
    ("KsKdKhQcQsQdJc", "Full house"),
])
def test_categories(cards, category):
    assert category_of(evaluate(parse_cards(cards))) == category


@pytest.mark.parametrize("better, worse", [
    ("2c3d4h5s6c", "Ac2d3h4s5c"),            # six-high straight beats the wheel
    ("AsAdKhKcQs", "AsAdKhKcJs"),            # kicker decides two pair
    ("AsAdKhKcQsQdJc", "AsAdKhKcJsTd9c"),    # best five of seven
    ("KsKdKhAcAs", "QsQdQhAcAd"),            # full house: trips first
    ("AhJh9h5h3h", "AhJh9h5h2h"),            # flush: all five cards count
])
def test_ordering(better, worse):
    assert evaluate(parse_cards(better)) > evaluate(parse_cards(worse))


def test_split_pot_scores_equal():
    assert evaluate(parse_cards("AsKd5h6c7c8d9s")) == evaluate(parse_cards("AhKc5h6c7c8d9s"))


def test_aa_vs_kk_exact():
    result = enumerate_equity(hands("AcAs", "KhKd"))
    assert result.games == 1_712_304
    assert (result.players[0].wins, result.players[0].tie_shares) == (1_388_072, 3269)
    assert (result.players[1].wins, result.players[1].tie_shares) == (317_694, 3269)
    assert result.players[0].ties == 6538
    assert result.equity(0) == pytest.approx(0.812555, abs=1e-6)


def test_three_way_preflop_exact():
    result = enumerate_equity(hands("AhKh", "QsQd", "7c8c"))
    assert [p.wins for p in result.players] == [526_634, 537_737, 304_140]
    assert [round(result.equity(i), 6) for i in range(3)] == [0.384738, 0.392838, 0.222423]


@pytest.mark.parametrize("players, board, wins", [
    (("AhKh", "QsQd", "7c8c"), "2h5h9c", [483, 276, 144]),
    (("AsKd", "2c2d"), "Ks7d2h", [19, 971]),
    (("AhKh", "QsQd", "7c8c"), "2h5h9cTd", [15, 21, 6]),
])
def test_postflop_exact(players, board, wins):
    result = enumerate_equity(hands(*players), parse_cards(board))
    assert [p.wins for p in result.players] == wins


def test_ranges_exact():
    aces = [tuple(sorted(parse_cards(t))) for t in ("AcAd", "AhAs")]
    kings = [tuple(sorted(parse_cards(t))) for t in ("KcKd", "KhKs")]
    result = enumerate_equity([aces, kings])
    assert [p.wins for p in result.players] == [5_596_816, 1_220_708]
    assert result.players[0].tie_shares == 15_846


def test_dead_cards_remove_combos():
    aces = [tuple(sorted(parse_cards(t))) for t in ("AcAd", "AhAs")]
    with_dead = enumeration_size([aces, hands("KhKd")[0]], dead=parse_cards("Ac"))
    assert with_dead == 1 * 1_533_939      # only AhAs survives; C(47, 5) boards


def test_monte_carlo_close_to_exact():
    result = monte_carlo_equity(hands("AcAs", "KhKd"), trials=400_000, seed=7)
    assert result.games == 400_000
    assert result.equity(0) == pytest.approx(0.812555, abs=0.003)


def test_cancel_returns_partial_result():
    calls = iter([False, True])
    result = enumerate_equity(hands("AcAs", "KhKd"), cancelled=lambda: next(calls, True))
    assert not result.complete
    assert 0 < result.games < 1_712_304


@pytest.mark.parametrize("ranges, board, dead", [
    (hands("AcAs"), "", ""),                          # one player
    (hands("AcAs", "KhKd"), "AcKs2d", ""),             # hole card on the board
    (hands("AcAs", "KhKd"), "2c3c", "2c"),             # board card also dead
    (hands("AcAs", "AcKd"), "", ""),                   # players share a card
])
def test_bad_inputs(ranges, board, dead):
    with pytest.raises(EquityError):
        enumerate_equity(ranges, parse_cards(board), parse_cards(dead))
