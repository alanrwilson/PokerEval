"""Range grid, parsing and formatting tests."""

import pytest

from hand_ranges import (
    ALL_CLASSES, HAND_ORDER, RangeError, TOTAL_COMBOS, cell_of, class_at, class_combos,
    format_range, parse_range, top_percent,
)


def test_grid_layout():
    assert class_at(0, 0) == "AA"
    assert class_at(0, 1) == "AKs"        # above the diagonal: suited
    assert class_at(1, 0) == "AKo"        # below the diagonal: offsuit
    assert class_at(12, 12) == "22"
    assert all(class_at(*cell_of(c)) == c for c in ALL_CLASSES)
    assert len(set(ALL_CLASSES)) == 169


def test_class_sizes():
    assert len(class_combos("AA")) == 6
    assert len(class_combos("AKs")) == 4
    assert len(class_combos("AKo")) == 12
    assert sum(len(class_combos(c)) for c in ALL_CLASSES) == TOTAL_COMBOS


@pytest.mark.parametrize("text, count", [
    ("AA", 6),
    ("AK", 16),
    ("AKs", 4),
    ("QQ+", 18),
    ("22-44", 18),
    ("A2s-A5s", 16),
    ("A9s+", 20),             # A9s ATs AJs AQs AKs
    ("KTo+", 36),             # KTo KJo KQo
    ("AhKh", 1),
    ("QQ+, AKs, AhKd", 23),
    ("random", 1326),
    ("aks qq+", 22),          # case and spaces don't matter
])
def test_parse_counts(text, count):
    assert len(parse_range(text)) == count


@pytest.mark.parametrize("text", ["AKx", "AAs", "A2s-K5s", "22-A5s", "AhAh", "Zz"])
def test_parse_errors(text):
    with pytest.raises(ValueError):
        parse_range(text)


def test_range_error_is_value_error():
    assert issubclass(RangeError, ValueError)


@pytest.mark.parametrize("text", [
    "TT+", "22-55", "AA", "A9s+", "A2s-A5s", "KQo", "AK", "TT+, AQs+, AKo", "AhKh, QsJs", "random",
])
def test_format_round_trip(text):
    combos = parse_range(text)
    assert parse_range(format_range(combos)) == combos


def test_format_is_compact():
    assert format_range(parse_range("TT, JJ, QQ, KK, AA")) == "TT+"
    assert format_range(parse_range("AKs, AKo")) == "AK"
    assert format_range(parse_range("A5s, A4s, A3s, A2s")) == "A5s-A2s"


def test_hand_order_complete():
    assert sorted(HAND_ORDER) == sorted(ALL_CLASSES)
    assert HAND_ORDER[0] == "AA" and HAND_ORDER[-1] == "32o"


def test_top_percent():
    assert top_percent(0) == set()
    assert top_percent(100) == parse_range("random")
    top5 = top_percent(5)
    assert abs(len(top5) - 0.05 * TOTAL_COMBOS) <= 6
    assert parse_range("AA") <= top5
    assert parse_range("5%") == top5
