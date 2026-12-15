#!/usr/bin/env python3
"""
PokerEval engine
Texas Hold'em hand evaluation and equity calculation (numpy, no GUI code)

Cards are ints 0..51: rank * 4 + suit, rank 0 = deuce .. 12 = ace, suits "cdhs".
Hands are scored so that a larger score always wins:
    score = category << 26 | primary << 13 | kickers
where primary and kickers are 13-bit rank masks.  Comparing two masks as integers
orders them the same way as comparing their ranks from the top down.
"""

import itertools
import time
from functools import lru_cache
from math import comb
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np

RANKS = "23456789TJQKA"
SUITS = "cdhs"
DECK_SIZE = 52

CATEGORY_NAMES = [
    "High card", "Pair", "Two pair", "Three of a kind", "Straight",
    "Flush", "Full house", "Four of a kind", "Straight flush",
]

Combo = Tuple[int, int]

# Rows evaluated per numpy batch; bounds memory to a few hundred MB at 10 players.
BATCH_ROWS = 100_000


# ---------------------------------------------------------------------------
# Cards
# ---------------------------------------------------------------------------

def parse_card(text: str) -> int:
    """'Ah' -> card int. Raises ValueError on bad input."""
    if len(text) != 2:
        raise ValueError(f"Bad card '{text}'")
    rank = RANKS.find(text[0].upper())
    suit = SUITS.find(text[1].lower())
    if rank < 0 or suit < 0:
        raise ValueError(f"Bad card '{text}'")
    return rank * 4 + suit


def card_str(card: int) -> str:
    return RANKS[card // 4] + SUITS[card % 4]


def parse_cards(text: str) -> List[int]:
    """'AhKd Qs' or 'AhKdQs' -> card ints. Raises ValueError on bad or repeated cards."""
    compact = "".join(text.replace(",", " ").split())
    if len(compact) % 2:
        raise ValueError(f"Bad card list '{text}'")
    cards = [parse_card(compact[i:i + 2]) for i in range(0, len(compact), 2)]
    if len(set(cards)) != len(cards):
        raise ValueError(f"Repeated card in '{text}'")
    return cards


def cards_str(cards: Sequence[int]) -> str:
    return "".join(card_str(c) for c in cards)


# ---------------------------------------------------------------------------
# Rank-mask lookup tables
# ---------------------------------------------------------------------------

def _build_tables():
    n = 1 << 13
    top = np.zeros((6, n), dtype=np.int64)       # top[k][mask] = mask of its k highest bits
    straight = np.zeros(n, dtype=np.int64)       # bit of the straight's top card, 0 if none
    popcount = np.zeros(n, dtype=np.int64)
    for mask in range(n):
        bits = [r for r in range(12, -1, -1) if mask >> r & 1]
        popcount[mask] = len(bits)
        for k in range(1, 6):
            top[k][mask] = sum(1 << r for r in bits[:k])
        for high in range(12, 3, -1):
            run = 0b11111 << (high - 4)
            if mask & run == run:
                straight[mask] = 1 << high
                break
        else:
            wheel = (1 << 12) | 0b1111
            if mask & wheel == wheel:
                straight[mask] = 1 << 3
    return top, straight, popcount


_TOP, _STRAIGHT, _POPCOUNT = _build_tables()
_RANK_BIT = (1 << np.arange(13)).astype(np.int64)
_CARD_RANK_BIT = _RANK_BIT[np.arange(DECK_SIZE) // 4]
_CARD_SUITED_BIT = _CARD_RANK_BIT << (13 * (np.arange(DECK_SIZE) % 4))


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def _rank_masks(cards: np.ndarray, start: Optional[Tuple[np.ndarray, ...]] = None):
    """Fold an (n, k) card array into bit-sliced rank masks (ge1, ge2, ge3, ge4, suited).

    geN has a rank's bit set once N cards of that rank are seen; suited holds four
    13-bit rank masks, one per suit. `start` continues from earlier masks without
    modifying them, so shared board cards are folded once per board.
    """
    if start is None:
        ge1, ge2, ge3, ge4, suited = (np.zeros(cards.shape[0], dtype=np.int64) for _ in range(5))
    else:
        ge1, ge2, ge3, ge4, suited = (m.copy() for m in start)
    for i in range(cards.shape[1]):
        bit = _CARD_RANK_BIT[cards[:, i]]
        ge4 |= ge3 & bit
        ge3 |= ge2 & bit
        ge2 |= ge1 & bit
        ge1 |= bit
        suited |= _CARD_SUITED_BIT[cards[:, i]]
    return ge1, ge2, ge3, ge4, suited


def evaluate_many(hands: np.ndarray) -> np.ndarray:
    """Score each row of an (n, 5..7) card array. Returns int64 scores."""
    return _score_masks(_rank_masks(np.asarray(hands)))


def _score_masks(masks) -> np.ndarray:
    rank_mask, ge2, ge3, ge4, suited = masks
    flush_mask = np.zeros_like(rank_mask)
    for s in range(4):
        mask = (suited >> (13 * s)) & 0x1FFF
        flush_mask = np.where(_POPCOUNT[mask] >= 5, mask, flush_mask)
    has_flush = flush_mask > 0

    top1, top2, top3, top5 = _TOP[1], _TOP[2], _TOP[3], _TOP[5]
    straight_flush = _STRAIGHT[flush_mask]
    quad = top1[ge4]
    trip = top1[ge3]
    full_pair = top1[ge2 & ~trip]
    straight = _STRAIGHT[rank_mask]
    two_pair = top2[ge2]
    pair = top1[ge2]

    def score(category, primary, kickers=0):
        return (np.int64(category) << 26) | (primary << 13) | kickers

    return np.select(
        [
            straight_flush > 0,
            quad > 0,
            (trip > 0) & (full_pair > 0),
            has_flush,
            straight > 0,
            trip > 0,
            _POPCOUNT[ge2] >= 2,
            pair > 0,
        ],
        [
            score(8, straight_flush),
            score(7, quad, top1[rank_mask & ~quad]),
            score(6, trip, full_pair),
            score(5, 0, top5[flush_mask]),
            score(4, straight),
            score(3, trip, top2[rank_mask & ~trip]),
            score(2, two_pair, top1[rank_mask & ~two_pair]),
            score(1, pair, top3[rank_mask & ~pair]),
        ],
        default=score(0, 0, top5[rank_mask]),
    )


def evaluate(cards: Sequence[int]) -> int:
    """Score one 5-7 card hand."""
    return int(evaluate_many(np.array([cards]))[0])


def category_of(score: int) -> str:
    return CATEGORY_NAMES[score >> 26]


# ---------------------------------------------------------------------------
# Equity
# ---------------------------------------------------------------------------

@dataclass
class PlayerResult:
    wins: int = 0              # pots won outright
    ties: int = 0              # pots split
    tie_shares: float = 0.0    # sum of 1/n over split pots

    def equity(self, games: int) -> float:
        return (self.wins + self.tie_shares) / games if games else 0.0


@dataclass
class EquityResult:
    players: List[PlayerResult]
    games: int = 0
    exact: bool = False
    complete: bool = True
    elapsed: float = 0.0
    hand_categories: List[List[int]] = field(default_factory=list)  # [player][category] counts

    def equity(self, player: int) -> float:
        return self.players[player].equity(self.games)

    def win(self, player: int) -> float:
        return self.players[player].wins / self.games if self.games else 0.0

    def tie(self, player: int) -> float:
        return self.players[player].ties / self.games if self.games else 0.0


class EquityError(ValueError):
    """Inputs that cannot be evaluated (conflicting cards, empty ranges...)."""


ProgressFn = Callable[[EquityResult], None]
CancelFn = Callable[[], bool]


def _usable_combos(ranges: Sequence[Sequence[Combo]], blocked: set) -> List[np.ndarray]:
    usable = []
    for i, rng in enumerate(ranges):
        combos = sorted({tuple(sorted(c)) for c in rng if c[0] not in blocked and c[1] not in blocked})
        if not combos:
            raise EquityError(f"Player {i + 1} has no hands left after removing board and dead cards")
        usable.append(np.array(combos, dtype=np.int64))
    return usable


def _check_inputs(ranges, board, dead) -> set:
    if len(ranges) < 2:
        raise EquityError("Need at least two players")
    if len(board) > 5:
        raise EquityError("Board has more than five cards")
    blocked = set(board) | set(dead)
    if len(blocked) != len(board) + len(dead):
        raise EquityError("Board and dead cards overlap")
    if len(blocked) + 2 * len(ranges) + (5 - len(board)) > DECK_SIZE:
        raise EquityError("Not enough cards left in the deck")
    return blocked


class _Accumulator:
    def __init__(self, n_players: int, exact: bool):
        self.result = EquityResult([PlayerResult() for _ in range(n_players)], exact=exact)
        self.result.hand_categories = [[0] * len(CATEGORY_NAMES) for _ in range(n_players)]
        self._start = time.perf_counter()

    def add(self, holes: np.ndarray, boards: np.ndarray):
        """holes: (n, players, 2); boards: (n, 5)."""
        n, players = holes.shape[0], holes.shape[1]
        scores = np.empty((n, players), dtype=np.int64)
        board_masks = _rank_masks(boards)
        for p in range(players):
            scores[:, p] = _score_masks(_rank_masks(holes[:, p, :], board_masks))
        best = scores.max(axis=1, keepdims=True)
        winners = scores == best
        n_winners = winners.sum(axis=1)
        solo = n_winners == 1
        share = np.where(solo, 0.0, 1.0 / n_winners)
        res = self.result
        for p in range(players):
            won = winners[:, p]
            res.players[p].wins += int((won & solo).sum())
            res.players[p].ties += int((won & ~solo).sum())
            res.players[p].tie_shares += float(share[won].sum())
            cats = np.bincount(scores[:, p] >> 26, minlength=len(CATEGORY_NAMES))
            for c, count in enumerate(cats):
                res.hand_categories[p][c] += int(count)
        res.games += n

    def snapshot(self, complete: bool) -> EquityResult:
        self.result.elapsed = time.perf_counter() - self._start
        self.result.complete = complete
        return self.result


def count_assignments(ranges: Sequence[Sequence[Combo]], board: Sequence[int] = (),
                      dead: Sequence[int] = (), limit: int = 10_000_000) -> int:
    """Number of non-conflicting hole-card assignments, counted up to `limit`."""
    blocked = _check_inputs(ranges, board, dead)
    return sum(1 for _ in itertools.islice(_assignments(_usable_combos(ranges, blocked)), limit))


def enumeration_size(ranges, board=(), dead=(), limit: int = 10_000_000) -> int:
    """Total games an exhaustive enumeration would evaluate (stops counting just past `limit`)."""
    remaining = DECK_SIZE - len(board) - len(dead) - 2 * len(ranges)
    boards = comb(remaining, 5 - len(board))
    return count_assignments(ranges, board, dead, limit // boards + 1) * boards


def enumerate_equity(ranges: Sequence[Sequence[Combo]], board: Sequence[int] = (),
                     dead: Sequence[int] = (), progress: Optional[ProgressFn] = None,
                     cancelled: Optional[CancelFn] = None,
                     progress_interval: float = 0.25) -> EquityResult:
    """Exact equity: every non-conflicting hole-card assignment against every board."""
    blocked = _check_inputs(ranges, board, dead)
    usable = _usable_combos(ranges, blocked)
    players = len(ranges)
    need = 5 - len(board)
    remaining = DECK_SIZE - len(blocked) - 2 * players
    board_idx = _combination_indices(remaining, need)
    known = np.array(board, dtype=np.int64)
    base_free = np.ones(DECK_SIZE, dtype=bool)
    base_free[list(blocked)] = False

    acc = _Accumulator(players, exact=True)
    per_chunk = max(1, BATCH_ROWS // len(board_idx))
    last_report = time.perf_counter()

    for holes in _assignment_chunks(usable, per_chunk):
        if cancelled and cancelled():
            return acc.snapshot(complete=False)
        a = holes.shape[0]
        free = np.tile(base_free, (a, 1))
        free[np.arange(a)[:, None], holes.reshape(a, -1)] = False
        deck = (np.flatnonzero(free) % DECK_SIZE).reshape(a, remaining)
        drawn = deck[:, board_idx]                                  # (a, nboards, need)
        boards = np.concatenate(
            [np.broadcast_to(known, drawn.shape[:2] + known.shape), drawn], axis=2
        ).reshape(-1, 5)
        hole_rows = np.repeat(holes, len(board_idx), axis=0)
        for start in range(0, len(boards), BATCH_ROWS):
            acc.add(hole_rows[start:start + BATCH_ROWS], boards[start:start + BATCH_ROWS])
            if cancelled and cancelled():
                return acc.snapshot(complete=False)
            now = time.perf_counter()
            if progress and now - last_report >= progress_interval:
                progress(acc.snapshot(complete=False))
                last_report = now

    if acc.result.games == 0:
        raise EquityError("The players' hands always conflict with each other")
    return acc.snapshot(complete=True)


@lru_cache(maxsize=8)
def _combination_indices(n: int, k: int) -> np.ndarray:
    """All k-subsets of range(n) as an (n choose k, k) array (read-only, cached)."""
    flat = np.fromiter(itertools.chain.from_iterable(itertools.combinations(range(n), k)),
                       dtype=np.int64, count=comb(n, k) * k)
    flat = flat.reshape(comb(n, k), k)
    flat.flags.writeable = False
    return flat


def _assignments(usable: List[np.ndarray]):
    """Yield every non-conflicting hole-card assignment as a tuple of combos."""
    combos = [[(int(a), int(b), (1 << int(a)) | (1 << int(b))) for a, b in u] for u in usable]
    last = len(combos)

    def walk(p: int, used: int, picked: list):
        if p == last:
            yield tuple(picked)
            return
        for a, b, bits in combos[p]:
            if used & bits:
                continue
            picked.append((a, b))
            yield from walk(p + 1, used | bits, picked)
            picked.pop()

    yield from walk(0, 0, [])


def _assignment_chunks(usable: List[np.ndarray], per_chunk: int):
    """Yield (n, players, 2) arrays of non-conflicting hole-card assignments."""
    it = _assignments(usable)
    while True:
        chunk = list(itertools.islice(it, per_chunk))
        if not chunk:
            return
        yield np.array(chunk, dtype=np.int64)


def monte_carlo_equity(ranges: Sequence[Sequence[Combo]], board: Sequence[int] = (),
                       dead: Sequence[int] = (), trials: int = 1_000_000,
                       progress: Optional[ProgressFn] = None,
                       cancelled: Optional[CancelFn] = None,
                       seed: Optional[int] = None,
                       progress_interval: float = 0.25) -> EquityResult:
    """Sampled equity. Hole cards are drawn uniformly from the non-conflicting assignments
    (rejection sampling), then the rest of the board from the remaining deck."""
    blocked = _check_inputs(ranges, board, dead)
    usable = _usable_combos(ranges, blocked)
    players = len(ranges)
    need = 5 - len(board)
    known = np.array(board, dtype=np.int64)
    rng = np.random.default_rng(seed)
    blocked_bits = np.uint64(sum(1 << c for c in blocked))

    acc = _Accumulator(players, exact=False)
    last_report = time.perf_counter()
    rejected_streak = 0

    while acc.result.games < trials:
        if cancelled and cancelled():
            return acc.snapshot(complete=False)
        n = min(BATCH_ROWS, trials - acc.result.games)
        holes = np.stack([u[rng.integers(0, len(u), size=n)] for u in usable], axis=1)  # (n, p, 2)
        ok = np.bitwise_count(_card_bits(holes.reshape(n, -1))) == 2 * players
        holes = holes[ok]
        if len(holes) == 0:
            rejected_streak += 1
            if rejected_streak >= 20:
                raise EquityError("The players' hands (almost) always conflict with each other")
            continue
        rejected_streak = 0
        drawn = _draw_cards(rng, _card_bits(holes.reshape(len(holes), -1)) | blocked_bits, need)
        boards = np.concatenate([np.broadcast_to(known, (len(holes), len(known))), drawn], axis=1)
        acc.add(holes, boards)
        now = time.perf_counter()
        if progress and now - last_report >= progress_interval:
            progress(acc.snapshot(complete=False))
            last_report = now

    return acc.snapshot(complete=True)


def _card_bits(cards: np.ndarray) -> np.ndarray:
    """(n, k) cards -> (n,) uint64 masks with bit c set for each card c."""
    return np.bitwise_or.reduce(np.left_shift(np.uint64(1), cards.astype(np.uint64)), axis=1)


def _draw_cards(rng: np.random.Generator, used: np.ndarray, need: int) -> np.ndarray:
    """Draw `need` distinct cards per row, avoiding the cards in each row's `used` mask.
    Rows whose draw collides are redrawn, which keeps every row uniform."""
    drawn = np.empty((len(used), need), dtype=np.int64)
    pending = np.arange(len(used))
    while len(pending) and need:
        cards = rng.integers(0, DECK_SIZE, size=(len(pending), need))
        bits = _card_bits(cards)
        ok = (np.bitwise_count(bits) == need) & ((bits & used[pending]) == 0)
        drawn[pending[ok]] = cards[ok]
        pending = pending[~ok]
    return drawn


def calculate_equity(ranges, board=(), dead=(), exact_limit: int = 20_000_000, **kwargs) -> EquityResult:
    """Exact when the enumeration has at most `exact_limit` games, Monte Carlo otherwise."""
    if enumeration_size(ranges, board, dead, limit=exact_limit + 1) <= exact_limit:
        kwargs.pop("trials", None)
        kwargs.pop("seed", None)
        return enumerate_equity(ranges, board, dead, **kwargs)
    return monte_carlo_equity(ranges, board, dead, **kwargs)
