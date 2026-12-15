# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

PySide6 desktop Texas Hold'em equity calculator for specific hands and ranges, a clean-room rebuild
of the PokerStove utility's features. Structure and UI conventions mirror the sibling `RandomDecisions`
and `HoldemDatabase` projects. Nothing here comes from the PokerStove Windows binary: its license
forbids reverse engineering, so features come from its public changelog and observed behavior.

## Modules

- `poker_engine.py` — pure logic, no GUI code. Cards are ints `rank * 4 + suit` (rank 0 = deuce).
  `evaluate_many()` scores an (n, 5..7) card array with numpy: `_rank_masks()` folds cards into
  bit-sliced rank masks (ge1..ge4 plus four per-suit masks) and `_score_masks()` turns them into
  `category << 26 | primary << 13 | kickers`, where primary/kickers are 13-bit rank masks, so a larger
  score always wins. Board masks are folded once per board and shared across players.
  `enumerate_equity()` walks every non-conflicting hole-card assignment against every board;
  `monte_carlo_equity()` rejection-samples assignments (uniform over valid ones) and draws boards with
  `_draw_cards()`. Both take `progress`/`cancelled` callbacks and return an `EquityResult`
  (wins, ties, tie shares, hand-type counts per player).
- `hand_ranges.py` — pure logic. 13x13 grid (row/col 0 = ace; above the diagonal suited, below
  offsuit), `parse_range()` / `format_range()` for text like `TT+, A5s-A2s, KQo, AhKh, 15%, random`,
  and `top_percent()` using `HAND_ORDER`.
- `pokereval_widgets.py` — reusable widgets: `HandGrid` (click/drag, Alt = add better hands,
  Ctrl = suited+offsuit, Shift = add only; partial classes fill from the bottom), `RangeDialog`,
  `CardPickerDialog`.
- `pokereval.py` — `PokerEvalGUI(QMainWindow)`: 10 player rows, board/dead cards, Evaluate /
  Enumerate all / Monte Carlo / Stop. `EquityWorker(QThread)` runs the engine and streams snapshots.
- `make_hand_order.py` — regenerates `HAND_ORDER` (equity of each class vs. one random hand).
- `run_pokereval.py` — quick-start wrapper.

## Key Details

- Evaluate enumerates exactly when the deal count is at most `AUTO_EXACT_LIMIT` (5M games), otherwise
  runs Monte Carlo with the chosen number of games.
- Equity = (outright wins + tie shares) / games, where a split pot gives each winner 1/n.
- Exact results are checked in `tests/` against the original open-source PokerStove C++ engine
  (`ps-eval`, BSD); keep those expectations exact when changing the evaluator.
- Inputs persist via `QSettings("PokerEval", "PokerEval")`.

## Running

```bash
pip install -r requirements.txt
python pokereval.py
python -m pytest
```
