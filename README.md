# PokerEval

A Texas Hold'em equity calculator. Enter two to ten hands or ranges, an optional board and dead
cards, and PokerEval tells you how often each one wins.

- Exact enumeration of every possible deal, or Monte Carlo sampling for wide ranges
- Hands (`AhKh`) or ranges (`TT+, AQs+, A5s-A2s, KQo, 15%, random`)
- 13x13 range grid with drag-select, top-X% slider and quick buttons
- Board and dead-card pickers
- Win, tie and equity per player, plus the hand types each makes by the river
- Live results while it runs; stop at any time

## Running

```bash
pip install -r requirements.txt
python pokereval.py
```

Ctrl+Enter evaluates, Esc stops.

## Tests

```bash
python -m pytest
```

Exact results are checked against the open-source PokerStove C++ engine.

## Credits

Inspired by PokerStove by Andrew Prock. PokerEval is an independent rebuild and contains no
PokerStove code; its test expectations come from the BSD-licensed PokerStove engine
(https://github.com/andrewprock/pokerstove).
