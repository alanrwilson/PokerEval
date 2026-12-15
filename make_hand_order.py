#!/usr/bin/env python3
"""
Regenerate hand_ranges.HAND_ORDER: every starting hand class ranked by its
all-in equity against one random hand (Monte Carlo).

    python make_hand_order.py [trials_per_class]
"""

import sys

from hand_ranges import ALL_CLASSES, ALL_COMBOS, class_combos
from poker_engine import monte_carlo_equity


def main():
    trials = int(sys.argv[1]) if len(sys.argv) > 1 else 400_000
    equities = {}
    for i, cls in enumerate(ALL_CLASSES):
        result = monte_carlo_equity([class_combos(cls), ALL_COMBOS], trials=trials, seed=i)
        equities[cls] = result.equity(0)
        print(f"{cls:4} {equities[cls]:.4f}", file=sys.stderr)
    order = sorted(ALL_CLASSES, key=lambda c: -equities[c])
    words = " ".join(order)
    print("HAND_ORDER = (")
    line = ""
    for word in words.split():
        if len(line) + len(word) + 1 > 86:
            print(f'    "{line}"')
            line = ""
        line += word + " "
    print(f'    "{line.rstrip()}"')
    print(").split()")


if __name__ == "__main__":
    main()
