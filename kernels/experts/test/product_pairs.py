# SPDX-License-Identifier: Apache-2.0
"""Time two already checked launches in both orders on the same queue."""
from collections.abc import Callable
from statistics import median

from six import Card


def pairs(card: Card, name: str, stock: Callable[[], None], run: Callable[[], None], calls: int) -> None:
    if "V100" not in card.name:
        raise RuntimeError(f"INCONCLUSIVE speed on {card.name}, need V100")
    for work in (stock, run):
        card.microseconds(work, calls)
    old, new = [], []
    for i in range(8):
        order = ((stock, old), (run, new))
        for work, times in (reversed(order) if i % 2 else order):
            times.append(card.microseconds(work, calls))
    gains = [a-b for a, b in zip(old, new)]
    spread = max(old)-min(old)
    verdict = "faster" if min(gains) > spread else "slower" if max(gains) < -spread else "INCONCLUSIVE"
    print(f"{name} us, {calls} calls per side, 8 pairs, {verdict}")
    print("  old", " ".join(f"{t:.2f}" for t in old))
    print("  new", " ".join(f"{t:.2f}" for t in new))
    print(f"  median {median(old):.2f} -> {median(new):.2f}, paired saving {min(gains):+.2f}..{max(gains):+.2f}")
