# SPDX-License-Identifier: Apache-2.0
"""When the cards stood idle, from the lines of cards.c."""
from __future__ import annotations

import bisect
from dataclasses import dataclass
from pathlib import Path

Span = tuple[int, int]
JOIN = 1000  # two pieces of work so few nanoseconds apart follow each other: the card itself needs that long from one to the next
LETTER = 5000  # a copy or a fill that takes less is an order on its way, not work: a card that waits for its orders stands still


@dataclass(frozen=True)
class Idle:
    """One card in one stretch of time."""
    card: int
    seconds: float
    share: float  # of the time in which it did nothing
    gaps: list[Span]  # the times in which it did nothing, but for the shortest

    def above(self, micros: float) -> list[float]:
        return [(b - a) / 1000 for a, b in self.gaps if b - a >= 1000 * micros]


def read(path: Path, begin: int, end: int) -> dict[int, list[Span]]:
    """The work of each card between two moments, one behind the other."""
    spans: dict[int, list[Span]] = {}
    timeless = 0
    for line in path.read_text().splitlines():
        word = line.split()
        if word[0] == "lost":
            raise ValueError(f"the timeline lost {word[1]} pieces of work")
        if word[0] == "timeless":
            timeless += 1
            continue
        if len(word) != 4:
            continue  # the last line may be half written
        a, b = int(word[2]), int(word[3])
        if word[1] in ("copy", "fill") and b - a < LETTER:
            continue
        if a and b > begin and a < end:
            spans.setdefault(int(word[0]), []).append((max(a, begin), min(b, end)))
    if timeless:
        raise ValueError(f"the driver had no time for {timeless} pieces of work: start the server with CARDS_LAUNCHES=1, too")
    return {card: together(all_) for card, all_ in sorted(spans.items())}


def together(spans: list[Span]) -> list[Span]:
    """Work on several queues at one time counts once."""
    out: list[Span] = []
    for a, b in sorted(spans):
        if out and a <= out[-1][1] + JOIN:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def idle(card: int, work: list[Span], begin: int, end: int) -> Idle:
    edges = [(begin, begin), *work, (end, end)]
    gaps = [(a[1], b[0]) for a, b in zip(edges, edges[1:]) if b[0] > a[1]]
    return Idle(card, (end - begin) / 1e9, sum(b - a for a, b in gaps) / (end - begin), gaps)


def around(work: list[Span], moment: int) -> int | None:
    """How long the card did nothing around a moment: 0 if it was at work then, None if nothing is known on one side of it."""
    at = bisect.bisect_right([a for a, _ in work], moment)
    if at and moment < work[at - 1][1]:
        return 0
    return work[at][0] - work[at - 1][1] if 0 < at < len(work) else None
