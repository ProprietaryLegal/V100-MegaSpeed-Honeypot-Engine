# SPDX-License-Identifier: Apache-2.0
"""note.py LIBS: what the last board reports of the drafter's five guesses. The expected reports follow from the rule alone: a guess that counts has a certainty and is
a word, or the report counts for nothing; one that does not count is -1, and -2 where its certainty is no number."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[2] / "test"))
from card import Card, Kind, Room  # noqa: E402

DEAD, CUT, NAN, INF = 2**64 - 1, 1 << 32, float("nan"), float("inf")


def pack(word: int, sure: float, kept: bool) -> int:
    p = 1.0 / (1.0 + math.exp(-sure))
    q = min(4095, int(np.rint(np.float32(p) * np.float32(4095.0))))
    return (1 << 30) | (q << 18) | (int(kept) << 17) | word


# five ids, five certainties, how many words count afterwards (3 before), what stands in the guesses' places
CASES = [
    (
        [5, 6, 7, 8, 9],
        [1.0, 2.0, -3.0, 0.0, 5.0],
        3,
        [pack(w, s, True) for w, s in zip([5, 6, 7, 8, 9], [1.0, 2.0, -3.0, 0.0, 5.0])],
    ),
    (
        [5, 129279, 7 | CUT, 8 | CUT, 9 | CUT],
        [1.0, 2.0, -9.0, 0.5, 0.25],
        3,
        [
            pack(5, 1.0, True),
            pack(129279, 2.0, True),
            pack(7, -9.0, False),
            pack(8, 0.5, False),
            pack(9, 0.25, False),
        ],
    ),
    (
        [5, 129279, DEAD, DEAD, DEAD],
        [1.0, 2.0, -9.0, 0.5, 0.25],
        3,
        [pack(5, 1.0, True), pack(129279, 2.0, True), -1, -1, -1],
    ),
    (
        [5, 6, DEAD, DEAD, DEAD],
        [1.0, 2.0, NAN, NAN, -INF],
        3,
        [pack(5, 1.0, True), pack(6, 2.0, True), -2, -2, -2],
    ),
    ([DEAD] * 5, [NAN] * 5, 3, [-2] * 5),
    (
        [5, 6, DEAD, DEAD, DEAD],
        [1.0, NAN, NAN, NAN, NAN],
        0,
        [pack(5, 1.0, True), 6, -2, -2, -2],
    ),
    (
        [5, 129280, 7, 8, 9],
        [1.0] * 5,
        0,
        [pack(5, 1.0, True), 129280, pack(7, 1.0, True), pack(8, 1.0, True), pack(9, 1.0, True)],
    ),
    (
        [5, 6 | CUT, 129280 | CUT, 8 | CUT, 9 | CUT],
        [1.0] * 5,
        0,
        [pack(5, 1.0, True), pack(6, 1.0, False), 129280, pack(8, 1.0, False), pack(9, 1.0, False)],
    ),
]


def main() -> None:
    card = Card(0)
    draft = Kind(card, Path(sys.argv[1]), "draft")
    for ids, sure, kept, places in CASES:
        before = np.arange(100, 114, dtype=np.int32)
        before[2] = 3
        report = Room(card, before)
        confidence = Room(card, np.zeros(5, np.float32))
        trust = np.concatenate((np.full(5, 77.0), sure)).astype(np.float32)
        draft.door("spark_note", tokens=Room(card, np.array(ids, np.uint64)), trust=Room(card, trust), report=report, confidence=confidence)()
        card.wait()
        expected = before.copy()
        expected[2], expected[9:] = kept, places
        got = report.get()
        assert np.array_equal(got, expected), f"{ids} {sure}: {got} instead of {expected}"
        assert np.array_equal(confidence.get(), trust[5:], equal_nan=True)
    print(len(CASES), "reports as the rule says")


if __name__ == "__main__":
    main()
