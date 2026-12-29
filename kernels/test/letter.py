# SPDX-License-Identifier: Apache-2.0
"""The letter of a round in one launch (round/letter.h), beside the same pieces laid by the processor: every byte must be the same, on the card and in the host's
memory, and what lies between the pieces must stay.

  letter.py FOLDER [--card 0]

Pieces of 1 to 3,000 words, up to 160 at once, from the host to the card, from one place of the card to another, and from the card to the host. Ends with 0 if every
case held, 1 if one did not."""
from __future__ import annotations

import argparse
import ctypes as C
import sys
from pathlib import Path

import numpy as np

from card import Card, Kind, Room

MOST = 160
WORDS = 1 << 19  # of the memory that is written to


class Piece(C.Structure):
    _fields_ = [("to", C.c_uint64), ("from_", C.c_uint64), ("words", C.c_uint32)]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--card", type=int, default=0)
    said = parser.parse_args()
    card, dice, bad = Card(said.card), np.random.default_rng(1229), 0
    kind = Kind(card, said.folder, "round")
    send = kind.lib.round_letter
    send.argtypes = [C.POINTER(Piece), C.c_int32, C.c_void_p]

    def pinned() -> tuple[np.ndarray, int]:
        """Memory of the host that the card can reach, and where the card sees it."""
        host, there = C.c_void_p(), C.c_uint64()
        card("cuMemHostAlloc", C.byref(host), C.c_size_t(4 * WORDS), 2)
        card("cuMemHostGetDevicePointer_v2", C.byref(there), host, 0)
        return np.ctypeslib.as_array(C.cast(host, C.POINTER(C.c_uint32)), (WORDS,)), there.value

    def random() -> np.ndarray:
        return dice.integers(0, 1 << 32, WORDS, np.uint32)

    (letter, letter_at), (heard, heard_at), own = pinned(), pinned(), random()
    here, store = Room(card, own), Room(card, own)

    def case(name: str, lengths: list[int], ways: str) -> None:
        """`ways`: out of which of these each piece draws one: h, from the host to the card; c, within the card; b, back to the host."""
        nonlocal bad
        letter[:], heard[:], before = random(), random(), random()
        here.put(before)
        # Each piece somewhere in its own stretch of the memory, both where it comes from and where it goes.
        stretch, right, right_heard = WORDS // len(lengths), before.copy(), heard.copy()
        assert max(lengths) <= stretch
        pieces = (Piece * len(lengths))()
        for i, (at, words) in enumerate(zip(dice.permutation(len(lengths)), lengths)):
            to, from_ = (int(k) * stretch + int(dice.integers(0, stretch - words + 1)) for k in (at, i))
            way = ways[int(dice.integers(len(ways)))]
            (goal, goal_at), (source, source_at) = (right_heard, heard_at) if way == "b" else (right, here.at), (letter, letter_at) if way == "h" else (own, store.at)
            pieces[i] = Piece(goal_at + 4 * to, source_at + 4 * from_, words)
            goal[to:to + words] = source[from_:from_ + words]
        kind.said(send(pieces, len(lengths), card.queue))
        card.wait()
        wrong = [f"{(is_ != should).sum()} words {where} are wrong, the first is word {np.flatnonzero(is_ != should)[0]}"
                 for where, is_, should in (("on the card", here.get(), right), ("of the host", heard, right_heard)) if not np.array_equal(is_, should)]
        bad += bool(wrong)
        print(f"FAIL  {name}: {'; '.join(wrong)}" if wrong else f"right {name}")

    for count in (1, 2, 16, 17, 48, 49, MOST):
        for name, longest, ways in (("from the host", 40, "h"), ("within the card", 3000, "c"), ("to the host", 40, "b"), ("all three ways", 3000, "hcb")):
            case(f"{count} pieces {name}, up to {longest} words", dice.integers(1, longest + 1, count).tolist(), ways)
    case("whole kilobytes and one word more or less", [256, 257, 255, 512, 511, 513, 1, 256], "h")
    if not np.array_equal(store.get(), own):
        bad += 1
        print("FAIL  what was read is no longer what it was")

    good = Piece(here.at, store.at, 1)
    for name, pieces, count in (
        ("no piece", [good], 0), ("161 pieces", [good] * (MOST + 1), MOST + 1), ("a piece without words", [good, Piece(here.at + 4, store.at, 0)], 2),
        ("one that begins between two words", [Piece(here.at + 2, store.at, 1)], 1), ("one from nowhere", [Piece(here.at, 0, 1)], 1), ("more than 64 MB", [Piece(here.at, store.at, 1 << 24)], 1),
    ):
        if send((Piece * len(pieces))(*pieces), count, card.queue) == 0:
            bad += 1
            print(f"FAIL  {name} was not refused")
        else:
            print(f"right {name}: {kind.why().decode()}")
    card.wait()
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
