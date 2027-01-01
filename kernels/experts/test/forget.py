# SPDX-License-Identifier: Apache-2.0
"""forget.py LIB: experts_forget against numpy, for one layer and for forty. Whoever lies in a place before the card's own is nowhere, all
others lie where they lay, and nothing behind the directory is written.
"""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

from six import Card, Kind, Room, same


def main() -> None:
    card = Card(0)
    print(card.name)
    experts = Kind(card, Path(sys.argv[1]), "experts")
    rng = np.random.default_rng(5)
    for count in (384, 1920, 15360):
        for own in (1, 719, count):
            # Each number once at most, as in a directory, and a sixth of them nobody's. All of the first and the last places have someone.
            places = np.where(rng.random(count) < 1 / 6, -1, rng.permutation(count)).astype(np.int32)
            places[[0, 1, count - 2, count - 1]] = own - 1, own, own, own - 1
            room = Room(card, np.concatenate([places, np.zeros(1024, np.int32)]))
            experts.door("forget", count=count, own=own, places=room)()
            card.wait()
            want = np.array([place if place >= own else -1 for place in places.tolist()] + [0] * 1024, np.int32)
            assert (want[:count] == -1).any() and (want[:count] >= own).any()
            same(f"{count} experts, {own} lent", room.get(), want)
            room.free()
    print("ALL HELD")


if __name__ == "__main__":
    main()
