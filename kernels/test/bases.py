# SPDX-License-Identifier: Apache-2.0
"""The multiplies of a round with the bases of their matrix, from which they tell its scales (docs/formats.md, "Bases"), beside the same ones without, which read them: the same bytes.

  bases.py NEW [--card N] [--rows 1,5,8,9,16,17] [--times]

NEW holds libhoneypot_multiply.so. The programs that read the scales are the expected side: beside.py says whether they are right. The walks have the same in walk.py, walk_shared.py and
walk_draft.py. --times adds how long both take, by turns. Ends with 0 if every case held, 1 if one did not."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from beside import HALF, SHAPES, WIDTH, Pieces, Rooms, Shape, halves, told
from card import Card, Gate, Kind
from walk import spread

HEAD = Shape("head", WIDTH, [202240], False, 1)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("new", type=Path)
    parser.add_argument("--card", type=int, default=0)
    parser.add_argument("--rows", default="1,5,8,9,16,17")
    parser.add_argument("--times", action="store_true")
    said = parser.parse_args()
    card, held, failed = Card(said.card), 0, 0
    kind, gate = Kind(card, said.new, "multiply"), Gate(card)
    for shape in [*SHAPES, HEAD]:
        planes = told(shape.columns + shape.width, shape.columns, shape.width)
        with Rooms(card) as outer:
            codes, scales, bases = map(outer, planes)
            for rows in map(int, said.rows.split(",")):
                for number in dict.fromkeys((shape.pieces, *(() if shape is HEAD else (8, 4, 1)))):
                    with Rooms(card) as room:
                        source, pieces, case = room(halves(rows, rows, shape.width)), Pieces(room, shape, rows, number), f"{shape.name} in {number} pieces, {rows} rows"
                        to = {given: [room.empty(HALF, rows, columns) for columns in shape.outputs] for given in (None, bases)}
                        doors = {}
                        for given, places in to.items():
                            name, fields = shape.fields(codes, scales, source.at, [place.at for place in places])
                            doors[given] = kind.door(name, rows=rows, bases=given, **fields, **pieces.fields)
                        doors[None](), card.wait()
                        what = "" if gate.lets(doors[bases]) else "a launch waited for the card"
                        old, new = (np.concatenate([place.get() for place in places], axis=1).view(np.uint16) for places in to.values())
                        if (wrong := int((old != new).sum())) or old.min() == old.max() or pieces.met.get().any():
                            what = f"{wrong} of {old.size} numbers are other ones"
                        held, failed = held + (not what), failed + bool(what)
                        if what:
                            print(f"FAIL  {case}: {what}", flush=True)
                        elif said.times and number == shape.pieces:
                            laps: dict[object, list[float]] = {None: [], bases: []}
                            for lap in range(9):
                                for given in (None, bases) if lap % 2 else (bases, None):
                                    laps[given].append(card.microseconds(doors[given], 20))
                            print(f"time  {case}: with scales {spread(laps[None])} us, with bases {spread(laps[bases])}", flush=True)
    print(f"{card.name}: {'all held' if not failed else 'NOT all held'}, {held} cases, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
