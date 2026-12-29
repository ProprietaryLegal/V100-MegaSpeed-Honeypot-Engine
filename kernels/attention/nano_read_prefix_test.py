# SPDX-License-Identifier: Apache-2.0
"""Compare every score, selected position and output across the prefix boundary."""
import argparse
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from nano_read_tp_test import inputs
from cut import Card, Kind, Room


def check(card: Card, old: Kind, new: Kind, vectors: Path, n: int, history: int,
          spoil: bool, bench: bool) -> None:
    src = inputs(vectors, n, history, 1)
    blank = dict(picked=np.full((n, 2048), -1, np.int32), scores=np.zeros((n, 2048), np.float32),
                 output=np.full_like(src["q"], np.nan))
    with ExitStack() as stack:
        fields = {}
        for k, v in {**src, **blank, "scratch": np.zeros((n, 5120), np.int32)}.items():
            fields[k] = Room(card, v)
            stack.callback(fields[k].free)
        calls = [kind.door("nano_read", rows=n, chats=1, slots=len(src["cache"]),
                           pages=src["table"].shape[1], **fields) for kind in (old, new)]
        reference = {}
        for side, call in enumerate(calls):
            for k, v in blank.items():
                fields[k].put(v)
            call()
            card.wait()
            for k in blank:
                actual = fields[k].get()
                if side and spoil and k == "picked":
                    actual[-1, -1] ^= 1
                assert np.isfinite(actual).all()
                np.testing.assert_array_equal(actual.view(np.uint8), reference.setdefault(k, actual).view(np.uint8),
                                              err_msg=f"{history} {k}")
        print(f"{n} rows after {history}, exact positions, scores and output", flush=True)
        if bench:
            samples = [[], []]
            for lap in range(4):
                for side in (lap % 2, 1 - lap % 2):
                    samples[side].append(round(card.microseconds(calls[side], 3), 1))
            print(f"{history} us x3 prior {samples[0]} new {samples[1]}", flush=True)
        for room in fields.values():
            room.get()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("prior", "new", "vectors"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--rows", type=int, default=1024)
    parser.add_argument("--history", type=int, nargs="+", required=True)
    parser.add_argument("--spoil", action="store_true")
    parser.add_argument("--bench", action="store_true")
    args = parser.parse_args()
    device = Card(0)
    assert 65 <= args.rows <= 4096
    old, new = (Kind(device, k, "attention") for k in (args.prior, args.new))
    for length in args.history:
        assert 0 <= length <= 1048576 - args.rows
        check(device, old, new, args.vectors, args.rows, length, args.spoil, args.bench)
