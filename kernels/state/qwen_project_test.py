# SPDX-License-Identifier: Apache-2.0
"""qwen_project_test.py LIBS QWEN_TEST_ROOT [--rows ...] [--times]: a long prompt's rows times the first matrix of a state layer and of an
attention layer, each card's own columns, held against FP64.

LIBS holds the libraries for state and attention. Recorded rows, real matrices, two and four cards one after the other. Every number
must be the FP64 result rounded once; one in fifty may lie one step beside it, or by what sums in FP32 lose. A row has the same bits in every prompt."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

here = Path(__file__).resolve()
sys.path[:0] = [str(here.parents[1] / "test"), str(here.parents[1] / "links"), str(here.parents[1] / "experts")]
from card import Card, Kind, Room  # noqa: E402
from qwen_check import columns, matrix  # noqa: E402
from qwen_rows_test import FLOAT_LOSS, rounded_once  # noqa: E402

HALF, WIDTH = np.float16, 2048
# A layer's first matrices stand one behind the other in the pack; the name is that of the first one.
DOORS = (("state", "delta_project", "layers.1.linear_attn.in_proj_qkv.weight", 12352, False), ("attention", "indexed_project", "layers.3.self_attn.q_proj.weight", 9856, True))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("libs", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("--rows", default="512,513,1023,1024,1025,4096")
    parser.add_argument("--times", action="store_true")
    given = parser.parse_args()
    card, rows = Card(0), [int(n) for n in given.rows.split(",")]
    text = np.fromfile(given.root / "capture-129/multiply_half_rows.input.in", HALF).reshape(-1, WIDTH)
    for kind, door, name, width, indexed in DOORS:
        api, weights = Kind(card, given.libs, kind), matrix(given.root / "cut/rank0.hpk", name, (width, WIDTH))
        held, want = Room(card, weights), text.astype(np.float64) @ weights.astype(np.float64).T
        single = FLOAT_LOSS * (np.abs(text.astype(np.float64)) @ np.abs(weights.astype(np.float64)).T)
        for cards in (4,) if given.times else (4, 2):
            for rank in range(1 if given.times else cards):
                own, known = columns(indexed, rank, cards), None
                for n in rows:
                    hidden = Room(card, text[np.arange(n) % len(text)])
                    projected = Room(card, np.full((n, len(own)), np.nan, HALF))
                    run = api.door(door, rank=rank, cards=cards, rows=n, hidden=hidden, matrix=held, projected=projected)
                    if given.times:
                        laps = sorted(card.microseconds(run, 16) for _ in range(7))
                        print(f"{door}, {n} rows: {laps[3]:.1f} us ({laps[0]:.1f} to {laps[-1]:.1f})", flush=True)
                    else:
                        run()
                        card.wait()
                        got = projected.get()
                        if known is None:
                            known = got[:len(text)]
                            print(f"{door}, card {rank} of {cards}: one step beside the FP64 result: {rounded_once('numbers', known, want[:, own], single[:, own])}", flush=True)
                        assert np.array_equal(got.view(np.uint16), known[np.arange(n) % len(text)].view(np.uint16)), f"{n} rows: a row does not have the same bits everywhere"
                    for room in (hidden, projected):
                        room.get()
                        room.free()
        held.get()
        held.free()
    print("timed" if given.times else "all right")


if __name__ == "__main__":
    main()
