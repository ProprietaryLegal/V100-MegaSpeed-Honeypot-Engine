# SPDX-License-Identifier: Apache-2.0
"""flash_read_streams_test.py LIBS PF23_SO DATA [--times] [--spoil].

Compare twenty partials per row with the old fold, then all four residual
streams, normalized rows, gains, and all 16 transport entries with captures.
"""
import ctypes as C
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "experts/test"))
from six import Card, Kind, Room, good, laps, same  # noqa: E402
from streams import span  # noqa: E402


def run(card, state, old, d, n):
    keep = []

    def room(x):
        b = Room(card, np.ascontiguousarray(x))
        keep.append(b)
        return b

    def repeat(x):
        return np.resize(x, (n, *x.shape[1:]))

    def blank(*shape):
        return room(np.zeros(shape, np.float32))

    wide, y, pre = (room(repeat(d[k])) for k in ("residual", "y", "collapse"))
    mix = room(repeat(np.concatenate((d["post"], d["comb"].reshape(6, 16)), 1)))
    matrix = room(span(d))
    hidden = room(np.zeros((n, 5120), np.float16))
    write = state.door("flash_read_write", rows=n, mix=mix, result=y, wide=wide)
    write()
    card.wait()
    same("new residual", wide.get(), repeat(d["mixed"]))
    dots, squares, before, sq = [blank(n, 20, k) for k in (24, 1, 24, 1)]
    args = dict(rows=n, matrix=matrix, wide=wide, dots=dots, squares=squares)
    fold = state.door("flash_read_fold", **args)
    collapse = state.door("flash_read_mix", **args, hidden=hidden, pre=pre, mix=mix)
    def stock():
        good(old(*[C.c_void_p(x.at) for x in (wide, matrix, before, sq)], n, card.queue))

    stock()
    fold()
    collapse()
    card.wait()
    same("dots", dots.get(), before.get())
    same("squares", squares.get(), sq.get())
    answer = hidden.get()
    if "--spoil" in sys.argv:
        answer.view(np.uint16)[0, 17] ^= 1
    same("normalized", answer, repeat(d["x"]))
    same("pre", pre.get(), repeat(d["pre"]))
    same("transport", mix.get(), repeat(np.concatenate((d["after_post"], d["after_comb"].reshape(6, 16)), 1)))
    print(n, "all bytes agree")
    if "--times" in sys.argv and n > 1000:
        assert "V100" in card.name
        laps(card, f"fold {n}", stock, fold, 4)
        print("us for mix and write", card.microseconds(collapse, 8), card.microseconds(write, 8))
    for b in keep:
        b.free()


if __name__ == "__main__":
    card = Card(0)
    state = Kind(card, Path(sys.argv[1]), "state")
    old = C.CDLL(sys.argv[2]).v41pf23_fold
    files = sorted(Path(sys.argv[3]).glob("half*.npz"))
    assert files, "no stream inputs"
    for path in files:
        print(path.stem)
        with np.load(path) as d:
            for n in (1, 7, 1023, 4092):
                run(card, state, old, d, n)
