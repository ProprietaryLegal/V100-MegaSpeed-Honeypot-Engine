# SPDX-License-Identifier: Apache-2.0
"""split.py OURS OLD [DATA] [--times]: the projection of a round's queries and window keys, a quarter on each card, beside the twelve-card build's.

OURS holds libhoneypot_attention.so, OLD v41split.so. Rows and weights are drawn, the products are not: every byte must be equal, the
mailboxes too, for every rank and from six rows to one. One card plays each of the four: the other three have already sent. The same by one
card alone (latent_solo) must give what the four give. --times: old and new by turns, only on a V100."""
from __future__ import annotations

import ctypes as C
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[2] / "test"))
from card import Card, Kind, Room  # noqa: E402
from queries import DEEP, EMPTY, HALF, LOW, ROWS, SHARE, WIDE, drawn, good, laps, pointers, same  # noqa: E402

PLANES = ("qa", "qa_scale", "kv", "kv_scale", "norm")


def main() -> None:
    card = Card(0)
    print(card.name)
    attention, old = Kind(card, Path(sys.argv[1]), "attention"), C.CDLL(str(Path(sys.argv[2]) / "v41split.so")).slim_split6
    w = {n: Room(card, a) for n, a in drawn().items() if n in PLANES}
    rng = np.random.default_rng(3)
    hidden = (rng.normal(0, 0.3, (ROWS, DEEP)) * rng.lognormal(0, 0.5, DEEP)).astype(HALF)
    x, filled, fault = Room(card, hidden), Room(card, hidden), Room(card, np.zeros(1, np.uint32))
    right, out = [[Room(card, np.full((ROWS, wide), 77, HALF)) for wide in (LOW, WIDE - LOW)] for _ in range(2)]
    # The reference's box has one word more, for its test builds.
    empty = np.full(ROWS * WIDE + 8, EMPTY, np.uint16)
    boxes = [Room(card, empty) for _ in range(4)]

    def fill(rank: int, parts: np.ndarray) -> None:
        for r, box in enumerate(boxes):
            words = empty.copy()
            if r == rank:
                words[: ROWS * WIDE] = parts.ravel()
                words[: ROWS * WIDE].reshape(ROWS, WIDE)[:, rank * SHARE : (rank + 1) * SHARE] = EMPTY
            box.put(words)

    def before(rank: int) -> None:
        good(old(rank, pointers(*boxes), pointers(filled, *(w[n] for n in PLANES), *right), card.queue))

    def now(rank: int, rows: int):  # noqa: ANN202
        return attention.door("latent_split", status=fault, rows=rows, rank=rank, hidden=x, **w, **{f"box{i}": b for i, b in enumerate(boxes)}, low=out[0], raw=out[1])

    def sent() -> np.ndarray:
        """What each card sends, as the other cards' boxes have it. Its own launch gets zeros for what the others would have sent."""
        whole = np.empty((ROWS, WIDE), np.uint16)
        for rank in range(4):
            fill(rank, np.zeros((ROWS, WIDE), np.uint16))
            before(rank)
            card.wait()
            own = slice(rank * SHARE, (rank + 1) * SHARE)
            whole[:, own] = boxes[(rank + 1) % 4].get()[: ROWS * WIDE].reshape(ROWS, WIDE)[:, own]
        assert not (whole == EMPTY).any(), "a part was not sent"
        return whole

    def clean() -> None:
        for r in out:
            r.put(np.full(r.shape, 77, HALF))

    for rows in range(ROWS, 0, -1):
        filled.put(np.concatenate([hidden[:rows], np.repeat(hidden[:1], ROWS - rows, 0)]))
        x.put(np.concatenate([hidden[:rows], np.full((ROWS - rows, DEEP), 77, HALF)]))  # nobody may look at a row that is not there
        parts = sent()
        for rank in range(4):
            fill(rank, parts)
            before(rank)
            card.wait()
            want = [r.get() for r in (*right, *boxes)]
            assert np.isfinite(want[0]).all() and np.ptp(want[0]) > 0.01, "the old program says nothing"
            clean()
            fill(rank, parts)
            now(rank, rows)()
            card.wait()
            for name, got, good_one in zip(("low", "raw", *(f"box {i}" for i in range(4))), [r.get() for r in (*out, *boxes)], want):
                same(f"{rows} rows, card {rank}, {name}", got, good_one)
        clean()
        boxes[0].put(empty)
        attention.door("latent_solo", status=fault, rows=rows, hidden=x, **w, work=boxes[0], low=out[0], raw=out[1])()
        card.wait()
        for name, got, good_one in zip(("low", "raw", "box"), [r.get() for r in (*out, boxes[0])], (*want[:2], empty)):
            same(f"{rows} rows, one card alone, {name}", got, good_one)
        assert not fault.get().any(), f"{rows} rows: a fault was reported"
    print("PASS  every rank, six rows down to one, and one card alone: every byte the reference's")
    if "--times" in sys.argv:
        x.put(hidden), filled.put(hidden)
        fill(0, sent())
        ready = Room(card, boxes[0].get())
        mail = lambda: card("cuMemcpyDtoDAsync_v2", C.c_uint64(boxes[0].at), C.c_uint64(ready.at), C.c_size_t(ready.bytes), card.queue)  # noqa: E731
        new = now(0, ROWS)
        laps(card, "the mail alone, twice", mail, mail)
        laps(card, "the projection and the mail", lambda: (mail(), before(0)), lambda: (mail(), new()))
    print("ALL HELD")


if __name__ == "__main__":
    main()
