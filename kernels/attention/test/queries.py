# SPDX-License-Identifier: Apache-2.0
"""queries.py OURS OLD [DATA] [--times]: both projections of a round's queries in one launch beside the twelve-card build's two programs.

OURS holds libhoneypot_attention.so, OLD v41split.so and v41lean6.so. The weights are drawn, the products are not: every byte must be equal, the
mailboxes too, from six rows to one. One card plays each of the four: the other three have already sent. A row that is not there is the
first one again, as the reference filled it. --times: old and new by turns, only on a V100."""
from __future__ import annotations

import ctypes as C
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[2] / "test"))
from card import Card, Kind, Room  # noqa: E402

sys.path.insert(0, str(Path(__file__).parents[2] / "experts" / "test"))
from six import HALF, good, laps, pointers, same  # noqa: E402

ROWS, WIDE, SHARE, LOW, DEEP, HEADS = 6, 1792, 448, 1280, 5120, 8192
EMPTY = 0x7F7F


def drawn() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(11)
    code = lambda n: rng.integers(0, 256, n, np.uint8)  # noqa: E731
    twice = lambda n: np.repeat(rng.uniform(2e-4, 6e-4, n // 4), 2).astype(HALF)  # noqa: E731
    five = np.stack((rng.uniform(5e-4, 4e-3, HEADS * LOW // 32), rng.uniform(-6e-2, -1e-2, HEADS * LOW // 32)), -1).astype(HALF)
    return {"qa": code(LOW * DEEP), "qa_scale": twice(LOW * DEEP // 8), "kv": code(512 * DEEP), "kv_scale": twice(512 * DEEP // 8), "norm": rng.uniform(0.5, 2, LOW).astype(np.float32),
            "codes0": code(HEADS * LOW // 2), "high0": code(HEADS * LOW // 8), "scale0": five}


def main() -> None:
    ours, stock = Path(sys.argv[1]), Path(sys.argv[2])
    card = Card(0)
    print(card.name)
    attention = Kind(card, ours, "attention")
    split, lean = C.CDLL(str(stock / "v41split.so")).slim_split6, C.CDLL(str(stock / "v41lean6.so")).lean_dense
    at = lambda r: C.c_void_p(r.at)  # noqa: E731
    w = {n: Room(card, a) for n, a in drawn().items()}
    rng = np.random.default_rng(3)
    hidden = (rng.normal(0, 0.3, (ROWS, DEEP)) * rng.lognormal(0, 0.5, DEEP)).astype(HALF)
    x, filled, work = Room(card, hidden), Room(card, hidden), Room(card, np.zeros(4, np.uint32))
    fault = Room(card, np.zeros(1, np.uint32))
    room = lambda wide: Room(card, np.full((ROWS, wide), 77, HALF))  # noqa: E731
    right, out = [[room(n) for n in (LOW, 512, HEADS)] for _ in range(2)]
    # The reference's box has one word more, for its test builds.
    boxes = [Room(card, np.full(ROWS * WIDE + 8, EMPTY, np.uint16)) for _ in range(4)]

    def fill(rank: int, parts: np.ndarray) -> None:
        for r, box in enumerate(boxes):
            words = np.full(ROWS * WIDE + 8, EMPTY, np.uint16)
            if r == rank:
                others = words[: ROWS * WIDE].reshape(ROWS, WIDE)
                others[:] = parts
                others[:, rank * SHARE : (rank + 1) * SHARE] = EMPTY
            box.put(words)

    def old(rank: int) -> None:
        good(split(rank, pointers(*boxes), pointers(filled, *(w[n] for n in ("qa", "qa_scale", "kv", "kv_scale", "norm")), right[0], right[1]), card.queue))
        good(lean(1, at(right[0]), pointers(*(w[n] for n in ("codes0", "high0", "scale0"))), at(right[2]), None, card.queue))

    def new(rank: int, rows: int):  # noqa: ANN202
        return attention.door("latent_queries", rows=rows, rank=rank, hidden=x, status=fault, work=work, low=out[0], raw=out[1], output=out[2], **w, **{f"box{i}": b for i, b in enumerate(boxes)})

    def sent() -> np.ndarray:
        """What each card sends, as the other cards' boxes have it. Its own launch gets zeros for what the others would have sent."""
        whole = np.empty((ROWS, WIDE), np.uint16)
        for rank in range(4):
            fill(rank, np.zeros((ROWS, WIDE), np.uint16))
            good(split(rank, pointers(*boxes), pointers(filled, *(w[n] for n in ("qa", "qa_scale", "kv", "kv_scale", "norm")), right[0], right[1]), card.queue))
            card.wait()
            own = slice(rank * SHARE, (rank + 1) * SHARE)
            whole[:, own] = boxes[(rank + 1) % 4].get()[: ROWS * WIDE].reshape(ROWS, WIDE)[:, own]
        assert not (whole == EMPTY).any(), "a part was not sent"
        return whole

    for rows in range(ROWS, 0, -1):
        filled.put(np.concatenate([hidden[:rows], np.repeat(hidden[:1], ROWS - rows, 0)]))
        x.put(np.concatenate([hidden[:rows], np.full((ROWS - rows, DEEP), 77, HALF)]))  # nobody may look at a row that is not there
        parts = sent()
        for rank in range(4) if rows in (6, 1) else (rows % 4,):
            fill(rank, parts)
            old(rank)
            card.wait()
            want = [r.get() for r in (*right, *boxes)]
            assert np.isfinite(want[2]).all() and np.ptp(want[2]) > 0.01, "the old programs say nothing"
            for r in out:
                r.put(np.full(r.shape, 77, HALF))
            fill(rank, parts)
            new(rank, rows)()
            card.wait()
            for name, got, good_one in zip(("low", "raw", "query", *(f"box {i}" for i in range(4))), [r.get() for r in (*out, *boxes)], want):
                same(f"{rows} rows, card {rank}, {name}", got, good_one)
            assert not work.get().any(), f"{rows} rows, card {rank}: the counts were left behind"
            assert not fault.get().any(), f"{rows} rows, card {rank}: a fault was reported"
    print("PASS  six rows down to one: every byte the reference's")
    if "--times" in sys.argv:
        x.put(hidden), filled.put(hidden)
        parts = sent()
        fill(0, parts)
        ready = Room(card, boxes[0].get())
        mail = lambda: card("cuMemcpyDtoDAsync_v2", C.c_uint64(boxes[0].at), C.c_uint64(ready.at), C.c_size_t(ready.bytes), card.queue)  # noqa: E731
        laps(card, "the mail alone, twice", mail, mail)
        both = new(0, 6)
        laps(card, "both projections and the mail", lambda: (mail(), old(0)), lambda: (mail(), both()))
    print("ALL HELD")


if __name__ == "__main__":
    main()
