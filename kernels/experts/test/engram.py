# SPDX-License-Identifier: Apache-2.0
"""engram.py OURS OLD DATA [--times]: the four programs that add the Engram to a round of up to six rows of DeepSeek.

The projection and the four-card gather must have every byte of the twelve-card build's; the rows and the gate are held against numpy.
OURS holds libhoneypot_{attention,state,links}.so, OLD v41engram.so and v41open6.so, DATA 14.six.engram (crates/pack/examples/planes.rs).
--times: old and new by turns, only on a V100."""
from __future__ import annotations

import ctypes as C
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[2] / "test"))
from card import Card, Kind, Room  # noqa: E402
from six import HALF, good, laps, pointers, same  # noqa: E402

HIDDEN, ROWS, WIDTH, PART = 5120, 6, 6144, 6400
FLOAT, BYTE = np.float32, np.uint8
EMPTY, COUNTS, SLOT = 0x7F7F7F7F, 64, ROWS * PART // 2  # words: a card's part of a mail


def e4m3(codes: np.ndarray) -> np.ndarray:
    e, m = codes >> 3 & 15, codes & 7
    value = np.where(e == 0, m * 2.0**-9, (8.0 + m) * 2.0 ** (e.astype(float) - 10))
    return np.where(codes & 128, -value, value)


def main() -> None:
    ours, stock, data = map(Path, sys.argv[1:4])
    card = Card(0)
    print(card.name)
    attention, state, links = (Kind(card, ours, name) for name in ("attention", "state", "links"))
    projection, gather = C.CDLL(str(stock / "v41engram.so")), C.CDLL(str(stock / "v41open6.so"))
    room = lambda a: Room(card, np.ascontiguousarray(a))  # noqa: E731
    rng = np.random.default_rng(14)

    # Codes of every value but the two that are no numbers, scales so that some halves are below the smallest normal one.
    codes = rng.integers(0, 256, (ROWS, 24, 256), BYTE)
    codes[(codes & 127) == 127] = 1
    scales = rng.integers(108, 124, (ROWS, 24, 8), BYTE)
    exact = (e4m3(codes.astype(int)) * np.repeat(2.0 ** (scales.astype(float) - 127), 32, 2)).reshape(ROWS, WIDTH)
    taken = exact.astype(HALF)  # once: every product is a double
    out = room(np.full((ROWS, WIDTH), 77, HALF))
    for rows in range(ROWS, 0, -1):
        table = room(np.concatenate([codes, scales], 2)[:rows])
        state.door("engram_rows", rows=rows, features=table, output=out)()
        card.wait()
        same(f"{rows} rows of the table", out.get(), taken[np.minimum(np.arange(ROWS), rows - 1)])
        table.free()
    assert (np.abs(taken[taken != 0]) < 2.0**-14).any(), "no small number in it"
    print("PASS  the table's rows, six down to one")

    raw = np.fromfile(data / "14.six.engram", BYTE)
    cut = np.cumsum([0, PART * 3072, PART * 768, PART * 768, 4 * 4 * HIDDEN])
    assert raw.size == cut[-1]
    low, high, pairs, weight = (room(raw[a:b]) for a, b in zip(cut, cut[1:]))
    x, part, right = room(taken), room(np.zeros((ROWS, PART), HALF)), room(np.zeros((ROWS, PART), HALF))
    given = pointers(low, high, pairs, x, right)
    old_projection = lambda: good(projection.old_engram(given, card.queue))  # noqa: E731
    new_projection = attention.door("latent_engram", hidden=x, codes0=low, high0=high, scale0=pairs, output=part)
    old_projection(), new_projection()
    card.wait()
    assert np.isfinite(right.get()).all() and np.ptp(right.get()) > 0.01, "the old program says nothing"
    same("this card's quarter of the vectors", part.get(), right.get())
    print("PASS  the projection")

    class Gather(C.Structure):
        _fields_ = [("box", C.c_void_p * 4), ("part", C.c_void_p), ("out", C.c_void_p), ("tokens", C.c_int), ("rank", C.c_int)]

    parts = np.stack([part.get(), *rng.normal(0, 1, (3, ROWS, PART)).astype(HALF)])
    parts[1, 0, 0], parts[2, 1, 5] = -0.0, 0.0

    def content(rank: int, bank: int, rows: int, own: bool) -> np.ndarray:
        words = np.full(COUNTS + 8 * SLOT, EMPTY, np.uint32)
        words[:COUNTS] = bank
        if own:
            slots = words[COUNTS:].reshape(2, 4, SLOT)[bank]
            for r in range(4):
                if r != rank:
                    slots[r, : rows * PART // 2] = parts[r, :rows].reshape(-1).view(np.uint32)
        return words

    whole, status = room(np.zeros((ROWS, 4 * PART), HALF)), room(np.zeros(256, BYTE))
    for rank in range(4):
        for bank in (0, 1):
            for rows in range(ROWS, 0, -1) if rank == 1 else (ROWS,):
                said = []
                for which in ("old", "new"):
                    mails = [room(content(rank, bank, rows, r == rank)) for r in range(4)]
                    mine = room(parts[rank])
                    whole.put(np.full(whole.shape, 77, HALF))
                    if which == "old":
                        good(gather.open6_gather(C.byref(Gather((C.c_void_p * 4)(*(m.at for m in mails)), mine.at, whole.at, rows, rank)), card.queue))
                    else:
                        links.door("six_gather", rows=rows, rank=rank, status=status, **{f"mail{i}": m for i, m in enumerate(mails)}, part=mine, output=whole)()
                    card.wait()
                    said.append((whole.get(), np.stack([m.get() for m in mails])))
                    for r in (*mails, mine):
                        r.free()
                same(f"card {rank}, {rows} rows, whole", said[1][0], said[0][0])
                same(f"card {rank}, {rows} rows, mails", said[1][1], said[0][1])
                same(f"card {rank}, {rows} rows, beside each other", said[1][0][:rows], parts[:, :rows].transpose(1, 0, 2).reshape(rows, -1))
                assert (said[1][1][rank, COUNTS:] == EMPTY).all(), "a mail was not emptied"
    assert not status.get().any(), "a wait has ended"
    print("PASS  the gather on four cards, six rows down to one")

    # Streams that go along with their key, against it and hardly at all, so that the share is large, small and at its middle.
    wide = rng.normal(0, 1, (ROWS, 4, HIDDEN)).astype(FLOAT)
    vectors = (rng.normal(0, 1, (ROWS, 5, HIDDEN)) * 3).astype(HALF)
    w = np.frombuffer(raw[cut[3] :].tobytes(), FLOAT).reshape(4, HIDDEN)
    for r in range(ROWS):
        vectors[r, :4] += (wide[r] * np.sign(w) * (r - 2.5) * 4).astype(HALF)
    h, key, value = wide.astype(float), vectors[:, :4].astype(float), vectors[:, 4:].astype(float)
    rms = lambda v: np.sqrt((v * v).mean(-1, keepdims=True) + 1e-20)  # noqa: E731
    says = (h * w * key).sum(-1, keepdims=True) / rms(h) / rms(key) / np.sqrt(HIDDEN)
    share = 1 / (1 + np.exp(-np.copysign(np.sqrt(np.maximum(np.abs(says), 1e-6)), says)))
    assert share.max() > 0.6 and share.min() < 0.4, "every share is the middle one"
    want = h + share * value
    first = None
    given_vectors, w_room = room(vectors), room(w)
    for rows in range(ROWS, 0, -1):
        streams = room(wide)
        state.door("engram_gate", rows=rows, vectors=given_vectors, weight=w_room, wide=streams)()
        card.wait()
        got = streams.get()
        first = got if first is None else first
        same(f"{rows} rows, the gate whoever stands beside", got[:rows], first[:rows])
        same(f"{rows} rows, a missing row", got[rows:], wide[rows:])
        off = np.abs(got[:rows] - want[:rows]).max() / np.abs(want).max()
        assert off < 2e-6, f"{rows} rows, the gate is {off:.1e} from the exact one"
        streams.free()
    print("PASS  the gate, six rows down to one")
    if "--times" in sys.argv:
        laps(card, "projection", old_projection, new_projection)
        mails = [room(content(0, 0, ROWS, False)) for _ in range(4)]
        both = content(0, 0, ROWS, True)
        both[COUNTS:].reshape(2, -1)[1] = both[COUNTS:].reshape(2, -1)[0]
        ready, mine = room(both), room(parts[0])

        def refill() -> None:
            card("cuMemcpyDtoDAsync_v2", C.c_uint64(mails[0].at), C.c_uint64(ready.at), C.c_size_t(ready.bytes), card.queue)

        was = Gather((C.c_void_p * 4)(*(m.at for m in mails)), mine.at, whole.at, ROWS, 0)
        now = links.door("six_gather", rows=ROWS, rank=0, status=status, **{f"mail{i}": m for i, m in enumerate(mails)}, part=mine, output=whole)
        alone = min(card.microseconds(refill, 40) for _ in range(5))
        laps(card, f"gather, with {alone:.2f} us that fill the mail", lambda: (refill(), good(gather.open6_gather(C.byref(was), card.queue))), lambda: (refill(), now()))
        table, streams = room(np.concatenate([codes, scales], 2)), room(wide)
        for name, door in (("rows", state.door("engram_rows", rows=ROWS, features=table, output=out)),
                           ("gate", state.door("engram_gate", rows=ROWS, vectors=given_vectors, weight=w_room, wide=streams))):
            print(f"TIME  {name}: {min(card.microseconds(door, 40) for _ in range(9)):.2f} us")
    print("ALL HELD")


if __name__ == "__main__":
    main()
