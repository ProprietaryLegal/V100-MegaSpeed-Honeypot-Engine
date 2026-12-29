# SPDX-License-Identifier: Apache-2.0
"""latent_prompt_keys_test.py LIBS ORIGINAL_KEYS_SO DATA [--spoil] [--times].

Compare a long append to consecutive calls of the six-row compressors of keys on the
same position angles, and repeat with a cut inside a pair. The old timing
is an explicit replay of 682 six-row calls, not the installed prompt path.
"""
import ctypes as C
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "experts/test"))
from six import Card, Kind, Room, good, laps, same  # noqa: E402


class Store(C.Structure):
    _fields_ = [("buffers", C.c_void_p * 16), ("groups", C.c_int), ("ratio", C.c_int)]


def run(card, op, stock, data, ratio):
    n, start = 4092, 128000
    groups = (start + n) // ratio
    pair = ratio == 2
    buffers = []

    def put(a):
        buf = Room(card, a)
        buffers.append(buf)
        return buf

    def zeros(*s, dtype=np.float16):
        return put(np.zeros(s, dtype))

    hidden = put(np.resize(data["hidden"], (n, 5120)))
    norm, knorm, wk = (put(data[k]) for k in ("cnorm", "knorm", "wk"))
    w = put(data["pair" if pair else "single"])
    tails = zeros(256, 2, 512, dtype=np.float32) if pair else None
    cache = zeros(groups, 356, dtype=np.uint8)
    status = zeros(1, dtype=np.uint32)

    def chunk(first, rows, *, original=False):
        meta = put(np.array([1, start + first, 0, 0, 0, 0, 0, rows], np.int32))
        shared = dict(rows=rows, state=zeros((rows + 5) // 6, 26144, dtype=np.uint8),
                      positions=zeros(rows, dtype=np.int64), valid=zeros(rows, dtype=np.uint8),
                      angles=zeros(rows + 1, 64, dtype=np.float32),
                      partial=zeros(2, 512, dtype=np.float32) if pair else None, tails=tails)
        reset = op("latent_reset", status=status, meta=meta, **shared)
        prefix = "latent_" if original else "latent_prompt_"
        multiply = op(prefix + ("pair" if pair else "single"), rows=rows,
                      hidden=hidden.at + first * 10240, matrix=w, state=shared["state"])
        append = op("latent_append", status=status, ratio=ratio, groups=groups, cache=cache,
                    norm=norm, key_norm=knorm, wk=wk, compact=zeros(rows, 512), turned=zeros(rows, 128), **shared)

        def step():
            reset()
            multiply()
            append()
        return shared, step

    state, whole = chunk(0, n)
    whole()
    card.wait()
    positions = state["positions"].get()
    same("absolute positions", positions, np.arange(start, start + n, dtype=np.int64))
    assert np.all(state["valid"].get() == 1)
    # Six rows always start on an even offset. Only the group angles
    # present in those six rows are used for a complete pair.
    index = zeros(groups, 68, dtype=np.uint8)
    hot = zeros(groups, 288, dtype=np.uint8)
    work = zeros(26144, dtype=np.uint8)
    compact, turned = zeros(6, 512), zeros(6, 128)
    old_tail = zeros(n // 6, 7, 2, 512, dtype=np.float32) if pair else None
    notes = zeros(n // 6, 3, dtype=np.int64) if pair else None
    pairs = []
    for at in range(0, n, 6):
        low = (C.c_void_p * 4)(hidden.at + at * 10240, w.at if pair else None, None if pair else w.at, work.at)
        pos = state["positions"].at + at * 8
        high = Store((C.c_void_p * 16)(
            work.at, pos, state["valid"].at + at, state["angles"].at + at * 256,
            norm.at, knorm.at, wk.at, state["partial"].at if pair else None,
            old_tail.at + at // 6 * 7 * 4096 if pair else None,
            notes.at + at // 6 * 24 if pair else None, pos if pair else None,
            index.at, hot.at, None, compact.at, turned.at), groups, ratio)
        pairs.append((low, C.pointer(high)))

    def old():
        if pair:
            card("cuMemsetD8Async", C.c_uint64(notes.at), 0, C.c_size_t(n // 6 * 24), card.queue)
        for low, high in pairs:
            good(stock(low, high, card.queue))

    old()
    card.wait()
    expected = np.hstack([hot.get(), index.get()])
    result = cache.get()
    if "--spoil" in sys.argv:
        result[-1, -1] ^= 1
    same("whole keys", result, expected)
    if pair:
        pending = old_tail.get()[:, 1:].reshape(n, 2, 512)
        at = np.arange(n - 256, n, 2)
        same("pending pairs", tails.get()[(at + start) % 256], pending[at])
    cache.put(np.zeros_like(result))
    for first, rows in ((0, 2045), (2045, 2047)):
        _, step = chunk(first, rows)
        step()
        card.wait()
    same("after odd cut", cache.get(), expected)
    np.testing.assert_array_equal(status.get(), [0])
    print(n, "ratio", ratio, "whole, split and pending bytes equal")
    if "--times" in sys.argv:
        assert "V100" in card.name
        _, six = chunk(0, n, original=True)
        laps(card, f"six-row tiles vs long tiles ratio {ratio}", six, whole, 2)
        same("after timing", cache.get(), expected)
    for b in buffers:
        b.free()


if __name__ == "__main__":
    card = Card(0)
    op = Kind(card, Path(sys.argv[1]), "attention").door
    stock = C.CDLL(sys.argv[2]).original_keys
    data = np.load(Path(sys.argv[3]) / "input.npz")
    for r in (2, 1):
        run(card, op, stock, data, r)
