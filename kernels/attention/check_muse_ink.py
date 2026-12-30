# SPDX-License-Identifier: Apache-2.0
"""Muse first global layer. Check byte layout and FP64 attention on a real 4096-row pass."""
import argparse
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "test"))
from beside import NORM_EPS, SCORE_SCALE, Rooms
from card import Card, Kind
from ink_attend_test import decode, encode

N = 4096
table = np.arange(N // 16 - 1, -1, -1, dtype=np.int32)
slots = table[np.arange(N) // 16] * 16 + np.arange(N, dtype=np.int32) % 16


def physical(x: np.ndarray, key: bool, reverse: bool = False) -> np.ndarray:
    if reverse:
        slab = x.reshape(-1, 1152)
        codes = slab[:, :1024].reshape(-1, 8, 8, 16)
        if key:
            codes = codes.swapaxes(1, 2)
        return np.concatenate((codes.reshape(N, -1, 128), slab[:, 1024:].reshape(N, -1, 16)), axis=-1)[slots]
    rows = x[slots].reshape(-1, 8, 144)
    codes = rows[:, :, :128].reshape(-1, 8, 8, 16)
    if key:
        codes = codes.swapaxes(1, 2)
    return np.concatenate((codes.reshape(len(rows), 1024), rows[:, :, 128:].reshape(len(rows), 128)), axis=-1)


def norm(x: np.ndarray) -> np.ndarray:
    x = x.astype("f8")
    return (x / np.sqrt(np.mean(x*x, axis=-1, keepdims=True) + NORM_EPS)).astype("f2")


def truth(q, g, k, v, rows):
    want = []
    for i in rows:
        query = norm(q[i]).astype("f8").reshape(len(k[0]), -1, 128)
        key, value = [x[:i+1].astype("f8").transpose(1, 0, 2) for x in (k, v)]
        scores = query @ key.transpose(0, 2, 1) * SCORE_SCALE
        p = np.exp(scores - scores.max(axis=-1, keepdims=True))
        mix = (p @ value / p.sum(axis=-1, keepdims=True)).reshape(-1, 128)
        want.append(mix / (1 + np.exp(-g[i].astype("f8"))))
    return np.stack(want)


def judge(got, want):
    assert np.isfinite(got).all() and np.count_nonzero(got) and np.count_nonzero(want)
    np.testing.assert_allclose(got, want, rtol=0.003, atol=0.0005)
    print(f"{got.size} vs FP64, nonzero {np.count_nonzero(got)}, max {np.abs(got-want).max():.4g}", flush=True)


def trial(root: Path, heads: int, libs, spoil: bool):
    kv = 2 if heads == 32 else 1
    q, g, k, v = [np.fromfile(root/name, "f2").reshape(N, -1, 128)[:, :count].copy()
                  for name, count in (("q", heads), ("gate", heads), ("k", kv), ("v", kv))]
    assert all(np.isfinite(a).all() and a.any() for a in (q, g, k, v))
    if not libs:
        opened = []
        for key, x in ((True, norm(k)), (False, v)):
            codes = encode(x)
            packed = physical(codes, key)
            assert packed.size == N * kv * 144
            np.testing.assert_array_equal(physical(packed, key, True), codes)
            opened.append(decode(codes))
        want = truth(q, g, *opened, [0, 15, 16, N-1])
        rounded = want.astype("f2")
        if spoil:
            rounded[-1] *= -1
        judge(rounded, want)
        return
    att, links = libs
    with Rooms(att.card) as room:
        common = dict(rows=N, kv_heads=kv, slots=N, eps=NORM_EPS, places=room(slots), k=room(k), v=room(v))
        raw = [room.empty(np.float16, N, kv, 128) for _ in range(2)]
        cache = [room(np.zeros((N*kv//8, 1152), "u1")) for _ in range(2)]
        for name, out in (("keep_all", raw), ("keep_eight", cache)):
            att.door(name, **common, keys=out[0], values=out[1])()
        packed = [o.get() for o in cache]
        opened = []
        for key, buf, ref in zip((True, False), packed, raw):
            x = physical(buf, key, True)
            expected = encode(ref.get()[slots])
            np.testing.assert_array_equal(x[..., 128:], expected[..., 128:])
            # GPU contracts the code calculation to an FMA. A tie may move by one code.
            diff = np.abs(x[..., :128].astype("i2") - expected[..., :128])
            assert diff.max() <= 1 and np.count_nonzero(diff) < diff.size / 1000
            opened.append(decode(x))
            print(heads, "key" if key else "value", buf.size, "bytes,", np.count_nonzero(diff), "ties")
        base = dict(heads=heads, kv_heads=kv, slots=N, pages=len(table), eps=NORM_EPS,
                    scale=SCORE_SCALE, length=room(np.array([N], "i4")), table=room(table))
        sums = room.empty(np.float32, 320, 16640)
        for count in (17, 129, N):
            fields = dict(base, rows=count, expected=N, q=room(q[-count:]), gate=room(g[-count:]), sums=sums)
            dense = [room(a[slots]) for a in opened]
            got = []
            for name, pair in (("prompt_all", dense), ("prompt_eight", cache)):
                out = room(np.full((count, heads, 128), np.nan, "f2"))
                att.door(name, **fields, keys=pair[0], values=pair[1], output=out)()
                got.append(out.get())
            np.testing.assert_array_equal(*got)
            ix = np.unique([0, count//2, count-1])
            judge(got[1][ix], truth(q, g, *opened, N-count+ix))
        for count in (1, 4, 8):
            rows = np.arange(count, dtype="i4")
            want = truth(q, g, *opened, rows+N-count)
            for name in ("round_eight", "rounds_eight", "attend_eight"):
                if name == "attend_eight" and kv == 2:
                    continue
                for buf, source, key in zip(cache, packed, (True, False)):
                    damage = physical(source, key, True)
                    damage[-count:] = 0
                    buf.put(physical(damage, key))
                out = room(np.full((count, heads, 128), np.nan, "f2"))
                fields = dict(base, rows=count, q=room(q[-count:]), gate=room(g[-count:]), k=room(k[-count:]), v=room(v[-count:]),
                              sums=sums, output=out, keys=cache[0], values=cache[1], places=room(slots[-count:]),
                              family=room(((2 << rows)-1+(rows << 8)).astype("i4")))
                if name != "round_eight":
                    fields.update(starts=room(np.array([0, count], "i4")), whose=room(np.array([0], "i4")), chats=1, tables=1)
                if name == "attend_eight":
                    del fields["kv_heads"]
                    fields.update(positions=None, angles=None, reach=0, soon_width=0, soon_codes=None, soon_scales=None)
                (links if name == "attend_eight" else att).door(name, **fields)()
                print(name, heads, count, end=" ")
                judge(out.get(), want)
                for buf, source in zip(cache, packed):
                    np.testing.assert_array_equal(buf.get(), source)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--device", type=Path)
    mode.add_argument("--spoil", action="store_true")
    args = parser.parse_args()
    libs = None
    if args.device:
        card = Card(0)
        libs = [Kind(card, args.device, name) for name in ("attention", "links")]
    for heads in (8, 16, 32):
        trial(args.folder, heads, libs, args.spoil)
