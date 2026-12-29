# SPDX-License-Identifier: Apache-2.0
"""Replay Nano's recorded layer 32. Compare a card's quarter to the original full search."""
from __future__ import annotations

import argparse
from collections.abc import Callable
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from nano_read_tp_test import inputs
from cut import Card, Kind, Room


def prepare(root: Path, dst: Path) -> None:
    def weight(name: str) -> np.ndarray:
        return np.fromfile(root / "pattn" / ("0." + name), dtype=np.float16).astype(np.float32)

    def norm(x: np.ndarray, name: str) -> np.ndarray:
        y = x - x.mean(axis=1, keepdims=True)
        y /= np.sqrt((y * y).mean(axis=1, keepdims=True) + 1.e-6)
        return (y * weight(name) + weight(name + ".bias")).astype(np.float16)

    def project(x: np.ndarray, name: str) -> np.ndarray:
        return (x.astype(np.float32) @ weight(name).reshape(-1, 3072).T).astype(np.float16)

    rows = [np.fromfile(root / "recorded" / f"n4096-c{i}-r0/32-mix_in.bin", dtype=np.float16)
            .reshape(4096, 3072) for i in range(2)]
    x = np.vstack(rows)
    key = project(x, "indexer.wk")
    query = norm(rows[1].astype(np.float32), "indexer.q_input_norm")
    cache = np.hstack([project(x, "wk"), project(x, "wv"), norm(key.astype(np.float32), "indexer.k_norm")])
    raw = np.hstack([key[4096:], project(rows[1], "indexer.weights_proj")])
    iq = project(query, "indexer.wq_b").reshape(4096, 4, 128)
    assert cache.shape == (8192, 640) and raw.shape == (4096, 132)
    assert all(np.isfinite(a).all() for a in (cache, iq, raw))
    np.savez(dst, cache=cache, iq=iq, raw=raw, input=rows[1])


def compare_double(src: dict[str, np.ndarray], row: int, positions: np.ndarray,
                   old: np.ndarray, new: np.ndarray, coarse: np.ndarray) -> None:
    slot, last = src["where_at"][row]
    pos = positions.astype(np.int64)
    assert (0 <= pos).all() and (pos <= last).all()
    physical = src["table"][slot, pos // 16] * 16 + pos % 16
    k = src["cache"][physical, 512:].astype(np.float64)
    q = src["iq"][row].astype(np.float64).reshape(4, 128)
    gains = src["raw"][row, 128:].astype(np.float64)
    truth = (np.maximum(k @ q.T, 0) @ gains) / np.sqrt(512.)
    assert np.isfinite(truth).all()
    errors = [np.abs(values - truth) for values in (old, new, coarse[pos].view(np.float16))]
    assert (errors[1] <= errors[0]).all()
    print(f"row {row} max error against FP64, prior / exact / screen",
          *(float(e.max()) for e in errors), flush=True)


def check(card: Card, lib: Kind, kernels: Path, vectors: Path, rows: int, history: int, chats: int, rank: int,
          replay: Path | None, baseline: bool, bench: bool, spoil: str | None, striped: bool) -> None:
    local = (rows + 3) // 4
    owned = np.arange(rank, rows, 4)
    src = inputs(vectors, rows, history, chats)
    if replay:
        with np.load(replay) as data:
            src["iq"], src["raw"] = data["iq"][:rows], data["raw"][:rows]
            src["cache"] = np.resize(data["cache"], src["cache"].shape)
    if striped:
        # Isolate card zero's work before a merge. Replay every fourth key
        # in logical page order. All four query quarters visit this stripe.
        assert chats == 1 and replay and bench
        pages = (history + rows + 63) // 64
        keys = src["cache"].reshape(-1, 16, 640)[src["table"][0]].reshape(-1, 640)[::4]
        src["cache"] = np.zeros((pages * 16, 640), np.float16)
        src["cache"][:len(keys)] = keys
        src["where_at"][:, 1] //= 4
        src["table"] = np.arange(pages, dtype=np.int32)[None, :]
        print(f"key stripe 0, query quarter {rank}, before merge", flush=True)
    pages = src["table"].shape[1]
    src.pop("q")
    valid = src["where_at"][owned, 1] >= 2048
    with ExitStack() as stack:
        def store(a: np.ndarray) -> Room:
            room = Room(card, a)
            stack.callback(room.free)
            return room

        common = dict(chats=chats, pages=pages, slots=len(src["cache"]))
        fields = {k: store(v) for k, v in src.items()}
        quarter = {k: store(src[k][owned]) for k in ("iq", "raw", "where_at")}
        quarter.update(table=fields["table"], cache=fields["cache"])
        picked = store(np.full((local, 2048), -2, np.int32))
        scores = store(np.full((local, 2048), np.nan, np.float32))
        scratch = store(np.zeros((local, 8192), np.int32))
        old = lib.door("nano_read", rows=len(owned), **common, **quarter, picked=picked, scores=scores,
                       scratch=scratch, q=store(np.zeros((local, 1024), np.float16)),
                       output=store(np.full((local, 1024), np.nan, np.float16)))
        old()
        card.wait()
        reference = picked.get()[:len(owned)]
        original = scores.get()[:len(owned)][valid]
        assert np.isfinite(original).all() and (reference[:, 0] >= 0).all()

        # The short round has its own region selector. Compare on identical bytes.
        n = min(len(owned), 64)
        first = store(np.full((n, 2048), -2, np.int32))
        marks = store(np.full((n, 2048), np.nan, np.float32))
        lib.door("sparse_mqa", rows=n, heads=4, **common, **quarter, picked=first, scores=marks,
                 q=store(np.zeros((n, 1024), np.float16)), output=store(np.zeros((n, 1024), np.float16)))()
        card.wait()
        np.testing.assert_array_equal(first.get(), reference[:n])
        np.testing.assert_array_equal(marks.get()[valid[:n]].view(np.uint32),
                                      original[:valid[:n].sum()].view(np.uint32))

        sheet = store(np.zeros((local, pages * 16), np.uint16))
        run = old if baseline else lib.door("nano_read_rank", rows=rows, rank=rank, **common, **fields,
                                           picked=picked, scores=scores, scratch=scratch, sheet=sheet)
        picked.put(np.full((local, 2048), -2, np.int32))
        scores.put(np.full((local, 2048), np.nan, np.float32))
        run()
        card.wait()
        actual = picked.get()[:len(owned)]
        values = scores.get()[:len(owned)][valid]
        if spoil == "score":
            values.view(np.uint32)[-1, -1] ^= 1
        if spoil == "position":
            actual[-1, -1] ^= 1
        np.testing.assert_array_equal(actual, reference, err_msg="position")
        np.testing.assert_array_equal(values.view(np.uint32), original.view(np.uint32), err_msg="score")
        print(f"history {history}, rank {rank}, {len(owned)} rows, {values.size} exact scores, "
              f"{actual.size} exact picks, {n} rows also exact against round", flush=True)
        if bench:
            assert replay
            with np.load(replay) as data:
                x = data["input"][:2048]
                assert x.nbytes == 12 << 20
                other = Kind(card, kernels, "multiply").door(
                    "half_rows", rows=2048, width=3072, columns=132, input=store(x),
                    matrix=store(x[:132]), output=store(np.zeros((2048, 132), np.float16)))

            def time(call: Callable[[], None]) -> float:
                other()
                return round(card.microseconds(call, 1), 1)

            other()
            card.wait()
            samples: list[list[float]] = [[], []]
            for lap in range(4):
                for side in (lap % 2, 1 - lap % 2):
                    samples[side].append(time((old, run)[side]))
                    np.testing.assert_array_equal(picked.get()[:len(owned)], reference)
            print(f"{history} us old with pairs {samples[0]} search {samples[1]}", flush=True)
            goal = {116000: 6000, 224000: 11000}.get(history)
            if rows == 4096 and goal and max(samples[1]) > goal:
                raise ValueError(f"search above {goal} us")
        coarse = sheet.get()
        if valid.any() and not baseline:
            last = np.flatnonzero(valid)[-1]
            compare_double(src, owned[last], actual[last], original[-1], values[-1], coarse[last])
        for room in [*fields.values(), scratch]:
            room.get()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(required=True, dest="action")
    prep = modes.add_parser("prepare")
    prep.add_argument("root", type=Path)
    prep.add_argument("dst", type=Path)
    test = modes.add_parser("check")
    test.add_argument("kernels", type=Path)
    test.add_argument("vectors", type=Path)
    test.add_argument("--replay", type=Path)
    test.add_argument("--rows", type=int, default=4096)
    test.add_argument("--history", nargs="+", type=int, required=True)
    test.add_argument("--chats", type=int, default=1)
    test.add_argument("--rank", type=int, choices=range(4), default=0)
    test.add_argument("--baseline", action="store_true")
    test.add_argument("--bench", action="store_true")
    test.add_argument("--striped", action="store_true", help="time all rows over one quarter of keys before merge")
    test.add_argument("--spoil", choices=("position", "score"))
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.root, args.dst)
    else:
        assert 512 <= args.rows <= 4096 and 1 <= args.chats <= 24
        device = Card(0)
        library = Kind(device, args.kernels, "attention")
        for prefix in args.history:
            assert 0 <= prefix <= 1048576 - args.rows
            for rank in range(4) if args.striped else [args.rank]:
                check(device, library, args.kernels, args.vectors, args.rows, prefix, args.chats, rank, args.replay,
                      args.baseline, args.bench, args.spoil, args.striped)
