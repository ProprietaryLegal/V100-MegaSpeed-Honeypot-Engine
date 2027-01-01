# SPDX-License-Identifier: Apache-2.0
"""Exact local FP16 paired attention vs reference and independent causal index checks."""
from __future__ import annotations

import argparse
import ctypes as C
from contextlib import ExitStack
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "crates/nano/tests"))
from nemo import Card, Float, Int, Kind, Ptr, Room
from older import Older
from proof import attend, picked_keys
from compare import rows


class Pair(C.Structure):
    _fields_ = [("arrays", Ptr * 13), ("room", C.c_size_t), ("stride", C.c_int64),
                ("dims", Int * 15), ("scale", Float), ("codec", Int)]


def compare(card: Card, hp: Kind, old: Older, stream: Ptr, vectors: Path, count: int,
            history: int, baseline: bool, spoil: bool, bench: bool) -> None:
    with ExitStack() as scope:
        rooms: list[Room] = []

        def store(x: np.ndarray) -> Room:
            room = Room(card, x)
            scope.callback(room.free)
            rooms.append(room)
            return room

        with np.load(vectors / "attention_sparse_mqa.npz") as data:
            src = {k: data[k][np.arange(count) % len(data[k])] for k in ("q", "iq", "raw")}
        pages = (history + count + 15) // 16
        order = np.arange(pages, dtype=np.int32)[::-1].copy()
        with np.load(vectors / "attention_index_keys.npz") as data:
            logical = np.resize(data["cache"], (pages * 16, 640))
        physical = logical.reshape(pages, 16, 640)[order].reshape(-1, 640)
        pos = history + np.arange(count, dtype=np.int32)
        check = np.unique(np.clip([0, 1, 15, 31, 2047-history, 2048-history,
                                   8192-history, count//2, count-2, count-1], 0, count-1))
        expected = np.full((len(check), 2048), -1, np.int32)
        for i, r in enumerate(check):
            chosen = picked_keys(src["iq"][r], src["raw"][r], logical[:pos[r]+1, 512:])
            expected[i, :len(chosen)] = chosen
        want = attend(src["q"][check], src["iq"][check], src["raw"][check], logical, pos[check])
        picks = store(np.full((count, 2048), -1, np.int32))
        output = store(np.full_like(src["q"], np.nan))
        common = dict(rows=count, pages=pages, slots=pages*16, chats=1,
                      where_at=store(np.stack([np.zeros_like(pos), pos], axis=1)), table=store(order),
                      cache=store(physical), picked=picks, scores=store(np.zeros((count, 2048), np.float32)),
                      output=output, **{k: store(v) for k, v in src.items()})
        prior = hp.door("sparse_mqa", heads=4, **common)
        prior()
        card.wait()
        reference = picks.get()
        np.testing.assert_array_equal(reference[check], expected)
        # Replicated cache: map every physical page to the same DCP owner.
        # Its partial is then the complete result, with no inter-rank rounding.
        q = store(np.tile(src["q"], (4, 1, 1)))
        k, v = (store(physical[:, i:i+256]) for i in (0, 256))
        table, lens, positions = store(4 * order), store(np.array([history+count], np.int32)), store(pos)
        stride = count * 2064
        out = store(np.zeros((4, stride), np.uint8))
        work = store(np.zeros(((count+1)//2, 4097), np.int32))
        pointers = [q.at, k.at, v.at, None, None, table.at, picks.at, None, lens.at, positions.at,
                    out.at, out.at + count * 2048, work.at]
        d = Pair((Ptr * 13)(*pointers), work.bytes, stride,
                 (Int * 15)(1, count, count, 2048, 2048, pages, 4, 1, 256, 16, 4, 0, 0, 0, 1), 1/16, 0)
        # Blocking pageable uploads may finish staging before the device copy.
        # reference uses its own nonblocking stream, independent of stream zero.
        card("cuCtxSynchronize")
        if old.fn("attn_dcp_token_sparse_mqa_pair")(C.byref(d), stream) or old.fn("stream_sync")(stream):
            raise RuntimeError(old.why())
        all_results = out.get()[:, :count*2048].view(np.float16).reshape(4, *src["q"].shape)
        target = all_results[0]
        for other in all_results[1:]:
            np.testing.assert_array_equal(other.view(np.uint16), target.view(np.uint16), err_msg="reference peer")
        assert np.isfinite(target).all() and np.all(np.any(target != 0, axis=(1, 2)))
        rows("sparse_mqa", target[check], want)
        if baseline:
            run = prior
        else:
            run = hp.door("nano_read", scratch=store(np.zeros((count, 5120), np.int32)), **common)
        picks.put(np.full_like(reference, -1))
        output.put(np.full_like(target, np.nan))
        run()
        card.wait()
        actual = output.get()
        if spoil:
            actual.view(np.uint16)[-1, 0, 0] ^= 1
        np.testing.assert_array_equal(picks.get(), reference)
        np.testing.assert_array_equal(actual.view(np.uint16), target.view(np.uint16))
        print(f"{count} rows behind {history} exact picks and all heads", flush=True)
        if bench:
            times: list[list[float]] = [[], []]
            for lap in range(4):
                for side in (lap % 2, 1 - lap % 2):
                    times[side].append(card.microseconds((prior, run)[side], 4))
                    np.testing.assert_array_equal(picks.get(), reference)
                    if side:
                        np.testing.assert_array_equal(output.get().view(np.uint16), target.view(np.uint16))
            print(f"{count} rows x4 us prior {times[0]} pair {times[1]}", flush=True)
            if max(times[1]) >= min(times[0]) - np.ptp(times[0]):
                raise ValueError("INCONCLUSIVE: gain within prior spread")
        for room in rooms:
            room.get()


def replay(library: Path, kernels: Path, vectors: Path, sizes: list[int], **options: int | bool) -> None:
    assert C.sizeof(Pair) == 192 and all(65 <= n <= 4096 for n in sizes)
    card = Card(0)
    hp = Kind(card, kernels, "attention")
    old = Older(library)
    compute_stream = old.fn("session_compute_stream")
    compute_stream.restype = Ptr
    session = Ptr()
    if old.fn("session_create")(0, C.byref(session)):
        raise RuntimeError(old.why())
    with ExitStack() as scope:
        scope.callback(old.fn("session_destroy"), session)
        stream = Ptr(compute_stream(session))
        assert stream.value
        for n in sizes:
            compare(card, hp, old, stream, vectors, n, **options)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path, help="folder with the older build's library")
    for name in ("kernels", "vectors"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--sizes", type=int, nargs="+", default=[65, 127, 1024, 2049, 4096])
    parser.add_argument("--history", type=int, default=0)
    for option in ("spoil", "baseline", "bench"):
        parser.add_argument("--" + option, action="store_true")
    replay(**vars(parser.parse_args()))
