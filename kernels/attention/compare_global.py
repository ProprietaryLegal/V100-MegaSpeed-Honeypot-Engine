# SPDX-License-Identifier: Apache-2.0
"""Check the 27 full GLOBAL comparisons, or time three prompt doors on the same capture.

PYTHONPATH=kernels/test python3 kernels/attention/compare_global.py CAPTURE OLD NEW REFERENCE
--fp64 DIR reads independent, dense FP64 answers in ROWS-LENGTH.npy files, checked
against NumPy samples. Without it NumPy evaluates every row. --time needs a V100.
REFERENCE contains the older build's library and its three CUDA libraries.
"""
from __future__ import annotations

import argparse
import ctypes as C
from collections.abc import Callable
from pathlib import Path
from statistics import median

import numpy as np

from beside import NORM_EPS, SCORE_SCALE, Rooms
from card import Card, Kind
from compare_prompt import Data, Pass, across
from present import Paged, Present, SWITCHES

LENGTHS = (34096, 64096, 124096, *range(24576, 120000, 4096))


class Kernel(C.Structure):
    """CUDA_KERNEL_NODE_PARAMS_v1 for the driver's unversioned graph query."""

    _fields_ = [("function", C.c_void_p), ("grid", C.c_uint * 3), ("block", C.c_uint * 3),
                ("shared", C.c_uint), ("params", C.c_void_p), ("extra", C.c_void_p)]


def uses_global(card: Card, launch: Callable[[], None]) -> bool:
    graph = C.c_void_p()
    card("cuStreamBeginCapture_v2", card.queue, 1)
    launch()
    card("cuStreamEndCapture", card.queue, C.byref(graph))
    try:
        count = C.c_size_t()
        card("cuGraphGetNodes", graph, None, C.byref(count))
        if not count.value:
            raise AssertionError("empty prompt graph")
        nodes = (C.c_void_p * count.value)()
        card("cuGraphGetNodes", graph, nodes, C.byref(count))
        for node in nodes:
            kind = C.c_int()
            card("cuGraphNodeGetType", C.c_void_p(node), C.byref(kind))
            if kind.value != 0:
                continue
            args, name = Kernel(), C.c_char_p()
            card("cuGraphKernelNodeGetParams", C.c_void_p(node), C.byref(args))
            card("cuFuncGetName", C.byref(name), C.c_void_p(args.function))
            if name.value and b"fa2_prefill_d128_kernel_global" in name.value:
                return args.grid[1] == 8 and args.shared == 94208
        return False
    finally:
        card("cuGraphDestroy", graph)


def truth(data: Data, case: Pass, folder: Path | None) -> np.ndarray:
    if folder is None:
        return np.concatenate([data.truth(case, group, None) for group in np.arange(case.rows).reshape(-1, 16)])
    answer = np.load(folder / f"{case.rows}-{case.length}.npy", mmap_mode="r")
    sample = np.array([0, 1, case.rows // 2, case.rows - 1])
    if answer.dtype != np.float64 or answer.shape != (case.rows, 8, 128):
        raise AssertionError(f"invalid FP64 array for {case}")
    np.testing.assert_allclose(answer[sample], data.truth(case, sample, None), atol=1e-11, rtol=0)
    return answer


def run(case: Pass, folder: Path, libs: list[Kind], present: Present,
        measure: bool, reference: Path | None) -> np.ndarray | None:
    rows, length, heads = case.rows, case.length, case.heads
    card, kv = present.card, 2 if heads == 32 else 1
    data = Data.read(folder, case)
    pages = (length + 15) // 16
    table = np.random.default_rng(length).permutation(pages).astype(np.int32)
    at = np.arange(length)
    slots = table[at // 16] * 16 + at % 16

    def paged(src: np.ndarray, values: bool) -> np.ndarray:
        physical = np.full((16 * pages, kv, 128), np.nan, np.float16)
        physical[slots, :1] = src
        if kv == 2:
            physical[slots, 1:] = src[:, :, ::-1] if values else src
        return physical

    with Rooms(card) as room:
        index = room(table)
        end, starts = room(np.array([length], np.int32)), room(np.array([0, rows], np.int32))
        q, gate = room(across(data.q, heads, values=False)), room(across(data.gate, heads, values=True))
        k, v = room(paged(data.k, False)), room(paged(data.v, True))
        sums = room.empty(np.float32, 320, 16640)
        outputs = [room.empty(np.float16, rows, heads, 128) for _ in range(3)]
        jobs = [lib.door("prompt_all", rows=rows, heads=heads, kv_heads=kv, slots=pages * 16, pages=pages,
                         expected=length, eps=NORM_EPS, scale=SCORE_SCALE, length=end, table=index, q=q,
                         gate=gate, keys=k, values=v, sums=sums, output=dest)
                for lib, dest in zip(libs, outputs)]

        # The installed door takes normalized Q. The old keep door applies
        # exactly that norm to each 128-element vector, without a turn.
        prepared = room.empty(np.float16, rows, heads, 128)
        places = room(np.arange(16384, dtype=np.int32))
        discard = room.empty(np.float16, 16384, 2, 128)
        for start in range(0, rows * heads, 32768):
            count = min(rows * heads - start, 32768) // 2
            src = q.at + start * 256
            libs[0].door("keep_all", rows=count, kv_heads=2, slots=count, eps=NORM_EPS, places=places,
                         k=src, v=src, keys=prepared.at + start * 256, values=discard)()
        space = room.empty(np.float32, 4096, 8, 8, 130)
        jobs.append(present.prompt(Paged(q=prepared.at, k_cache=k.at, v_cache=v.at, block_table=index.at,
                                         seq_lens=end.at, query_start_loc=starts.at, output=outputs[2].at,
                                         workspace=space.at, workspace_bytes=space.bytes, num_seqs=1, num_tokens=rows,
                                         max_q_len=rows, max_kv_len=length, max_blocks_per_seq=pages, num_q_heads=heads,
                                         num_kv_heads=kv, head_dim=128, block_size=16, softmax_scale=SCORE_SCALE,
                                         is_causal=True), gate))
        for job in jobs:
            job()
        card.wait()
        chosen = uses_global(card, jobs[2])
        answers = [dest.get() for dest in outputs]
        if any(not np.isfinite(y).all() or not y.any() for y in answers):
            raise AssertionError(f"invalid output for {case}")
        if measure:
            for job in jobs:
                job()
            samples: list[list[float]] = [[], [], []]
            for lap in range(6):
                for i in ((0, 1, 2) if lap % 2 == 0 else (2, 1, 0)):
                    samples[i].append(round(card.microseconds(jobs[i], 1), 3))
            print("us", rows, heads, case.start, *map(median, samples), "GLOBAL" if chosen else "standard", samples, flush=True)
            return None
        if not chosen:
            raise AssertionError(f"installed program did not use GLOBAL for {case}")
        if case.length in (34096, 64096, 124096):
            # Keep the same keys and page table. Start inside a tile,
            # cross a 40-tile batch, and finish part way through a page.
            for start, stop in ((0, 81), (7, 648), (13, 1293), (rows - 81, rows)):
                size, last = stop - start, case.start + stop
                off = start * heads * 256
                dest = room.empty(np.float16, size, heads, 128)
                libs[1].door("prompt_all", rows=size, heads=heads, kv_heads=kv, slots=pages * 16, pages=pages,
                             expected=last, eps=NORM_EPS, scale=SCORE_SCALE, length=room(np.array([last], np.int32)),
                             table=index, q=q.at + off, gate=gate.at + off, keys=k, values=v, sums=sums, output=dest)()
                card.wait()
                if not np.array_equal(dest.get().view(np.uint16), answers[1][start:stop].view(np.uint16)):
                    raise AssertionError(f"{case} bits changed across cut {start}..{stop}")
            # Change all but one row per tile. An untouched query shares
            # a warp with a query whose peak can change.
            changed = np.roll(data.q, 1, axis=0)
            changed[::16] = data.q[::16]
            q.put(changed)
            jobs[1]()
            card.wait()
            check = outputs[1].get().view(np.uint16)
            saved = answers[1].view(np.uint16)
            if np.array_equal(check, saved) or not np.array_equal(check[::16], saved[::16]):
                raise AssertionError(f"{case} neighbor check failed")
        exact = truth(data, case, reference)
        errors = [np.abs(y - exact) for y in answers]
        return np.array([(e.max(), e.mean()) for e in errors])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("capture", "old", "new", "reference"):
        parser.add_argument(name, type=Path)
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--fp64", type=Path)
    options.add_argument("--time", action="store_true")
    args = parser.parse_args()
    if args.old.samefile(args.new):
        parser.error("provide separate baseline and candidate libraries")
    card = Card(0)
    if args.time and "V100" not in card.name:
        parser.error("timing requires a V100")
    present = Present(card, 0, args.reference, switches=(*SWITCHES, "GLOBAL"))
    card.queue = present.driver_queue
    libs = [Kind(card, path, "attention") for path in (args.old, args.new)]
    print("order: old, new, reference", flush=True)
    if args.time:
        for before in (60000, 120000, 30000, 1000):
            for heads in (8, 16, 32):
                for rows in (1024, 2048, 4096, 8192):
                    run(Pass(rows, rows + before, heads, False), args.capture, libs, present, True, None)
        return
    results = []
    for length in LENGTHS:
        pair = run(Pass(4096, length, 8, False), args.capture, libs, present, False, args.fp64)
        if pair is None or not np.isfinite(pair).all():
            raise AssertionError(f"inconclusive FP64 comparison at {length}")
        print("max/mean", length, *pair.ravel(), flush=True)
        results.append(pair)
    scores = np.stack(results)
    if scores.shape != (27, 3, 2) or len(set(LENGTHS)) != 27:
        raise AssertionError("need all 27 different lengths")
    misses = [n for n, row in zip(LENGTHS, scores) if not (row[1] < row[2]).all()]
    old, new, installed = np.median(scores[:, :, 1], axis=0)
    print("median of mean errors", old, new, installed)
    if misses or new > 1.1 * old:
        raise AssertionError(f"failed strict GLOBAL bound at lengths {misses}, median {new} against limit {1.1 * old}")
    print("both bounds held in all 27 cases")


if __name__ == "__main__":
    main()
