# SPDX-License-Identifier: Apache-2.0
"""Hold the Nano selection and attention pair against FP64 and the prior library."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from proof import attend, picked_keys
from compare import rows

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "kernels/test"))
from card import Card, Kind, Room


def compare(card: Card, old: Kind, new: Kind, vectors: Path, history: int, count: int, spoil: bool, spoil_score: bool, regions: bool) -> None:
    with np.load(vectors / "attention_index_keys.npz") as data:
        cache = data["cache"]
    take = np.arange(count) % len(cache)
    with np.load(vectors / "attention_sparse_mqa.npz") as data:
        inputs = {k: data[k][take] for k in ("iq", "q", "raw")}
    size = (history + count + 15) // 16
    if regions:
        # Size the table for a long chat even at the beginning of a turn.
        size = max(size, 512)
    order = np.arange(size, dtype=np.int32)[::-1].copy()
    logical = np.resize(cache, (size * 16, 640))
    positions = history + np.arange(count, dtype=np.int32)
    if regions and count == 8:
        # Mix positions on both sides of the direct/selected cut.
        positions[:5] = [0, 2046, 2047, 2048, 2049]
    expected = np.full((count, 2048), -1, np.int32)
    for i, p in enumerate(positions):
        which = picked_keys(inputs["iq"][i], inputs["raw"][i], logical[:p+1, 512:])
        expected[i, :len(which)] = which
    want = attend(inputs["q"], inputs["iq"], inputs["raw"], logical, positions)
    buffers = dict(inputs, cache=logical.reshape(size, 16, 640)[order], table=order,
                   where_at=np.stack((np.zeros_like(positions), positions), axis=1),
                   picked=np.full_like(expected, -1), scores=np.zeros_like(expected, dtype=np.float32),
                   output=np.zeros_like(want))
    memory = {k: Room(card, v) for k, v in buffers.items()}
    try:
        def launch(lib: Kind, n: int):
            return lib.door("sparse_mqa", rows=n, heads=4, pages=size, slots=size*16, chats=1, **memory)
        trials = [launch(lib, count) for lib in (old, new)]
        launch(new, 1)()
        card.wait()
        single = memory["output"].get()[0].copy()
        answers = []
        scores = []
        for trial in trials:
            memory["picked"].put(np.full_like(expected, -2))
            memory["output"].put(np.zeros_like(want))
            memory["scores"].put(np.full_like(buffers["scores"], np.nan))
            trial()
            card.wait()
            picks = memory["picked"].get()
            if spoil and answers:
                picks[0, 0] ^= 1
            np.testing.assert_array_equal(picks, expected, err_msg="wrong causal position")
            # Only rows with more than 2,048 candidates produce scores.
            scored = memory["scores"].get()[positions >= 2048]
            assert np.isfinite(scored).all()
            scores.append(scored.view(np.uint32))
            if spoil_score and answers and scored.size:
                scores[-1].flat[0] ^= 1
            np.testing.assert_array_equal(scores[-1], scores[0], err_msg="selected score bits")
            np.testing.assert_array_equal(memory["cache"].get().view(np.uint16), buffers["cache"].view(np.uint16))
            result = memory["output"].get()
            rows("sparse_mqa", result, want)
            answers.append(result.view(np.uint16))
        np.testing.assert_array_equal(answers[0], answers[1])
        np.testing.assert_array_equal(single.view(np.uint16), answers[1][0])
        for block in memory.values():
            block.get()
        # A cold card can change clocks across the first few laps. Give
        # both arms equal untimed work before measuring the old spread.
        for _ in range(3):
            for trial in trials:
                for _ in range(20):
                    trial()
                card.wait()
                np.testing.assert_array_equal(memory["picked"].get(), expected)
                np.testing.assert_array_equal(memory["output"].get().view(np.uint16), answers[0])
        times: list[list[float]] = [[], []]
        for lap in range(4):
            for side in (lap % 2, 1 - lap % 2):
                times[side].append(card.microseconds(trials[side], 20))
        np.testing.assert_array_equal(memory["picked"].get(), expected)
        np.testing.assert_array_equal(memory["output"].get().view(np.uint16), answers[0])
        print(f"{history=} {count=} exact us/pair old {times[0]} new {times[1]}", flush=True)
        required = history in (1024, 8000, 65536) and count in (4, 128)
        if (required or (regions and history >= 65536)) and max(times[1]) >= min(times[0]) - np.ptp(times[0]):
            raise ValueError("INCONCLUSIVE: gain within old spread")
    finally:
        for block in memory.values():
            block.free()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("original", type=Path)
    cli.add_argument("candidate", type=Path)
    cli.add_argument("vectors", type=Path)
    cli.add_argument("--spoil", action="store_true")
    cli.add_argument("--spoil-score", action="store_true")
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--read", action="store_true", help="measure sharing K and V across heads")
    mode.add_argument("--long", action="store_true", help="test repeated radix cuts past 64K and 128K")
    mode.add_argument("--regions", action="store_true", help="short writes at mixed and long positions")
    a = cli.parse_args()
    device = Card(0)
    old_lib, new_lib = (Kind(device, p, "attention") for p in (a.original, a.candidate))
    writes = ((1024, 4), (1024, 1), (2048, 4), (2046, 5), (4095, 4), (8000, 4), (8191, 8), (14334, 5), (16384, 1))
    reads = ((8000, 128), (1024, 65), (2046, 127))
    long_writes = ((65536, 4), (131071, 1), (131072, 4))
    regions = ((65536, 4), (1000, 4), (8000, 4), (8192, 8), (16384, 8), (32768, 2), (65537, 1), (131072, 4))
    cases = regions if a.regions else long_writes if a.long else reads if a.read else writes
    for prefix, n in cases:
        compare(device, old_lib, new_lib, a.vectors, prefix, n, a.spoil, a.spoil_score, a.regions)
