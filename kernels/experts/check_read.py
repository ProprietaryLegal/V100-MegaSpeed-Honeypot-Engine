# SPDX-License-Identifier: Apache-2.0
"""Run the captured expert rows in long groups. Sum real QPN2 stripes on the host."""
from pathlib import Path
import json
import sys

import numpy as np
from numpy.typing import NDArray

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "crates/qwen4/tests"))
from doors import Card, Kind, Room, compare


def check(lib: Path, capture: Path, pack: Path, sizes: list[int]) -> None:
    card = Card(0)
    door = Kind(card, lib, "experts")
    op = "experts_skinny"
    meta = json.loads((capture / (op + ".json")).read_text())
    count = meta["args"]["rows"]
    assert count > 8 and meta["args"]["width"] == 512

    def read(name: str) -> NDArray[np.uint8]:
        return np.fromfile(capture / f"{op}.{name}.in", np.uint8)

    ids, offsets, perm = (read(key).view(np.int32) for key in ("ids", "offsets", "perm"))
    choices = np.empty(count * 8, np.int32)
    choices[perm] = np.repeat(ids, np.diff(offsets))
    hidden = read("hidden").view(np.float16).reshape(count, 2048)
    weights = read("weights").view(np.float32).reshape(count, 8)
    reference = np.fromfile(capture / f"{op}.routed.out", np.float32).reshape(count, 2048)
    assert np.isfinite(reference).all() and np.all(np.any(reference != 0, axis=1))
    # Repeat the first row alone as well. Its eight experts must each span the whole pass.
    cases = [np.arange(n, dtype=np.int64) % count for n in sizes] + [np.zeros(max(sizes), np.int32)]
    assert all(0 < len(take) <= 4096 for take in cases)
    print(card.name, "captured CPU values", reference.size, flush=True)

    route = json.loads((capture / "experts_route.json").read_text())
    start, size = route["weights"]["router"]
    matrix = np.memmap(pack / "rank0.hpk", np.float16, "r", start, (256, 2048))
    assert size == matrix.nbytes
    for take in cases:
        n = len(take)
        # The last case repeats the first captured row. Repeat a row of weights as well
        # to make every expert tie, including the last place among the winners.
        tied = take is cases[-1]
        router = np.repeat(matrix[:1], 256, axis=0) if tied else matrix
        data = dict(hidden=hidden[take], router=router, weights=np.full((n, 8), np.nan, np.float32),
                    perm=np.full(n * 8, -1, np.int32), ids=np.full(n * 8, -2, np.int32),
                    offsets=np.full(n * 8 + 1, -1, np.int32))
        buffers = {k: Room(card, v) for k, v in data.items()}
        try:
            door.door("route", rows=n, **buffers)()
            card.wait()
            picks = np.tile(np.arange(8), n) if tied else choices.reshape(count, 8)[take].ravel()
            expected = np.full((n, 8), 1 / 8, np.float32) if tied else weights[take]
            np.testing.assert_allclose(buffers["weights"].get(), expected, rtol=1e-4, atol=1e-6)
            np.testing.assert_array_equal(buffers["perm"].get(), np.argsort(picks, kind="stable"))
            active, counts = np.unique(picks, return_counts=True)
            np.testing.assert_array_equal(buffers["ids"].get(), np.pad(active, (0, n*8-len(active)), constant_values=-1))
            np.testing.assert_array_equal(buffers["offsets"].get(), np.r_[0, np.cumsum(counts),
                                          np.full(n*8-len(active), n*8)])
        finally:
            for room in buffers.values():
                room.free()
    print("route choices, stable order and ties pass", flush=True)

    def run(take: NDArray[np.int64] | NDArray[np.int32], width: int, matrices: dict[str, Room]) -> NDArray[np.float32]:
        n = len(take)
        picks = choices.reshape(count, 8)[take].ravel()
        used, counts = np.unique(picks, return_counts=True)
        order = np.full(8 * n, -1, np.int32)
        order[:len(used)] = used
        starts = np.full(8 * n + 1, 8 * n, np.int32)
        starts[:len(used) + 1] = np.r_[0, np.cumsum(counts)]
        data = dict(hidden=hidden[take], weights=weights[take], ids=order, offsets=starts,
                    perm=np.argsort(picks, kind="stable").astype(np.int32),
                    middle=np.full(n * 8 * width, np.nan, np.float16),
                    partial=np.full(1 + n * 8 * 2048, np.nan, np.float32),
                    routed=np.full((n, 2048), np.nan, np.float32))
        buffers = {k: Room(card, v) for k, v in data.items()}
        try:
            # The descriptor allows a one-float offset in the partial products.
            args = {**matrices, **buffers, "partial": buffers["partial"].at + 4}
            door.door("skinny", rows=n, width=width, **args)()
            card.wait()
            partial = buffers["partial"].get()
            assert np.isnan(partial[0]) and np.isfinite(partial[1:]).all()
            assert np.isfinite(buffers["middle"].get()).all()
            return buffers["routed"].get()
        finally:
            for room in buffers.values():
                room.free()

    for parts in (1, 2, 4):
        answers = [np.zeros((len(take), 2048), np.float32) for take in cases]
        for rank in range(parts):
            matrices = {k: Room(card, read(k)) for k in ("g13", "g2")}
            try:
                for key, (start, size) in meta["weights"].items():
                    raw = np.memmap(pack / "rank0.hpk", np.uint8, "r", start, (size,))
                    # Gate/up split along output panels. Down splits the groups within each panel.
                    outer = 2 if key.endswith("13") else 2048 // 32
                    matrices[key] = Room(card, raw.reshape(256, outer, parts, -1)[:, :, rank])
                one = run(np.arange(count), 512 // parts, matrices)
                for take, answer in zip(cases, answers, strict=True):
                    got = run(take, 512 // parts, matrices)
                    np.testing.assert_array_equal(got.view(np.uint32), one[take].view(np.uint32))
                    answer += got
            finally:
                for room in matrices.values():
                    room.free()
        for take, answer in zip(cases, answers, strict=True):
            compare(op, {"routed": answer}, {"routed": reference[take]}, len(take))
        print(parts, "stripes, rows", sizes, "and concentrated routing pass", flush=True)


if __name__ == "__main__":
    lib, capture, pack = map(Path, sys.argv[1:4])
    check(lib, capture, pack, [int(n) for n in sys.argv[4:]])
