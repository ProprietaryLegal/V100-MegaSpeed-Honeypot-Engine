# SPDX-License-Identifier: Apache-2.0
"""Compare repeated real attention rows, including ties across region boundaries."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / "kernels/test"))
from card import Card, Kind, Room
sys.path.insert(0, str(root / "crates/nano/tests"))
from compare import rows
from proof import attend, picked_keys


def check(card: Card, libs: list[Kind], vectors: Path, n: int, history: int) -> None:
    with np.load(vectors / "attention_index_keys.npz") as data:
        cache = data["cache"]
    take = np.arange(n) % len(cache)
    with np.load(vectors / "attention_sparse_mqa.npz") as data:
        fields = {k: data[k][take] for k in ("q", "iq", "raw")}
    pages = max(512, (history + n + 15) // 16)
    table = np.arange(pages, dtype=np.int32)[::-1].copy()
    logical = np.resize(cache, (pages * 16, 640))
    pos = np.arange(n, dtype=np.int32) + history
    if n > 4:
        pos[:4] = [0, 2047, 2048, 2049]
    which = np.full((n, 2048), -1, np.int32)
    for row, stop in enumerate(pos):
        keep = picked_keys(fields["iq"][row], fields["raw"][row], logical[:stop + 1, 512:])
        which[row, :len(keep)] = keep
    result = attend(**fields, cache=logical, positions=pos)
    fields.update(table=table, cache=logical.reshape(pages, 16, 640)[table],
                  where_at=np.stack([np.zeros_like(pos), pos], axis=1))
    outputs = dict(picked=np.full_like(which, -2), scores=np.full(which.shape, np.nan, np.float32),
                   output=np.full_like(result, np.nan))
    mem = {k: Room(card, v) for k, v in (fields | outputs).items()}
    try:
        reference = []
        for lib in libs:
            for k, data in outputs.items():
                mem[k].put(data)
            run = lib.door("sparse_mqa", rows=n, heads=4, pages=pages, slots=16 * pages, chats=1, **mem)
            run()
            card.wait()
            np.testing.assert_array_equal(mem["picked"].get(), which)
            output = mem["output"].get()
            scores = mem["scores"].get()[pos >= 2048]
            assert np.isfinite(scores).all()
            reference.append((scores.view(np.uint32), output.view(np.uint16)))
            for k, data in fields.items():
                np.testing.assert_array_equal(mem[k].get(), data)
        for old, new in zip(*reference, strict=True):
            np.testing.assert_array_equal(old, new)
        rows(f"{history} prior, selections and score bits exact", output, result)
    finally:
        for room in mem.values():
            room.free()


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("old", type=Path)
    cli.add_argument("new", type=Path)
    cli.add_argument("vectors", type=Path)
    args = cli.parse_args()
    device = Card(0)
    arms = [Kind(device, path, "attention") for path in (args.old, args.new)]
    for count, prior in ((4, 1000), (5, 2048), (8, 8191), (9, 8192), (16, 4095), (32, 8000),
                         (64, 8192), (1, 65537), (4, 120000), (4, 131072), (5, 262144)):
        check(device, arms, args.vectors, count, prior)
