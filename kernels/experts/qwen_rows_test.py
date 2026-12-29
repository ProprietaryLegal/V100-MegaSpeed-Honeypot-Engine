# SPDX-License-Identifier: Apache-2.0
"""Check Qwen's four expert stripes against captured rows and the current door."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "crates/qwen4/tests"))
from doors import Card, Kind, Room, compare


def check(lib: Path, root: Path, spoil: bool, time: bool) -> None:
    cap = root / "capture-129"
    meta = json.loads((cap / "experts_skinny.json").read_text())
    count = meta["args"]["rows"]
    assert count == 129 and meta["args"]["width"] == 512

    def read(key: str, dtype: type) -> np.ndarray:
        return np.fromfile(cap / f"experts_skinny.{key}.in", dtype)

    choices = np.empty(count * 8, np.int32)
    choices[read("perm", np.int32)] = np.repeat(read("ids", np.int32), np.diff(read("offsets", np.int32)))
    hidden = read("hidden", np.float16).reshape(count, 2048)
    weights = read("weights", np.float32).reshape(count, 8)
    ref = np.fromfile(cap / "experts_skinny.routed.out", np.float32).reshape(count, 2048)
    total = np.zeros_like(ref)
    card = Card(0)
    api = Kind(card, lib, "experts")

    def put(stack: ExitStack, x: np.ndarray) -> Room:
        room = Room(card, x)
        stack.callback(room.free)
        return room

    for rank in range(4):
        with ExitStack() as layer:
            matrices = {k: put(layer, read(k, np.float32)) for k in ("g13", "g2")}
            for key, (start, size) in meta["weights"].items():
                raw = np.memmap(root / "cut/rank0.hpk", np.uint8, "r", start, (size,))
                panels = 2 if key.endswith("13") else 64
                matrices[key] = put(layer, raw.reshape(256, panels, 4, -1)[:, :, rank])
            for n, concentrated in ((count, False), (512, False), (513, False), (900, False),
                                    (1023, False), (1024, False), (1025, False), (4095, False),
                                    (4096, False), (4096, True)):
                with ExitStack() as case:
                    take = np.zeros(n, np.int32) if concentrated else np.arange(n) % count
                    picks = choices.reshape(-1, 8)[take].ravel()
                    ids, counts = np.unique(picks, return_counts=True)
                    order = np.full(8 * n, -1, np.int32)
                    order[:len(ids)] = ids
                    offsets = np.full(8 * n + 1, 8 * n, np.int32)
                    offsets[:len(ids) + 1] = np.r_[0, np.cumsum(counts)]
                    empty = np.full((n, 2048), np.nan, np.float32)
                    data = dict(hidden=hidden[take], weights=weights[take], ids=order, offsets=offsets,
                                perm=np.argsort(picks, kind="stable").astype(np.int32),
                                middle=np.zeros(n * 8 * 128, np.float16),
                                partial=np.zeros(n * 8 * 2048, np.float32), routed=empty)
                    buffers = {k: put(case, x) for k, x in data.items()}
                    old = api.door("skinny", rows=n, width=128, **buffers, **matrices)
                    old()
                    card.wait()
                    got = buffers["routed"].get()
                    assert np.isfinite(got).all() and np.all(np.any(got != 0, axis=1))
                    if n == count:
                        short = got
                        total += short
                        continue
                    np.testing.assert_array_equal(got.view(np.uint32), short[take].view(np.uint32))
                    for k in ("middle", "partial", "routed"):
                        buffers[k].put(data[k])
                    if spoil:
                        matrices["g2"].put(np.zeros(256, np.float32))
                        new = old
                    else:
                        new = api.door("qwen_rows", rows=n, **buffers, **matrices)
                    new()
                    card.wait()
                    actual = buffers["routed"].get()
                    np.testing.assert_array_equal(actual.view(np.uint32), got.view(np.uint32))
                    for buf in buffers.values():
                        buf.get()
                    print(rank, n, "concentrated" if concentrated else "mixed", actual.size, "exact", flush=True)
                    if time and rank == 0 and n in (1024, 4096):
                        for lap in range(4):
                            for work in ((old, new) if lap % 2 == 0 else (new, old)):
                                print(lap, "old" if work is old else "new", card.microseconds(work, 16), flush=True)
    compare("experts", {"routed": total}, {"routed": ref}, count)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lib", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("--spoil", action="store_true")
    parser.add_argument("--time", action="store_true")
    check(**vars(parser.parse_args()))
