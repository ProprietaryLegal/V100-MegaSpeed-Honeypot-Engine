# SPDX-License-Identifier: Apache-2.0
"""qwen_short_gate_check.py LIB QWEN_TEST_ROOT. Compare shared gates against dense and FP64."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

from qwen_rows_test import Card, Kind, Room
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "links"))
from qwen_check import read_weights


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lib", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("--spoil", action="store_true")
    args = parser.parse_args()
    card = Card(0)
    api = Kind(card, args.lib, "experts")
    folder, image = args.root / "capture-129", args.root / "cut/rank0.hpk"
    weights = read_weights(image, json.loads((folder / "experts_shared.json").read_bytes()))
    router = read_weights(image, json.loads((folder / "experts_route.json").read_bytes()))["router"]
    x = np.fromfile(folder / "experts_shared.hidden.in", np.float16).reshape(-1, 2048)
    hidden = x.astype(np.float64)
    dot = hidden @ weights["bypass"].astype(np.float64).reshape(-1)
    gain = 1 / (1 + np.exp(-dot))
    for rank in range(4):
        gate, up = (np.split(weights[k].reshape(512, 2048), 4)[rank] for k in ("gate", "up"))
        a, b = (hidden @ w.astype(np.float64).T for w in (gate, up))
        middle = a / (1 + np.exp(-a)) * b
        for n in (65, 115, 128, 129, 256, 384, 511):
            ids = np.arange(n) % len(x)
            arrays = dict(hidden=x[ids], gate=gate, up=up, bypass=weights["bypass"], router=router,
                          perm=np.empty(8 * n, np.int32), offsets=np.empty(8 * n + 1, np.int32), ids=np.empty(8 * n, np.int32),
                          scores=np.empty((n, 256), np.float32), weights=np.empty((n, 8), np.float32),
                          middle=np.full((n, 128), np.nan, np.float16), gain=np.full(n, np.nan, np.float32))
            rooms = {k: Room(card, np.ascontiguousarray(v)) for k, v in arrays.items()}
            api.door("qwen_route", rows=n, rank=rank, cards=4, **rooms)()
            card.wait()
            compact = {k: rooms[k] for k in ("hidden", "gate", "up", "bypass")}
            compact.update({k: Room(card, arrays[k]) for k in ("middle", "gain")})
            if args.spoil:
                compact["up"] = Room(card, -up)
            api.door("qwen_short_gate", rows=n, **compact)()
            card.wait()
            for key, ref in (("middle", middle[ids]), ("gain", gain[ids])):
                new, old = compact[key].get(), rooms[key].get()
                assert np.isfinite(new).all()
                np.testing.assert_array_equal(new.view(np.uint16), old.view(np.uint16))
                error = np.linalg.norm(ref - new)
                assert error <= np.linalg.norm(ref - old)
                compact[key].free()
            for room in rooms.values():
                room.get()
                room.free()
        print(f"card {rank}: same middle and gains at all sizes, no larger FP64 error")


if __name__ == "__main__":
    main()
