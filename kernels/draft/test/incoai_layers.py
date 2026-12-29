# SPDX-License-Identifier: Apache-2.0
"""Check Qwen4 history and head products against real TP4 planes and captured rows."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "test"))
from card import Card, Kind, Room


class Planes:
    def __init__(self, file: Path):
        with file.open("rb") as f:
            prefix = f.read(24)
            header = json.loads(f.read(int.from_bytes(prefix[12:16], "little")))
        self.cards = header["cards"]
        self.file = file
        self.start = file.stat().st_size - header["data_bytes"]
        self.planes = {p["name"]: p for p in header["tensors"]}

    def weight(self, name: str) -> np.ndarray:
        p = self.planes[name + ".weight"]
        return np.memmap(self.file, "<f2", "r", self.start + p["offset"], tuple(p["shape"]))


def inputs(capture: Path) -> np.ndarray:
    return np.vstack([np.fromfile(capture / file, np.float16).reshape(8, 2048)
                      for file in ("head_greedy_half.input.in", "state_mix.hidden.out")])


def run(pack: Path, capture: Path, kernels: Path, damaged: Path, time: bool) -> None:
    card = Card(0)
    planes = Planes(pack / "rank0.hpk")
    if planes.cards != 4:
        raise ValueError("expected a TP4 pack")
    plane = planes.weight
    products = Kind(card, kernels, "multiply")
    good, bad = (Kind(card, path, "draft") for path in (kernels, damaged))
    hidden = inputs(capture)

    def check(name, weights, sizes):
        # Every plane and every row are compared with an independent FP32 multiply.
        width = next(iter(weights.values())).shape[0]
        parts = [m for w in weights.values() for m in (np.vsplit(w, 2) if name == "qwen_history" else [w])]
        reference = [hidden.astype("f") @ mat.astype("f").T for mat in parts]
        device = {key: Room(card, mat) for key, mat in weights.items()}
        matrices = [Room(card, part) for part in parts]
        for rows in sizes:
            x = Room(card, hidden[:rows])
            y = Room(card, np.empty((len(weights), rows, width), np.float16))
            old = []
            for part, matrix in zip(parts, matrices, strict=True):
                group = 8 if name == "qwen_history" else rows
                for first in range(0, rows, group):
                    length = min(rows - first, group)
                    args = dict(input=Room(card, hidden[first:first+length]),
                                output=Room(card, np.empty((length, len(part)), np.float16)))
                    call = products.door("half_rows", rows=length, width=2048, columns=len(part), matrix=matrix, **args)
                    old.append((args, call))

            def separate():
                for _, call in old:
                    call()

            separate()
            card.wait()
            expected = np.concatenate([ref[:rows].ravel() for ref in reference])
            original = np.concatenate([args["output"].get().ravel() for args, _ in old])
            for lib in (bad, good):
                shape = {"columns": width} if name == "qwen_head" else {}
                launch = lib.door(name, rows=rows, input=x, output=y, **shape, **device)
                launch()
                card.wait()
                values = y.get().ravel()
                error = np.linalg.norm(values - expected) / np.linalg.norm(expected)
                same = np.array_equal(values.view("<u2"), original.view("<u2"))
                if not np.isfinite(error) or (error < .002) != (lib is good) or same != (lib is good):
                    raise ValueError((name, rows, error, same))
            print(name, rows, "matched NumPy and original halves, caught wrong values", flush=True)
            if time:
                for label, fn in (("before", separate), ("after", launch)):
                    print(name, rows, label, [round(card.microseconds(fn, 21), 2) for _ in range(3)], "us", flush=True)
            for args, _ in old:
                for room in args.values():
                    room.get()
                    room.free()
            x.get()
            x.free()
            y.free()
        for w in [*matrices, *device.values()]:
            w.get()
            w.free()

    pairs = {f"layer{i}": np.vstack([plane(f"dflash2.layers.{i}.self_attn.{side}_proj") for side in ("k", "v")])
             for i in range(5)}
    check("qwen_history", pairs, (8, 16) if time else range(1, 17))
    check("qwen_head", {"matrix": plane("lm_head")}, (9, 12, 16) if time else range(9, 17))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("pack", "capture", "kernels", "damaged"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--time", action="store_true")
    run(**vars(parser.parse_args()))
