# SPDX-License-Identifier: Apache-2.0
"""Compare direct strips to expansion + Lt on the same real rank and rows.

Build multiply/lt.cu twice in separate source trees. For direct set the
two split/silu cutoffs to 128, for Lt set both to 0. Supply the two output
folders in that order. Plain products already have a door for each method.
"""
import argparse
import json
from pathlib import Path
import struct

import numpy as np

from check_twelve import Card, Kind, ROLES, Rooms


def compare(args: argparse.Namespace) -> None:
    card = Card(0)
    direct, lt = [Kind(card, lib, "multiply") for lib in (args.direct, args.lt)]
    path = args.pack / "rank0.hpk"
    with path.open("rb") as f:
        magic, version, length = struct.unpack("<8sII8x", f.read(24))
        assert magic == b"HONEYPK\0" and version == 1
        head = json.loads(f.read(length))
    start = (24 + length + (1 << 21) - 1) & -(1 << 21)
    tensors = {t["name"]: t for t in head["tensors"]}
    for role, names in ROLES.items():
        parts = [tensors[f"layers.12.{p}_proj.weight"] for p in names]
        t = parts[0]
        c, width = t["shape"]
        eight = t["layout"] == "qpn8_strips"
        n = sum(p["shape"][0] for p in parts)
        size = width * 65 // 64 if eight else width * 3 // 2
        offset = t["offset"]
        for p in parts:
            assert p["offset"] == offset and p["layout"] == ("qpn8_strips" if eight else "fp12")
            offset += p["shape"][0] * size
        codes = np.memmap(path, np.uint8, "r", offset=start + t["offset"], shape=(n, size))
        scale = tuple(1. if eight else 2.**(p["by"] - 3) for p in parts)
        x = np.memmap(args.rows / f"12.{role}.f16", np.float16, "r").reshape(4096, -1)[:128, :width].copy()
        assert x.shape == (128, width) and np.isfinite(x).all() and x.any()
        with Rooms(card) as room:
            fields = dict(width=width, input=room(x), columns=c, codes=room(codes),
                          parts=(12 if width % 512 else 16) if eight else t["parts"])
            temp = n // 3 if role == "mlp" else n
            scratch = dict(expanded=room.empty(np.float16, temp, width))
            if len(parts) > 1:
                scratch.update(sums=room.empty(np.float32, 128, temp))
                fields.update(scale=scale)
            else:
                fields.update(scale=scale[0])
            if role == "attention":
                fields.update(kv_columns=parts[-1]["shape"][0])
                outputs = {k: room.empty(np.float16, 128, p["shape"][0]) for k, p in zip(("q", "gate", "k", "v"), parts)}
                names = ("twelve_split",) * 2
            else:
                fields.update(eight=int(eight))
                outputs = {"output": room.empty(np.float16, 128, c)}
                names = ("twelve_silu",) * 2 if role == "mlp" else ("twelve_rows", "twelve_plain")
            for count in (1, 8, 16, 17, 24, 32, 33, 48, 49, 64, 65, 80, 81, 96, 112, 128):
                runs = [lib.door(name, rows=count, **fields, **outputs, **({} if name == "twelve_rows" else scratch))
                        for lib, name in zip((direct, lt), names)]
                for run in runs:
                    run()
                    card.wait()
                    for out in outputs.values():
                        y = out.get()[:count]
                        assert np.isfinite(y).all() and y.any()
                samples = [[], []]
                for i in range(6):
                    for j in (i % 2, 1 - i % 2):
                        samples[j].append(card.microseconds(runs[j], 16))
                print(role, count, *(f"{min(v):.2f}/{np.median(v):.2f}/{max(v):.2f}" for v in samples), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("pack", "rows", "direct", "lt"):
        parser.add_argument(arg, type=Path)
    compare(parser.parse_args())
