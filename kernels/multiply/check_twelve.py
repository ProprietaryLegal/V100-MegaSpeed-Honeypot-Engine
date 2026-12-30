# SPDX-License-Identifier: Apache-2.0
"""Check real Muse fp12 products. See docs/formats.md for the CPU and device commands."""
from __future__ import annotations

import argparse
import ctypes as C
import json
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "test"))
from beside import Rooms
from card import Card, Kind

ROLES = {
    "attention": ("self_attn.q", "self_attn.gate", "self_attn.k", "self_attn.v"),
    "self_attn.o_proj": ("self_attn.o",),
    "mlp": ("mlp.gate", "mlp.up"),
    "mlp.down_proj": ("mlp.down",),
}


def tensor(root: Path, key: str, dtype: str) -> np.ndarray:
    path = root / json.loads((root / "model.safetensors.index.json").read_text())["weight_map"][key]
    with path.open("rb") as f:
        length, = struct.unpack("<Q", f.read(8))
        item = json.loads(f.read(length))[key]
    assert item["dtype"] == dtype
    return np.memmap(path, {"BF16": "<u2", "I32": "<i4"}[dtype], "r", offset=length + 8 + item["data_offsets"][0], shape=tuple(item["shape"]))


def original(root: Path, name: str, height: int, width: int, by: int | None) -> np.ndarray:
    key = "model.language_model." + name
    if by is None:
        codes = tensor(root, key + "_packed", "I32").view(np.uint8)[:height, :width]
        scale = tensor(root, key + "_scale", "BF16")[:height, :width//128]
        step = (scale.astype(np.uint32) << 16).view(np.float32)
        return ((codes.reshape(height, -1, 128).astype(np.float32) - 128) * step[:, :, None]).reshape(height, width).astype(np.float16)
    b = tensor(root, key, "BF16")
    # Rank zero. Round at the step of the bottom interval before conversion to half.
    x = (b[:height, :width].astype(np.uint32) << 16).view(np.float32)
    return (np.rint(x * 2.**(24 - by)) * 2.**-21).astype(np.float16)


class Product:
    def __init__(self, args: argparse.Namespace, role: str):
        self.role = role
        path = args.pack / "rank0.hpk"
        with path.open("rb") as f:
            magic, version, length = struct.unpack("<8sII8x", f.read(24))
            assert magic == b"HONEYPK\0" and version == 1
            head = json.loads(f.read(length))
        self.cards = head["cards"]
        tensors = {t["name"]: t for t in head["tensors"]}
        items = [tensors[f"layers.{args.layer}.{p}_proj.weight"] for p in ROLES[role]]
        self.columns, self.width = items[0]["shape"]
        self.eight = items[0]["layout"] == "qpn8_strips"
        self.parts = (12 if self.width % 512 else 16) if self.eight else items[0]["parts"]
        self.scale = tuple(1. if self.eight else 2.**(t["by"] - 3) for t in items)
        self.n = sum(t["shape"][0] for t in items)
        self.kv = items[-1]["shape"][0]
        start = (24 + length + (1 << 21) - 1) & -(1 << 21)
        self.codes = np.memmap(path, np.uint8, "r", offset=start + items[0]["offset"],
                               shape=(self.n, self.width * 65 // 64 if self.eight else self.width * 3 // 2))
        self.w = np.empty((self.n, self.width), np.float16)
        pos = 0
        for item in items:
            count, width = item["shape"]
            assert width == self.width and item["layout"] == ("qpn8_strips" if self.eight else "fp12")
            assert self.eight or self.parts == item["parts"]
            assert item["offset"] == items[0]["offset"] + pos * self.codes.shape[1]
            self.w[pos:pos+count] = original(args.original, item["name"], count, width, None if self.eight else item["by"])
            pos += count
        self.x = np.memmap(args.rows / f"{args.layer}.{role}.f16", np.float16, "r").reshape(4096, -1)
        assert self.x.shape[1] == (self.width * self.cards if len(items) == 1 else self.width)
        assert np.isfinite(self.x).all() and self.x.any()

    def host(self, lib: C.CDLL, spoil: bool) -> None:
        n = self.n // 3 if self.role == "mlp" else self.n
        gap = self.columns - n // 2 if self.role == "mlp" else 0
        for first in range(0, gap + 1, n // 2):
            out = np.full((self.width, n), np.nan, np.float16)
            lib.expand(C.c_void_p(self.codes.ctypes.data), C.c_void_p(out.ctypes.data),
                       self.width, self.parts, n, first, gap, int(self.eight))
            if spoil:
                out.view(np.uint16)[-1, -1] ^= 8
            for start, dest in ((first, 0), (first + n // 2 + gap, n // 2)):
                want = self.w[start:start+n//2]
                got = out.T[dest:dest+n//2]
                np.testing.assert_array_equal(want.view(np.uint16), got.view(np.uint16))
        print(f"{self.cards} ranks, {self.role}, {self.w.size} half patterns, {np.count_nonzero(self.w)} nonzero", flush=True)

    def truth(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        # Include both sides of each 32-column panel and the final row.
        ix = np.arange(self.columns).reshape(-1, 32)[:, [0, -1]].ravel()
        cuts = [self.columns] * len(self.scale)
        if self.role == "attention":
            cuts[2:] = [self.kv] * 2
        samples, parts, bounds, rms = [], [], [], []
        data = x.astype(np.float64)
        u = (self.width // 4) * 2.**-23
        for offset, count, scale in zip(np.cumsum([0] + cuts), cuts, self.scale):
            sample = offset + ix[ix < count]
            samples.append(sample)
            w = self.w[sample].astype(np.float64).T * scale
            y = data @ w
            parts.append(y)
            # Dot products have very different scales. Use the absolute terms
            # of each dot for its forward error, and check the RMS separately.
            bounds.append((np.abs(data) @ np.abs(w)) * (u / (1 - u)))
            rms.append(np.full_like(y, np.sqrt(np.mean(y**2)) * u))
        if self.role == "mlp":
            a, b = parts
            s = a / (1 + np.exp(-a))
            y = s * b
            def propagated(da: np.ndarray, db: np.ndarray) -> np.ndarray:
                return 1.1 * np.abs(b) * da + np.abs(s) * db + 1.1 * da * db
            return ix, y, propagated(*bounds), propagated(*rms)
        return np.concatenate(samples), np.hstack(parts), np.hstack(bounds), np.hstack(rms)

    def device(self, kind: Kind, rows: int, deal: bool, direct: bool = False) -> None:
        n, c = self.n, self.columns
        x = np.ascontiguousarray(self.x[:rows, :self.width])
        ix, y, limit, rms = self.truth(x)
        with Rooms(kind.card) as room:
            fields = dict(width=self.width, rows=rows, input=room(x), parts=self.parts, codes=room(self.codes))
            if deal:
                name = "deal"
                stride = ((rows + 128*self.cards - 1) // (128*self.cards)) * 128 * c * 4
                boxes = [room(np.zeros(256 + 2*(self.cards-1)*stride, np.uint8)) for _ in range(self.cards)]
                fields.update(rank=0, cards=self.cards, stride=stride, scale=self.scale[0],
                              **{f"box{i}": b for i, b in enumerate(boxes + [None]*(4-self.cards))})
            else:
                fields.update(columns=c)
                if self.role == "attention":
                    name = "split"
                    fields.update(kv_columns=self.kv, scale=self.scale)
                    outputs = {k: room(np.full((rows, size), np.nan, np.float16))
                               for k, size in zip(("q", "gate", "k", "v"), (c, c, self.kv, self.kv))}
                    fields.update(outputs)
                else:
                    name = "silu" if self.role == "mlp" else "rows" if direct else "plain"
                    if name == "silu":
                        n //= 3
                    outputs = {"output": room(np.full((rows, c), np.nan, np.float16))}
                    fields.update(outputs, scale=self.scale if name == "silu" else self.scale[0])
            if name != "split":
                fields.update(eight=int(self.eight))
            if name != "rows":
                fields.update(expanded=room.empty(np.float16, self.width, n))
            if name not in ("plain", "rows"):
                fields.update(sums=room.empty(np.float32, rows, n))
            run = kind.door("twelve_" + name, **fields)
            run()
            kind.card.wait()
            if deal:
                got = np.empty_like(y)
                sums = fields["sums"].get()
                assert np.isfinite(sums).all()
                for owner, box in enumerate(boxes):
                    begin = 256 + (self.cards - 1) * stride * int(owner != 0)
                    data = box.get()[begin:begin+stride].view(np.float32).reshape(-1, c//16, 2, 2, 8)
                    for r in range(owner*128, rows, 128*self.cards):
                        for row in range(r, min(r+128, rows)):
                            p = row // (128*self.cards) * 128 + row % 128
                            flat = data[p//2, :, p%2].reshape(-1, 8)[:, [0, 1, 4, 5, 2, 3, 6, 7]]
                            # Every transmitted bit must equal the Lt result, including outliers.
                            np.testing.assert_array_equal(flat.ravel().view(np.uint32), sums[row].view(np.uint32))
                            got[row] = flat.ravel()[ix]
                rounding = np.zeros_like(y)
            else:
                out = np.hstack([o.get() for o in outputs.values()])
                assert np.isfinite(out).all()
                got = out[:, ix]
                # Distance to the boundary of the half's rounding interval, on
                # the side facing the reference (spacing changes at powers of 2).
                adjacent = np.nextafter(got, np.where(got < y, np.float16(np.inf), np.float16(-np.inf)))
                rounding = np.abs(adjacent.astype(np.float64) - got) / 2
            assert np.isfinite(y).all() and np.count_nonzero(y) and np.count_nonzero(got)
            error = np.abs(got - y)
            excess = np.maximum(error - rounding, 0)
            assert np.mean(excess**2) <= np.mean(rms**2), (name, rows, "RMS")
            assert (excess <= limit).all(), (name, rows, np.max(excess - limit))
            print(f"{name} {rows} rows, {y.size} vs FP64, {np.count_nonzero(got)} nonzero, max error {error.max():.3g}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("pack", type=Path)
    parser.add_argument("rows", type=Path)
    parser.add_argument("--layer", type=int, default=12)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--host", type=Path)
    mode.add_argument("--device", type=Path)
    parser.add_argument("--spoil", action="store_true")
    args = parser.parse_args()
    if args.host:
        lib = C.CDLL(str(args.host))
        lib.expand.restype = lib.check_post.restype = None
        for cards in (2, 4):
            for count in (81, 128, 129, 513, 4096, 8191, 8192):
                lib.check_post(cards, count)
        for role in ROLES:
            product = Product(args, role)
            product.host(lib, args.spoil)
    else:
        assert not args.spoil
        kind = Kind(Card(0), args.device, "multiply")
        for role in ROLES:
            p = Product(args, role)
            for rows in (*range(1, 17), 17, 80, 81, 129, 513, 4096):
                p.device(kind, rows, False)
                if rows <= 80 and len(p.scale) == 1:
                    p.device(kind, rows, False, direct=True)
                if rows > 80 and len(p.scale) == 1:
                    p.device(kind, rows, True)


if __name__ == "__main__":
    main()
