# SPDX-License-Identifier: Apache-2.0
"""Layer-zero Muse products for the cuBLASLt comparison. Read real panels, including their per-rank strides."""
from __future__ import annotations

import json
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ladder import MIDDLE, WIDTH, inputs
from beside import Shape, unpacked


@dataclass
class Matrix:
    shape: Shape
    scales: tuple[float, ...]
    codes: np.ndarray
    blocks: np.ndarray

    def reference(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        # Include both ends of every output, both sides of panel boundaries, and every eighth panel.
        widths = self.shape.outputs
        rows = np.unique(np.linspace(0, len(x) - 1, min(len(x), 33), dtype=int))
        cols = np.concatenate([start + np.unique([0, 15, 16, 31, width - 1, *range(32, width, 256)])
                               for start, width in zip(np.cumsum([0] + widths[:-1]), widths)])
        left = x[rows].astype(np.float64)

        def product(indices: np.ndarray) -> np.ndarray:
            return left @ unpacked(self.codes, self.blocks, indices).T

        if self.shape.silu:
            gate = product(cols) * self.scales[0]
            want = gate / (1 + np.exp(-gate)) * (product(cols + widths[0]) * self.scales[1])
        else:
            want = product(cols) * np.repeat(self.scales, widths)[cols]
        return rows, cols, want


def errors(y: np.ndarray, ref: tuple[np.ndarray, np.ndarray, np.ndarray]) -> tuple[float, float]:
    rows, cols, want = ref
    assert np.isfinite(y).all() and y.any() and np.isfinite(want).all() and want.any()
    delta = y[np.ix_(rows, cols)] - want
    return float(np.max(abs(delta))), float(np.sqrt(np.mean(delta ** 2)))


def read(pack: Path, cards: int, product: str) -> Matrix:
    with pack.open("rb") as f:
        magic, version, size = struct.unpack("<8sII8x", f.read(24))
        assert magic == b"HONEYPK\0" and version == 1
        head = json.loads(f.read(size))
    assert head["family"] == "muse_glimmer" and head["cards"] == cards and cards in (1, 2)
    tensors = {t["name"]: t for t in head["tensors"]}
    start = (24 + size + 2097151) & -2097152
    group, names, width, sizes = {
        "gate": ("mlp", ["gate", "up"], WIDTH, [MIDDLE // cards] * 2),
        "down": ("mlp", ["down"], MIDDLE // cards, [WIDTH]),
        "qgkv": ("self_attn", ["q", "gate", "k", "v"], WIDTH, [4096 // cards] * 2 + [256 // cards] * 2),
        "o": ("self_attn", ["o"], 4096 // cards, [WIDTH]),
    }[product]
    keys = [f"layers.0.{group}.{name}_proj.weight" for name in names]

    def plane(suffix: str, layout: str, divisor: int) -> np.ndarray:
        parts = []
        for name, columns in zip(keys, sizes):
            t = tensors[name + suffix]
            assert t["layout"] == layout and t["bytes"] == columns * width // divisor
            part = np.fromfile(pack, np.uint8, t["bytes"], offset=start + t["offset"])
            parts.append(part.reshape(columns, width // divisor))
        return np.concatenate(parts)

    assert all(tensors[n]["shape"] == [c, width] for n, c in zip(keys, sizes))
    scale = tuple(float(tensors[k]["global_scale"]) for k in keys)
    shape = Shape(product, width, sizes[:1] if product == "gate" else sizes, product == "gate", 1)
    return Matrix(shape, scale, plane("", "qpn2", 2), plane("_scale", "qpn2_scales", 16))


def embeddings(packs: Path) -> np.ndarray:
    return inputs(packs / "tp1/rank0.hpk", 4096, WIDTH, 256)[0]
