# SPDX-License-Identifier: Apache-2.0
"""Weights of twelve bits as kernels/common/twelve.cuh reads them, made with numpy; test_twelve.py fetches them back by the sums of docs/formats.md."""

from __future__ import annotations

import numpy as np

FRONT_MOST, FRONT_REST, BACK_MOST, BACK_REST = 0xA7E0A7E0, 0x18181818, 0x1F581F58, 0xA0A0A0A0


def exponent(matrix: np.ndarray) -> int:
    """The smallest number from nothing on with which the largest weight stays below 2^(by - 2)."""
    most, by = float(np.abs(matrix).max()), 0
    while most >= 2.0 ** (by - 2):
        by += 1
    return by


def patterns(matrix: np.ndarray, by: int) -> np.ndarray:
    """2^(3 - by) times the weights as FP16, rounded to what has nothing in the last three bits: to the even one if two are as near."""
    x = (matrix.astype(np.float32) * np.float32(2.0 ** (3 - by))).astype(np.float16).view(np.uint16)
    size, rest = x & 0x7FFF, x & 7
    size = (size & ~np.uint16(7)) + np.where((rest > 4) | ((rest == 4) & ((size >> 3 & 1) == 1)), 8, 0).astype(np.uint16)
    assert int(size.max()) < 0x4000
    return (x & 0x8000) | size


def settled(matrix: np.ndarray) -> np.ndarray:
    """The weights that the codes stand for, as FP16."""
    by = exponent(matrix)
    return (patterns(matrix, by).view(np.float16).astype(np.float32) * np.float32(2.0 ** (by - 3))).astype(np.float16)


def encode(matrix: np.ndarray, parts: int) -> tuple[np.ndarray, int]:
    """[outputs][inputs] as codes: [strip][phase][unit][load][lane][four words]; and the exponent."""
    columns, width = matrix.shape
    span, by = width // parts, exponent(matrix)
    assert columns % 8 == 0 and span % 32 == 0 and parts % 4 == 0
    x = patterns(matrix, by).astype(np.uint32).reshape(columns // 8, 8, parts // 4, 4, span // 32, 4, 4, 2)
    pairs = x[..., 0] | x[..., 1] << 16  # [strip][column][phase][group][unit][eight inputs][pair]
    turn = lambda v, up: v << up | v >> (32 - up)
    a, b, c, d = (pairs[..., k] for k in range(4))
    first = (a & FRONT_MOST) | turn(b & BACK_MOST, 8)
    second = (c & FRONT_MOST) | turn(d & BACK_MOST, 8)
    both = (a & FRONT_REST) | (b & BACK_REST) | turn(c & FRONT_REST, 30) | turn(d & BACK_REST, 1)
    words = np.stack([first, second, both], -1)  # [strip][column][phase][group][unit][eight inputs][three]
    words = words.reshape(*words.shape[:5], 12).transpose(0, 2, 4, 3, 1, 5)  # [strip][phase][unit][group][column][twelve]
    lane = np.arange(32)
    by_lane = words[:, :, :, lane >> 2 & 3, (lane & 3) + (lane >> 4) * 4]  # [strip][phase][unit][lane][twelve]
    s, p, u = by_lane.shape[:3]
    return by_lane.reshape(s, p, u, 32, 3, 4).transpose(0, 1, 2, 4, 3, 5).copy(), by
