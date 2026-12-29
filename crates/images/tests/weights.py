# SPDX-License-Identifier: Apache-2.0
"""Identify torchvision's integer coefficient precision from one-axis resizes."""

import numpy as np
import torch
from torchvision.transforms.v2 import functional as F

torch.set_num_threads(1)
for src, dst in [
    (123, 112),
    (112, 123),
    (511, 504),
    (513, 532),
    (512, 532),
    (384, 392),
    (137, 28),
    (1, 28),
    (65, 84),
    (20, 28),
    (162, 168),
    (385, 392),
    (1599, 1596),
    (935, 947),
    (947, 935),
]:
    x = np.random.default_rng(123).integers(0, 256, (3, 300, src), dtype=np.uint8)
    target = F.resize(
        torch.from_numpy(x),
        [300, dst],
        interpolation=F.InterpolationMode.LANCZOS,
        antialias=True,
    ).numpy()
    scale = src / dst
    f = max(1, scale)
    c = (np.arange(dst) + 0.5) * scale
    a = np.maximum(0, (c - 3 * f + 0.5).astype(int))
    idx = a[:, None] + np.arange(2 * int(np.ceil(3 * f)) + 1)
    dx = (idx + 0.5 - c[:, None]) / f
    w = np.where((np.abs(dx) < 3) & (idx < src), np.sinc(dx) * np.sinc(dx / 3), 0)
    w /= w.sum(axis=1, keepdims=True)
    values = x[:, :, idx.clip(0, src - 1)].astype(np.int32)
    diffs = {}
    for shift in range(13, 19):
        y = (
            np.einsum(
                "chwk,wk->chw", values, np.round(w * (1 << shift)).astype(np.int32)
            )
            + (1 << (shift - 1))
        ) >> shift
        diffs[shift] = np.count_nonzero(target != np.clip(y, 0, 255))
    print((src, dst), w.max(), diffs, flush=True)
