# SPDX-License-Identifier: Apache-2.0
"""Numerical witness. Use the row cosine limits in paper/tests/reference.py."""
import sys

import numpy as np


def residuals(rows, reference):
    assert rows.shape == reference.shape and rows.shape[0] == 6 and rows.shape[2] == 8192
    for i, (actual, expected) in enumerate(zip(rows, reference, strict=True), 1):
        a, b = actual.astype("float64"), expected.astype("float64")
        cosine = (a*b).sum(-1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
        error = abs(a-b).max()
        print(f"layer {i} rows {len(cosine)} cosine min {cosine.min():.9f} "
              f"mean {cosine.mean():.9f} max abs {error:.9g}", flush=True)
        if not (np.isfinite(error) and cosine.mean() > .999 and cosine.min() > .99):
            raise ValueError(f"layer {i} residual disagreement")


def tokens(answer, reference):
    assert len(answer) == len(reference) == 32
    for i, (got, want) in enumerate(zip(answer, reference, strict=True)):
        if got != want:
            raise ValueError(f"greedy token {i}: received {got}, expected {want}")
    print("32/32 greedy token IDs exact", flush=True)


if __name__ == "__main__":
    saved = np.load(sys.argv[1])
    if sys.argv[2] == "spoil-row":
        rows = saved["rows"].copy()
        rows[0, 0] *= -1
        residuals(rows, saved["rows"])
    elif sys.argv[2] == "spoil-word":
        answer = saved["answer"].copy()
        answer[-1] ^= 1
        tokens(answer, saved["answer"])
    else:
        raise ValueError("choose spoil-row or spoil-word")
