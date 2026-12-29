# SPDX-License-Identifier: Apache-2.0
"""Prepare per-picture identities and compare the Rust round to Meta's CPU rows."""
import hashlib
import sys
from pathlib import Path
import numpy as np

DOORS = "patch dense start center turn attend add gelu shuffle put".split()


def prepare(folder: Path) -> None:
    patches = (folder / "patches").read_bytes()
    ids = bytearray()
    for line in (folder / "grid").read_bytes().splitlines():
        h, w = map(int, line.split())
        size = h * w * 4 * 1176 * 4
        assert len(patches) >= size
        ids += hashlib.sha256(b"muse-glimmer-1.5\0" + line + b"\0" + patches[:size]).digest()
        patches = patches[size:]
    assert not patches and ids
    (folder / "ids").write_bytes(ids)


def errors(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    delta = x - y
    dot = np.sum(x * y, dtype=np.float64)
    norm = np.sqrt(np.sum(x * x, dtype=np.float64) * np.sum(y * y, dtype=np.float64))
    return float(dot / norm) if norm > 0 else 0., float(np.sqrt(np.mean(delta ** 2))), float(np.abs(delta).max())


def weakest(x: np.ndarray, y: np.ndarray) -> float:
    def dot(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return np.sum(a * b, axis=1, dtype=np.float64)

    denominator = np.sqrt(dot(x, x) * dot(y, y))
    assert (denominator > 0).all(), "empty cell vector"
    return float((dot(x, y) / denominator).min())


def judge(ref: np.ndarray, half: np.ndarray, gpu: np.ndarray, label: str) -> bool:
    assert ref.shape == half.shape == gpu.shape and ref.size > 0
    assert np.isfinite(ref).all() and np.isfinite(half).all()
    if not np.isfinite(gpu).all():
        print(label, "nonfinite output")
        return False
    control = errors(ref, half)
    cos, rms, maximum = errors(ref, gpu)
    print(f"{label}  cosine={cos:.9f} rms={rms:.6g} max={maximum:.6g}  "
          f"half control {control[0]:.9f} {control[1]:.6g} {control[2]:.6g}")
    return bool(cos >= .999 and rms <= 2 * control[1] + .001
                and maximum <= 3 * control[2] + .002 * np.abs(ref).max())


def check(folder: Path) -> None:
    ref = np.fromfile(folder / "float", "<f4").reshape(-1, 6656)
    half = np.fromfile(folder / "half", "<f4").reshape(ref.shape)
    if folder.name == "one":
        for door in DOORS:
            bad = np.fromfile(folder / f"bad-{door}", "<f2").astype("f").reshape(ref.shape)
            assert not judge(ref, half, bad, "spoiled " + door), door
    gpu = np.fromfile(folder / "gpu", "<f2").astype("f").reshape(ref.shape)
    first = np.fromfile(folder.parent / "first", "<f4").astype("d")
    hidden = np.fromfile(folder / "hidden", "<f2").reshape(ref.shape)
    for at in range(0, len(gpu), 64):
        x = gpu[at:at+64].astype("d")
        target = x * (1 + first) / np.sqrt(np.mean(x*x, axis=1, keepdims=True) + 1e-5)
        # Allow a last-bit change from FP32 reductions around a binary16 midpoint.
        rounded = target.astype("<f2")
        assert np.isfinite(rounded).all()
        assert (np.abs(hidden[at:at+64].astype("f") - rounded) <= np.spacing(np.abs(rounded))).all(), at
    start = 0
    for line in (folder / "grid").read_text().splitlines():
        h, w = map(int, line.split())
        end = start + h * w
        rows = slice(start, end)
        assert judge(ref[rows], half[rows], gpu[rows], f"{folder.name} {h}x{w}")
        print(f"weakest row {weakest(ref[rows], gpu[rows]):.9f}, half {weakest(ref[rows], half[rows]):.9f}")
        start = end
    assert start == ref.shape[0]


if __name__ == "__main__":
    action = {"prepare": prepare, "check": check}[sys.argv[1]]
    assert len(sys.argv) > 2
    for path in map(Path, sys.argv[2:]):
        action(path)
