# SPDX-License-Identifier: Apache-2.0
"""Check tall_plain on the Muse drafter. Run with a kernel folder and a one-card rank0.hpk."""
from __future__ import annotations

import argparse
import json
import struct
import sys
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "test"))
from beside import Rooms, halves, unpacked
from card import Card, Kind


def projection(pack: Path) -> tuple[np.ndarray, np.ndarray, float]:
    with pack.open("rb") as f:
        magic, version, length = struct.unpack("<8sII8x", f.read(24))
        assert magic == b"HONEYPK\0" and version == 1
        head = json.loads(f.read(length))
        assert head["family"] == "muse_glimmer" and head["cards"] == 1
        start = (24 + length + (1 << 21) - 1) & -(1 << 21)
        tensors = {t["name"]: t for t in head["tensors"]}
        w, s = tensors["dflash2.fc.weight"], tensors["dflash2.fc.weight_scale"]
        assert w["layout"] == "qpn2" and w["shape"] == [6656, 33280]
        assert s["layout"] == "qpn2_scales" and s["shape"] == [6656, 2080]
        f.seek(start + w["offset"])
        codes = np.fromfile(f, np.uint8, w["bytes"]).reshape(6656, 16640)
        f.seek(start + s["offset"])
        scales = np.fromfile(f, np.uint8, s["bytes"]).reshape(6656, 2080)
        return codes, scales, float(w["global_scale"])


def check(kind: Kind, pack: Path) -> None:
    codes, scales, scale = projection(pack)
    rows, columns, width = 81, 6656, 33280
    x = halves(width, rows, width)
    # Check both ends of every panel in FP64, including the final width group.
    sample = np.arange(columns).reshape(-1, 32)[:, [0, -1]].ravel()
    exact = x.astype(np.float64) @ unpacked(codes, scales, sample).T * scale
    assert np.isfinite(exact).all() and exact.any()
    # Same allowance as test/edges.py, one half rounding and truncation in each tensor step.
    limit = np.spacing(np.abs(exact).astype(np.float16)).astype(np.float64) / 2
    limit += width / 4 * 2.0**-23 * np.sqrt(np.mean(exact**2))

    def run(k: int) -> np.ndarray:
        # Extend at the front. Losing the last step would still lose real products.
        def extend(data: np.ndarray, group: int) -> np.ndarray:
            panels = data.reshape(columns // 32, width // 16, 32 * group)
            return np.pad(panels, ((0, 0), (k // 16 - width // 16, 0), (0, 0)))

        with Rooms(kind.card) as room:
            out = room(np.full((rows, columns), np.nan, np.float16))
            kind.door("tall_plain", rows=rows, width=k, columns=columns, scale=scale,
                      codes=room(extend(codes, 8)), scales=room(extend(scales, 1)),
                      input=room(np.pad(x, ((0, 0), (k - width, 0)))), output=out)()
            kind.card.wait()
            got = out.get()
            assert np.isfinite(got).all(), f"missing or nonfinite output at width {k}"
            error = np.abs(got[:, sample] - exact)
            assert (error <= limit).all(), f"width {k}, maximum error {error.max():.3g}"
            print(f"{rows} x {k} by {columns}, {error.size} against FP64, max error {error.max():.3g}, "
                  f"{np.count_nonzero(got)} nonzero, CRC32 {zlib.crc32(got):08x}", flush=True)
            return got.view(np.uint16)

    first = run(width)
    np.testing.assert_array_equal(run(40960), first)
    np.testing.assert_array_equal(run(width), first)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("pack", type=Path)
    parser.add_argument("--card", type=int, default=0)
    args = parser.parse_args()
    check(Kind(Card(args.card), args.folder, "multiply"), args.pack)
