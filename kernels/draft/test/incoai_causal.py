# SPDX-License-Identifier: Apache-2.0
"""Causal rows around tile and ring boundaries, against NumPy on captured Qwen4 rows."""
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "test"))
from card import Card, Kind, Room


def main(clean: Path, other: Path, capture: Path, time: bool, against: Path | None) -> None:
    card = Card(0)
    good, comparison = (Kind(card, folder, "draft") for folder in (clean, other))
    previous = Kind(card, against, "draft") if against else None
    x = np.fromfile(capture / "state_mix.hidden.out", np.float16).reshape(8, 2048)
    k, v = (x[:, i:i+256].reshape(8, 2, 128) for i in (0, 256))

    # A ring filled by repeating eight rows would hide a wrap error of eight slots.
    def history(name: str) -> np.ndarray:
        flat = np.fromfile(capture / name, np.float16)
        windows = np.lib.stride_tricks.sliding_window_view(flat, 256)
        return windows[:2056].reshape(2056, 2, 128)

    keys, values = history("experts_route.hidden.in"), history("experts_shared.hidden.in")
    cases = [(4, 1000), (8, 1000)] if time else [(2, 0), (3, 31), (4, 32), (5, 1000), (6, 2047), (7, 2054), (8, 4113)]
    for rows, root in cases:
        expected = np.empty((rows, 2, 8, 128), np.float64)
        for r in range(rows):
            slots = np.arange(max(0, root + r - 2047), root) % 2056
            q = x[r].reshape(2, 8, 128).astype(float)
            kk = np.concatenate((keys[slots], k[:r+1])).astype(float)
            vv = np.concatenate((values[slots], v[:r+1])).astype(float)
            scores = q @ kk.transpose(1, 2, 0) / np.sqrt(128.)
            p = np.exp(scores - scores.max(axis=-1, keepdims=True))
            expected[r] = (p @ vv.transpose(1, 0, 2)) / p.sum(axis=-1, keepdims=True)
        accepted = 0 if time else min(rows - 1, root)
        args = dict(first=np.array([root - accepted], np.int32), keys=keys, values=values, q=x[:rows], k=k[:rows], v=v[:rows],
                    sums=np.empty((rows, 16, 32, 130), np.float32), output=np.empty_like(expected, dtype=np.float16))
        if accepted:
            args["extra"] = np.array([accepted], np.int32)
        for lib in ((comparison, good, previous) if previous else (comparison, good)):
            data = {name: Room(card, np.ascontiguousarray(buf)) for name, buf in args.items()}
            launch = lib.door("causal", rows=rows, **{"extra": None, **data})
            launch()
            card.wait()
            if previous:
                if lib is good:
                    sums = data["sums"].get().view("<u4")
                    halves = data["output"].get().view("<u2")
                elif lib is previous:
                    np.testing.assert_array_equal(data["sums"].get().view("<u4"), sums)
                    np.testing.assert_array_equal(data["output"].get().view("<u2"), halves)
            got = data["output"].get().astype(float)
            error = np.linalg.norm(got - expected) / np.linalg.norm(expected)
            if not np.isfinite(error) or (error < .002) != (time or lib is not comparison):
                raise ValueError((root, rows, "clean" if lib is good else "comparison", error))
            if time:
                print(rows, "rows behind", root, "new" if lib is good else "old",
                      [round(card.microseconds(launch, 21), 2) for _ in range(3)], "us", flush=True)
            for room in data.values():
                room.get()
                room.free()
        if not time:
            print(rows, "rows behind", root, "matched, caught bad scores", "and matched all prior bits" if previous else "", flush=True)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clean", type=Path)
    parser.add_argument("other", type=Path, help="spoiled library, or previous good library with --time")
    parser.add_argument("capture", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--against", type=Path, help="also compare every partial sum and output bit with this prior build")
    mode.add_argument("--time", action="store_true")
    main(**vars(parser.parse_args()))
