# SPDX-License-Identifier: Apache-2.0
"""qwen_rows_test.py LIB QWEN_TEST_ROOT [--rows ...] [--times]: a long prompt's routed experts on four cards, held against FP64.

Recorded rows with the experts that they chose, and a layer's weights; every card's quarter in turn. The weights are taken
apart as docs/formats.md says and not as the program does it. What the experts make of a row's numbers, and what each of them
adds to the row, must be the FP64 result rounded once: single halves may be one step beside it where that lies between two of
them, not more than one in fifty. A slot has the same bits in every prompt, however its expert's other slots lie."""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "test"))
from card import Card, Kind, Room  # noqa: E402

CARDS, WIDTH, MIDDLE = 4, 2048, 128
HALF, FLOAT, INT = np.float16, np.float32, np.int32
FLOAT_LOSS = 2.**-22  # of the sum of the terms' sizes
VALUES = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, 0, -.5, -1, -1.5, -2, -3, -4, -6], FLOAT)
INSIDE = [0, 2, 4, 6, 1, 3, 5, 7, 8, 10, 12, 14, 9, 11, 13, 15]  # which column of its sixteen a nibble belongs to


def matrix(codes: np.ndarray, scales: np.ndarray, inputs: int) -> np.ndarray:
    """NVFP4 panels as numbers [outputs][inputs], without the global scale; exact in FP32."""
    c = codes.reshape(-1, inputs // 16, 32, 8)
    s = scales.reshape(c.shape[:3])
    assert s.max() < 0x7f, "a negative scale or none at all"
    exponent, fraction = (s >> 3).astype(int), (s & 7) / 8
    scale = np.where(exponent > 0, np.ldexp(1 + fraction, exponent - 7), np.ldexp(fraction, -6)).astype(FLOAT)
    values = VALUES[np.stack((c & 15, c >> 4), -1).reshape(*c.shape[:3], 16)] * scale[..., None]
    u = np.arange(32)
    ordered = values[:, :, u % 4 + 4 * (u // 8) + 16 * (u // 4 % 2)]  # [panel][group][output][nibble]
    out = np.empty_like(ordered)
    out[..., INSIDE] = ordered
    return out.transpose(0, 2, 1, 3).reshape(-1, inputs)


class Layer:
    def __init__(self, root: Path) -> None:
        folder = root / "capture-129"
        meta = json.loads((folder / "experts_skinny.json").read_text())
        self.count = meta["args"]["rows"]

        def read(key: str, kind: type) -> np.ndarray:
            return np.fromfile(folder / f"experts_skinny.{key}.in", kind)

        self.picks = np.empty(self.count * 8, INT)
        self.picks[read("perm", INT)] = np.repeat(read("ids", INT), np.diff(read("offsets", INT)))
        self.hidden, self.weights = read("hidden", HALF).reshape(self.count, WIDTH), read("weights", FLOAT).reshape(self.count, 8)
        self.g13, self.g2 = read("g13", FLOAT), read("g2", FLOAT)
        self.packed = {}
        for key, (start, size) in meta["weights"].items():
            raw = np.memmap(root / "cut/rank0.hpk", np.uint8, "r", start, (size,))
            self.packed[key] = raw.reshape(256, 2 if key.endswith("13") else 64, CARDS, -1)

    def of(self, rank: int, key: str) -> np.ndarray:
        return np.ascontiguousarray(self.packed[key][:, :, rank])

    def middle(self, rank: int) -> tuple[np.ndarray, np.ndarray]:
        """Every slot's 128 numbers between the two matrices, and what sums in FP32 may lose of each."""
        out, single = np.empty((self.count * 8, MIDDLE)), np.empty((self.count * 8, MIDDLE))
        for e in np.unique(self.picks):
            slots = np.flatnonzero(self.picks == e)
            w = matrix(self.packed["w13"][e, :, rank], self.packed["s13"][e, :, rank], WIDTH).astype(np.float64)
            x = self.hidden[slots // 8].astype(np.float64)
            both, lost = x @ w.T * float(self.g13[e]), FLOAT_LOSS * (np.abs(x) @ np.abs(w).T) * float(self.g13[e])
            gate, up = both[:, :MIDDLE], both[:, MIDDLE:]
            silu = gate / (1 + np.exp(-gate))
            out[slots], single[slots] = silu * up, 1.1 * np.abs(up) * lost[:, :MIDDLE] + np.abs(silu) * lost[:, MIDDLE:]
        return out, single

    def parts(self, rank: int, middle: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """What every slot adds to its row, from the numbers in the middle; and what FP32 may lose."""
        out, single = np.empty((self.count * 8, WIDTH)), np.empty((self.count * 8, WIDTH))
        for e in np.unique(self.picks):
            slots = np.flatnonzero(self.picks == e)
            w = matrix(self.packed["w2"][e, :, rank], self.packed["s2"][e, :, rank], MIDDLE).astype(np.float64)
            x, by = middle[slots].astype(np.float64), float(self.g2[e]) * self.weights.ravel()[slots, None].astype(np.float64)
            out[slots], single[slots] = x @ w.T * by, FLOAT_LOSS * (np.abs(x) @ np.abs(w).T) * by
        return out, single


def rounded_once(name: str, got: np.ndarray, want: np.ndarray, single: np.ndarray) -> str:
    """`single`: what the sums in FP32 may be off by, where a result is small and its terms are not."""
    assert np.isfinite(got).all(), f"{name}: not a number"
    nearest = want.astype(HALF)
    step = np.spacing(np.abs(nearest)).astype(np.float64)
    beside, worst = float((got != nearest).mean()), float(((np.abs(got.astype(np.float64) - want) - single) / step).max())
    assert worst <= 1 and beside < .02, f"{name}: up to {worst:.2f} steps off, {beside:.4%} of all not the nearest"
    return f"{name} {beside:.3%}"


def prompts(layer: Layer, rows: list[int]) -> list[tuple[str, np.ndarray]]:
    chance = np.random.default_rng(7)
    few = lambda n: np.where(chance.random(n) < .6, chance.integers(0, 3, n), chance.integers(0, layer.count, n))
    return [(f"{n} rows", np.arange(n) % layer.count) for n in rows] + [("4096 times one row", np.zeros(4096, int)), ("3001 rows, most of them three", few(3001)),
                                                                    ("130 times one row", np.zeros(130, int)), ("201 rows, most of them three", few(201))]


def grouped(layer: Layer, take: np.ndarray) -> dict[str, np.ndarray]:
    n = len(take)
    picks = layer.picks.reshape(-1, 8)[take].ravel()
    ids, counts = np.unique(picks, return_counts=True)
    order, offsets = np.full(8 * n, -1, INT), np.full(8 * n + 1, 8 * n, INT)
    order[:len(ids)], offsets[:len(ids) + 1] = ids, np.r_[0, np.cumsum(counts)]
    return dict(hidden=layer.hidden[take], weights=layer.weights[take], ids=order, offsets=offsets, perm=np.argsort(picks, kind="stable").astype(INT),
                middle=np.full((n * 8, MIDDLE), np.nan, HALF), parts=np.full((n * 8, WIDTH), np.nan, HALF))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("lib", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("--rows", default="512,513,900,1023,1024,1025,4095,4096,64,65,115,129,255,256,511")
    parser.add_argument("--times", action="store_true")
    given = parser.parse_args()
    layer, card = Layer(given.root), Card(0)
    api, rows = Kind(card, given.lib, "experts"), [int(n) for n in given.rows.split(",")]
    with ThreadPoolExecutor(CARDS) as crew:
        middles = [] if given.times else list(crew.map(layer.middle, range(CARDS)))
    for rank in range(1 if given.times else CARDS):
        held = {k: Room(card, layer.of(rank, k)) for k in layer.packed} | {"g13": Room(card, layer.g13), "g2": Room(card, layer.g2)}
        known: dict[str, np.ndarray] = {}
        for name, take in prompts(layer, rows):
            rooms = {k: Room(card, np.ascontiguousarray(v)) for k, v in grouped(layer, take).items()}
            door = api.door("qwen_rows", rows=len(take), **rooms, **held)
            if given.times:
                laps = sorted(card.microseconds(door, 16) for _ in range(7))
                print(f"{name}: {laps[3]:.1f} us ({laps[0]:.1f} to {laps[-1]:.1f})", flush=True)
            else:
                door()
                card.wait()
                slots = (take[:, None] * 8 + np.arange(8)).ravel()
                first = np.unique(slots, return_index=True)
                said = []
                for key in ("middle", "parts"):
                    got = rooms[key].get()
                    if key not in known:
                        assert len(first[0]) == layer.count * 8, "the first prompt has every row"
                        known[key] = got[first[1]]
                        want = middles[rank] if key == "middle" else layer.parts(rank, known["middle"])
                        said.append(rounded_once(key, known[key], *want))
                    assert np.array_equal(got.view(np.uint16), known[key][slots].view(np.uint16)), f"{key}: a slot does not have the same bits everywhere"
                print(f"card {rank}, {name}: right{': one step beside the FP64 result ' + ', '.join(said) if said else ''}", flush=True)
            for room in rooms.values():
                room.get()
                room.free()
        for room in held.values():
            room.get()
            room.free()
    print("all right" if not given.times else "timed")


if __name__ == "__main__":
    main()
