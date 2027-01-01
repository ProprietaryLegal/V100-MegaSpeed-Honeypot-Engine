# SPDX-License-Identifier: Apache-2.0
"""A prompt's last one to eight rows beside another prompt leave one state, not one a row.

  qwen_delta_keep.py LIBDIR

On a card whose written rounds keep a tape, a chat has room for one state behind a pass. Asked for that one, `state_delta` has to
leave what it leaves of the last row when it keeps every row's, bit for bit, the same outputs, and nothing beside that one room
(each piece lies between two guards). Asked for any other number it has to refuse. The bits of the form that keeps all rows are
checked against FP64 here, with a step of the recurrence as the door's own text has it.
"""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from card import Card, Kind, Room  # noqa: E402

HALF, F32, F64 = np.float16, np.float32, np.float64


def inputs(rows: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(1000 + rows)

    def some(shape: tuple[int, ...], size: float, kind: type) -> np.ndarray:
        return (rng.standard_normal(shape) * size).astype(kind)

    return dict(projected=some((rows, 12352), 1.0, HALF), conv=some((8192, 4), 0.5, HALF), decay=some((32,), 0.3, HALF) - HALF(3), bias=some((32,), 0.3, HALF),
                norm=some((128,), 0.2, HALF) + HALF(1), past=some((3, 8192), 1.0, HALF), before=some((32, 128, 128), 0.1, F32))


def paper(x: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Every row's matrices and output by doors.def, in FP64."""
    rows = len(x["projected"])
    p, conv = x["projected"].astype(F64), x["conv"].astype(F64)
    series = np.vstack((x["past"].astype(F64), p[:, :8192]))
    y = sum(series[t:t + rows] * conv[:, t] for t in range(4))
    y = y / (1 + np.exp(-y))
    q, k = (z / np.sqrt((z * z).sum(axis=2, keepdims=True) + 1e-6) for z in (y[:, :2048].reshape(rows, 16, 128), y[:, 2048:4096].reshape(rows, 16, 128)))
    v, z = y[:, 4096:].reshape(rows, 32, 128), p[:, 8192:12288].reshape(rows, 32, 128)
    beta = 1 / (1 + np.exp(-p[:, 12288:12320]))
    gate = np.exp(-np.exp(x["decay"].astype(F64)) * np.logaddexp(0.0, p[:, 12320:] + x["bias"].astype(F64)))
    state, states, outputs = x["before"].astype(F64), [], []
    for r in range(rows):
        key, query = np.repeat(k[r], 2, axis=0), np.repeat(q[r], 2, axis=0)
        state = state * gate[r, :, None, None]
        state = state + key[:, :, None] * (beta[r, :, None] * (v[r] - np.einsum("hk,hkv->hv", key, state)))[:, None, :]
        raw = np.einsum("hk,hkv->hv", query, state) / np.sqrt(128.0)
        states.append(state)
        outputs.append(raw * x["norm"].astype(F64) / (1 + np.exp(-z[r])) / np.sqrt((raw * raw).mean(axis=1, keepdims=True) + 1e-6))
    return np.stack(states), np.stack(outputs)


def run(card: Card, state: Kind, x: dict[str, np.ndarray], keep: int) -> dict[str, np.ndarray]:
    rows = len(x["projected"])
    left = dict(history=np.full((keep, 3, 8192), np.nan, HALF), matrices=np.full((keep, 32, 128, 128), np.nan, F32), output=np.full((rows, 32, 128), np.nan, HALF),
                scratch=np.full((rows, 8192), np.nan, F32))
    rooms = {name: Room(card, content) for name, content in (x | left).items()}
    try:
        state.door("delta", rows=rows, keep=keep, **rooms)()
        card.wait()
        return {name: rooms[name].get() for name in ("history", "matrices", "output")}
    finally:
        for room in rooms.values():
            room.free()


def same(a: np.ndarray, b: np.ndarray, what: str) -> None:
    assert not np.isnan(a).any(), f"{what}: not written everywhere"
    assert np.array_equal(a.view(np.uint8), b.view(np.uint8)), f"{what}: other bits"


def main() -> None:
    card = Card(0)
    print(card.name, flush=True)
    state = Kind(card, Path(sys.argv[1]), "state")
    for rows in range(1, 9):
        x = inputs(rows)
        every = run(card, state, x, rows)
        states, outputs = paper(x)
        off = np.abs(every["matrices"] - states).max() / np.abs(states).max(), np.abs(every["output"] - outputs).max() / np.abs(outputs).max()
        assert off[0] < 2e-6 and off[1] < 1.2e-3, f"{rows} rows are off FP64 by {off}"  # FP32 sums of 128; a half's own rounding of 2**-11 and as much again
        series = np.vstack((x["past"], x["projected"][:, :8192]))
        same(every["history"], np.stack([series[r + 1:r + 4] for r in range(rows)]), f"{rows} rows, the history of each")
        last = run(card, state, x, 1)
        for name in ("history", "matrices"):
            same(last[name][0], every[name][-1], f"{rows} rows, {name} of the last one alone")
        same(last["output"], every["output"], f"{rows} rows, outputs when only the last state is kept")
        print(f"   {rows} rows: the last state alone as with all kept; off FP64 by {off[0]:.1e} and {off[1]:.1e} of the largest", flush=True)
    wrong = [(3, 2), (8, 7), (9, 2), (9, 9)]
    for rows, keep in wrong:
        try:
            run(card, state, inputs(rows), keep)
        except RuntimeError as why:
            assert "wrong number of snapshots" in str(why), why
        else:
            raise AssertionError(f"{rows} rows with {keep} states went through")
    print(f"PASS, and {len(wrong)} other numbers of states refused", flush=True)


if __name__ == "__main__":
    main()
