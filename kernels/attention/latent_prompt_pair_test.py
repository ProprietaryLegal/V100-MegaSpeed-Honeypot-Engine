# SPDX-License-Identifier: Apache-2.0
"""Time just the two 512-wide projections. No reset, append, or cache work."""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "experts/test"))
from product_pairs import pairs  # noqa: E402
from six import Card, Kind, Room, same  # noqa: E402


def ordered(hidden: np.ndarray, packed: np.ndarray) -> np.ndarray:
    # Invert the pack written by v41keys6_bind. Columns have two
    # adjacent values per lane. One 256-wide split takes eight rounds,
    # with four parallel chains of eight inputs per round.
    bits = packed.view(np.uint16).reshape(64, 2, 8, 2, 10, 4, 8, 8)
    cols = bits.transpose(0, 6, 3, 1, 4, 2, 5, 7).reshape(1024, 20, 8, 4, 8)
    w = (cols.astype(np.uint32) << 16).view(np.float32)
    result = np.zeros((len(hidden), 1024), np.float32)
    for at, row in enumerate(hidden):
        # FP16 times BF16 is exact in FP32 for these captured magnitudes.
        product = w * row.astype(np.float32).reshape(20, 8, 4, 8)
        chains = product.transpose(0, 1, 3, 2, 4).reshape(1024, 20, 4, 64)
        a, b, c, d = np.cumsum(chains, axis=-1, dtype=np.float32)[..., -1].transpose(2, 0, 1)
        result[at] = np.cumsum((a+b)+(c+d), axis=1, dtype=np.float32)[:, -1]
    return result


if __name__ == "__main__":
    card = Card(0)
    op = Kind(card, Path(sys.argv[1]), "attention")
    with np.load(Path(sys.argv[2]) / "input.npz") as data:
        rows, pack = data["hidden"], data["pair"]
    assert rows.shape == (6, 5120)
    oracle = ordered(rows, pack)
    assert np.isfinite(oracle).all() and np.ptp(oracle) > 0
    n = 4092
    hidden = Room(card, np.resize(rows, (n, 5120)))
    weight = Room(card, pack)
    expected = np.resize(oracle, (n, 1024))
    calls = []
    comparison = "--against" in sys.argv
    if comparison:
        previous = Kind(card, Path(sys.argv[sys.argv.index("--against") + 1]), "attention")
        choices = [(previous, "latent_prompt_pair"), (op, "latent_prompt_pair")]
    else:
        choices = [(op, "latent_pair"), (op, "latent_prompt_pair")]
    for kind, door in choices:
        state = Room(card, np.full((n // 6, 26144 // 4), np.nan, np.float32))
        launch = kind.door(door, rows=n, hidden=hidden, matrix=weight, state=state)
        launch()
        card.wait()
        work = state.get()
        actual = np.ascontiguousarray(work[:, :6*1024]).reshape(n, 1024)
        if "--spoil" in sys.argv and len(calls) == 1:
            actual.view(np.uint32)[-1, -1] ^= 1
        same(door, actual, expected)
        assert np.isnan(work[:, 6*1024:]).all(), "overwrote the key or counter"
        calls.append(launch)
        print(door, actual.size, "ordered FP32 results equal")
    if "--times" in sys.argv:
        label = "prior vs new projection" if comparison else "six-row vs prompt tiles"
        pairs(card, "pair only, " + label, calls[0], calls[1], 2)
