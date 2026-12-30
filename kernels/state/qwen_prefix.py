# SPDX-License-Identifier: Apache-2.0
"""A later word cannot change any earlier output of the four-card Delta step.

Run qwen_prefix.py FILE LIB with the recording from qwen_block_check.py.
The recurrence uses only the incoming state and words through the current
row. This must hold down to the last bit since another chat can share the
corresponding keys and values.
"""
from pathlib import Path
import sys

import numpy as np

from qwen_block_corners import Card, Kind, V, cut, run


def check(file: Path, lib: Path) -> None:
    with np.load(file) as archive:
        data = {key: archive[key] for key in ("projected", "conv", "norm", "matrices", "bias", "decay")}
    card = Card(0)
    api = Kind(card, lib, "state")
    compared = 0
    for rank in range(4):
        for rows, at in ((256, 25), (257, 31), (287, 270), (1039, 1038)):
            p = cut(data, rank, rows)
            if at < 32:
                p["past"].fill(0)
                p["before"].fill(0)
            first = run(card, api, p, rank)
            # Change just one future value row. The second run must see
            # the change, even in a short final block.
            p["projected"][at, V] *= 32
            second = run(card, api, p, rank)
            for key, bits in (("raw", np.uint32), ("output", np.uint16)):
                a, b = first[key].view(bits), second[key].view(bits)
                assert np.isfinite(first[key]).all() and np.isfinite(second[key]).all()
                assert np.any(a[at] != b[at]), (rank, rows, at, key, "change had no effect")
                changed = np.flatnonzero(np.any(a[:at] != b[:at], axis=(1, 2)))
                if changed.size:
                    raise AssertionError(f"rank {rank}, {rows} rows, changing row {at} changed {key} from row {changed[0]}")
                compared += a[:at].size
    print(f"{compared} earlier values unchanged on all four shards")


if __name__ == "__main__":
    check(Path(sys.argv[1]), Path(sys.argv[2]))
