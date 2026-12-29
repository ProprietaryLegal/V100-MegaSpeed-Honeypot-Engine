# SPDX-License-Identifier: Apache-2.0
"""Compare a fused residual update and fold to captured outputs and the two original doors."""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "experts/test"))
from product_pairs import pairs  # noqa: E402
from six import Card, Kind, Room, same  # noqa: E402
from streams import span  # noqa: E402


def check(card: Card, state: Kind, data: dict[str, np.ndarray], n: int) -> None:
    keep = []

    def room(values: np.ndarray) -> Room:
        slot = Room(card, np.ascontiguousarray(values))
        keep.append(slot)
        return slot

    def repeat(values: np.ndarray) -> np.ndarray:
        return np.resize(values, (n, *values.shape[1:]))

    transport = np.concatenate((data["post"], data["comb"].reshape(6, 16)), 1)
    result, mix, matrix = room(repeat(data["y"])), room(repeat(transport)), room(span(data))
    wide = [room(repeat(data["residual"])) for _ in range(2)]
    dots = [room(np.full((n, 20, 24), np.nan, np.float32)) for _ in range(2)]
    squares = [room(np.full((n, 20), np.nan, np.float32)) for _ in range(2)]
    update = state.door("flash_read_write", rows=n, wide=wide[0], mix=mix, result=result)
    fold = state.door("flash_read_fold", rows=n, wide=wide[0], matrix=matrix, dots=dots[0], squares=squares[0])

    def separate() -> None:
        update()
        fold()

    separate()
    card.wait()
    expected = repeat(data["mixed"])
    same("original residual", wide[0].get(), expected)
    fused = state.door("flash_read_update", rows=n, wide=wide[1], mix=mix, result=result,
                       matrix=matrix, dots=dots[1], squares=squares[1])
    fused()
    card.wait()
    same("fused residual", wide[1].get(), expected)
    for name, outputs in (("dots", dots), ("squares", squares)):
        values = outputs[1].get()
        if "--spoil" in sys.argv and name == "squares":
            values.view(np.uint32)[-1, -1] ^= 1
        ref = outputs[0].get()
        assert np.isfinite(ref).all()
        same(name, values, ref)
    print(n, "residual and all 500 FP32 partials per row exact")
    if "--times" in sys.argv and n == 1023:
        pairs(card, "write plus fold", separate, fused, 4)
        same("after timing", wide[1].get(), wide[0].get())
    for slot in keep:
        slot.free()


if __name__ == "__main__":
    card = Card(0)
    state = Kind(card, Path(sys.argv[1]), "state")
    files = sorted(Path(sys.argv[2]).glob("half*.npz"))
    assert files, "no captured half layers"
    for path in files:
        print(path.stem)
        with np.load(path) as capture:
            for n in (2, 8, 129, 1023):
                check(card, state, dict(capture), n)
