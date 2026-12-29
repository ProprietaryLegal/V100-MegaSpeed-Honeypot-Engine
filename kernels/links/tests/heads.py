# SPDX-License-Identifier: Apache-2.0
"""A long history, split exactly as Muse does. Compare all heads to TP1."""
from pathlib import Path
import sys

import numpy as np

from features import Card, Kind, same
from beside import HALF, WORD, NORM_EPS, SCORE_SCALE, Rooms, angles, halves


def check(folder: Path, old: bool) -> None:
    card = Card(0)
    attention = Kind(card, folder, "attention")
    linked = None if old else Kind(card, folder, "links")
    for window in (True, False):
        for rows, before in ((1, 3000), (8, 5113), (3, 2048), (7, 20)):
            length = before + rows
            pages = (length + 15) // 16
            slots = pages * 16
            q, gate = halves(1, rows, 32, 128), halves(2, rows, 32, 128)
            k, v = halves(3, rows, 2, 128), halves(4, rows, 2, 128)
            keys, values = halves(5, slots, 2, 128), halves(6, slots, 2, 128)

            def run(heads: int, first: int, grouped: bool) -> np.ndarray:
                with Rooms(card) as room:
                    def take(data: np.ndarray, count: int, start: int):
                        return room(np.ascontiguousarray(data[:, start:start+count]))
                    kv = 2 if heads == 32 else 1
                    output = room.empty(HALF, rows, heads, 128)
                    positions = np.arange(before, length, dtype=WORD)
                    fields = dict(rows=rows, heads=heads, slots=slots, pages=pages, eps=NORM_EPS, scale=SCORE_SCALE,
                                  length=room(np.array([length], WORD)), places=room(positions),
                                  table=room(np.arange(pages, dtype=WORD)),
                                  family=room(np.array([(2 << i) - 1 + (i << 8) for i in range(rows)], WORD)),
                                  gate=take(gate, heads, first), q=take(q, heads, first),
                                  k=take(k, kv, first//16), v=take(v, kv, first//16),
                                  keys=take(keys, kv, first//16), values=take(values, kv, first//16),
                                  sums=room.empty(np.float32, rows, 85760), output=output)
                    if window:
                        fields.update(reach=length, positions=room(positions), angles=room(angles(length)))
                    if heads == 32 or old:
                        attention.door("round_window" if window else "round_all", kv_heads=kv, **fields)()
                    else:
                        assert linked
                        if not window:
                            fields.update(reach=0, positions=None, angles=None)
                        starts = room(np.array([0, rows], WORD)) if grouped else None
                        whose = room(np.array([0], WORD)) if grouped else None
                        # It may ask for the first codes of what comes next, whatever that is.
                        soon = dict(soon_width=1024, soon_codes=room(np.zeros(6656 * 512, np.uint8)), soon_scales=room(np.zeros(6656 * 64, np.uint8))) if rows > 1 else {}
                        linked.door("attend", **fields, chats=1, tables=1, starts=starts, whose=whose,
                                    **{name: soon.get(name, 0 if name == "soon_width" else None) for name in ("soon_width", "soon_codes", "soon_scales")})()
                    card.wait()
                    return output.get()

            expected = run(32, 0, False)
            assert np.isfinite(expected).all() and expected.any()
            for heads in (16, 8):
                for grouped in (False, True):
                    result = np.concatenate([run(heads, i, grouped) for i in range(0, 32, heads)], axis=1)
                    same(f"heads {heads} window {window} before {before} grouped {grouped}", result, expected)
    print("TP2 and TP4 head slices agree bit for bit with TP1, window and full, alone and grouped")


if __name__ == "__main__":
    check(Path(sys.argv[1]), "--old" in sys.argv)
