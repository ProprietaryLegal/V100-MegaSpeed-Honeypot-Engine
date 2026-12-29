# SPDX-License-Identifier: Apache-2.0
"""Check every long question and its 1/64 weight against the installed latent_ask.

latent_prompt_ask_test.py LIBS ASK6_SO DATA [--times] [--spoil]
The timing baseline is the six-row program tiled in one grid.
"""
import ctypes as C
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "experts/test"))
from six import Card, Kind, Room, good, laps, pointers, same  # noqa: E402


def main():
    card = Card(0)
    attn = Kind(card, Path(sys.argv[1]), "attention")
    served = C.CDLL(sys.argv[2]).ask6
    data = np.load(Path(sys.argv[3]) / "input.npz")
    for rank in range(4):
        blocks = []

        def put(a):
            room = Room(card, a)
            blocks.append(room)
            return room

        small = {s: put(data[s]) for s in ("low", "angles", "hidden")}
        w = put(data["index_query"][rank])
        p = put(data["index_project"][rank])
        q, h = put(np.empty((6, 8, 128), np.float16)), put(np.empty((6, 8), np.float16))
        good(served(pointers(small["low"], w, small["angles"], small["hidden"], p, q, h), card.queue))
        card.wait()
        target = q.get(), h.get()
        assert all(np.isfinite(v).all() and np.ptp(v) > 0 for v in target)
        for rows in (7, 127, 128, 129, 1023, 4092):
            args = {s: put(np.resize(data[s], (rows, data[s].shape[1]))) for s in small}
            args.update(rows=rows, matrix=w, project=p)
            out, gains = [put(np.full((rows, *v.shape[1:]), 7, np.float16)) for v in target]
            run = attn.door("latent_prompt_ask", query=out, weights=gains, **args)
            run()
            card.wait()
            for name, buf, expected in zip(("query", "weight"), (out, gains), target, strict=True):
                got = buf.get()
                if "--spoil" in sys.argv:
                    got.view(np.uint16).flat[-1] ^= 1
                same(f"{rank} x {rows} {name}", got, np.resize(expected, got.shape))
            out.put(np.full(out.shape, 7, np.float16))
            gains.put(np.full(gains.shape, 7, np.float16))
            attn.door("latent_prompt_queries", rows=rows, low=args["low"], matrix=w,
                      angles=args["angles"], query=out)()
            attn.door("latent_prompt_weights", rows=rows, hidden=args["hidden"], project=p, weights=gains)()
            card.wait()
            for name, buf, expected in zip(("P query", "X weight"), (out, gains), target, strict=True):
                same(f"{rank} x {rows} {name}", buf.get(), np.resize(expected, buf.shape))
            if "--times" in sys.argv and rank == 0:
                assert "V100" in card.name
                step = attn.door("latent_ask", query=out, weights=gains, **args)
                laps(card, f"tiled latent_ask vs prompt {rows}", step, run, 4)
        print(rank, "latent_ask bytes equal from 7 to 4092")
        for b in blocks:
            b.free()


if __name__ == "__main__":
    main()
