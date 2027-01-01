# SPDX-License-Identifier: Apache-2.0
"""retention.py LIB PANEL ROUTES [--spoil]

Use layer 15 of the public V-4 routes. Fill all slots to isolate keeper
work from transfers. Check 384 scores twice including a partial chunk.
Time only on V100. --spoil replaces one returned score with a different
one from the same run and must fail.
"""
from pathlib import Path
from statistics import median
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mapped import Card, Host, Kind, Room, equal, records


def main() -> None:
    lib, panel, routes, *options = sys.argv[1:]
    assert options in ([], ["--spoil"])
    header, *docs = (Path(routes) / "routes.docs").read_text().splitlines()
    clips = [slice(int(a), int(b)) for a, b, split, _ in map(str.split, docs)
             if split == "judge" and int(b) - int(a) == 4000]
    assert len(clips) == 8
    ids = np.memmap(Path(routes) / "routes.ids", "<u2", "r", shape=(40, int(header.split()[0]), 6))
    real = np.concatenate([ids[15, clip] for clip in clips]).astype(np.int32)
    assert real.shape == (32000, 6)
    card = Card(0)
    experts = Kind(card, Path(lib), "experts")
    print(card.name, "layer 15, 384 slots, full directory", flush=True)
    host = Host(card, Path(panel))
    cache = Room(card, records(host, np.arange(384)))
    directory = np.arange(384, dtype=np.int32)
    places = Room(card, directory)
    history = Room(card, np.zeros(384, dtype=np.uint32))
    status = Room(card, np.zeros(1, dtype=np.uint32))
    moves = Room(card, np.zeros((385, 4), dtype=np.uint32))
    picks = Room(card, real)
    for n in (6, 877, 4000, 31999, 32000):
        run = experts.door("keep", rows=n, ids=picks, status=status, slots=384,
                           cache=cache, moves=moves, history=history, places=places, **host.fields)
        scores = np.zeros(384, dtype=np.int64)
        history.put(scores.astype(np.uint32))
        for lap in (1, 2):
            run()
            card.wait()
            assert not status.get()[0]
            for row in real[:n]:
                scores = (scores * 1021) // 1024
                scores[row] += 65536
            got = history.get()
            if options and n == 877 and lap == 2:
                got[0] = got[np.flatnonzero(got != got[0])[0]]
            equal(f"{n} rows pass {lap}", got, scores.astype(np.uint32))
            equal("directory", places.get(), directory)
            assert not moves.get().flat[0]
        if "V100" in card.name:
            times = [card.microseconds(run, 12) for _ in range(5)]
            assert not status.get()[0]
            print(n, "us", np.round(times, 3), "median", round(median(times), 3), flush=True)
        else:
            print(n, "scores and slots equal both passes", flush=True)


if __name__ == "__main__":
    main()
