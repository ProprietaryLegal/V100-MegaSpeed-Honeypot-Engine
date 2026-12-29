# SPDX-License-Identifier: Apache-2.0
"""Compare long Delta rows, convolution history and all recurrent-state bits."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "links"))
from qwen_check import columns, read_weights
from doors import Card, Kind, Room, compare


def check(lib: Path, root: Path, count: int, spoil: bool) -> None:
    card = Card(0)
    state = Kind(card, lib, "state")
    cap = root / "capture-129"
    meta = json.loads((cap / "state_delta.json").read_bytes())
    weights = read_weights(root / "cut/rank0.hpk", meta)
    rows = np.fromfile(cap / "state_delta.projected.in", np.float16).reshape(-1, 12352)
    before = np.fromfile(cap / "state_delta.before.in", np.float32)
    past = np.fromfile(cap / "state_delta.past.in", np.float16).reshape(3, 8192)
    ref = np.fromfile(cap / "state_delta.output.out", np.float16).reshape(-1, 4096)
    if spoil:
        weights["norm"].fill(0)
    for n in (512, 513, 900, 986, 987, 1023, 4096, 1024, 2048, 1025):
        for rank in range(count):
            ids = columns(False, rank, count)
            data = weights | dict(projected=rows[np.arange(n) % len(rows)][:, ids],
                                  past=past[:, ids[:8192 // count]], before=np.split(before, count)[rank],
                                  history=np.empty((3, 8192 // count), np.float16),
                                  matrices=np.empty(len(before) // count, np.float32),
                                  output=np.empty((n, 4096 // count), np.float16),
                                  scratch=np.empty((n, 8192 // count), np.float32))
            for k in ("decay", "bias"):
                data[k] = np.split(data[k], count)[rank]
            rooms = {k: Room(card, np.ascontiguousarray(v)) for k, v in data.items()}
            def door(name: str):
                return state.door(name, rows=n, keep=1, cards=count, rank=rank, **rooms)
            original = door("delta_part")
            original()
            card.wait()
            want = {k: rooms[k].get() for k in meta["results"]}
            expected = np.split(ref, count, axis=1)[rank]
            compare("delta", {"output": want["output"][:129].ravel()}, {"output": expected.ravel()}, 129)
            for k, old in want.items():
                rooms[k].put(np.full_like(old, np.nan))
            proposed = door("qwen_turn_delta" if n < 1024 else "qwen_long_delta")
            proposed()
            card.wait()
            for k, old in want.items():
                np.testing.assert_array_equal(rooms[k].get().view(np.uint8), old.view(np.uint8), err_msg=k)
            if count == 4 and n >= 1024:
                for k, old in want.items():
                    rooms[k].put(np.full_like(old, np.nan))
                door("qwen_block_delta")()
                card.wait()
                got = rooms["output"].get()
                compare("block", {"output": got[:129].ravel()}, {"output": expected.ravel()}, 129)
                np.testing.assert_array_equal(rooms["history"].get().view(np.uint16), want["history"].view(np.uint16))
                assert np.isfinite(got).all() and np.isfinite(rooms["matrices"].get()).all()
            if not rank:
                times = {True: [], False: []}
                for new in (False, True, True, False, False, True):
                    times[new].append(card.microseconds(proposed if new else original, 10))
                print(n, "Delta us full", times[False], "candidate", times[True], flush=True)
            for buf in rooms.values():
                buf.get()
                buf.free()
        print(count, "ranks", n, "rows checked", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lib", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("count", type=int, choices=(2, 4))
    parser.add_argument("--spoil", action="store_true")
    check(**vars(parser.parse_args()))
