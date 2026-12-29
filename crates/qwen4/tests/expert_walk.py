# SPDX-License-Identifier: Apache-2.0
"""Compare separate graph launches and two versions of the expert walk."""
import argparse
import ctypes as C
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "kernels/round"))
from qwen_check import Card, KINDS, Kind, Launch, Replay, Room, Taken


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "experts", "before", "after"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--time", action="store_true")
    parser.add_argument("--spoiled", action="store_true")
    args = parser.parse_args()
    card = Card(0)
    directory = args.root / "capture"
    image = args.root / "cut/rank0.hpk"
    solo = Kind(card, args.experts, "experts")
    walks = [Kind(card, folder, "round") for folder in (args.before, args.after)]
    rooms: dict[str, Room] = {}
    calls = {}
    for op, name in (("direct", "route"), ("skinny", "skinny"), ("shared", "shared")):
        src = directory / ("experts_" + name)
        info = json.loads(src.with_suffix(".json").read_text())
        for key, (at, size) in info["weights"].items():
            rooms[key] = Room(card, np.memmap(image, np.uint8, "r", at, (size,)))
        for key, (mode, size) in info["buffers"].items():
            if key in rooms:
                assert rooms[key].bytes >= size
                continue
            data = np.fromfile(src.with_suffix(f".{key}.in"), np.uint8) if mode == "in" else np.full(size, 255, np.uint8)
            assert len(data) == size
            rooms[key] = Room(card, data)
        fields = {k: rooms[k] for k in (*info["weights"], *info["buffers"])}
        calls[op] = dict(fields, width=512) if op == "skinny" else fields

    outcomes = ("ids", "weights", "partial", "routed", "result")
    hidden = rooms["hidden"].get().reshape(8, -1)
    single = Replay(card, [solo.door(op, rows=1, **values) for op, values in calls.items()])
    alone: dict[str, list[np.ndarray]] = {key: [] for key in outcomes}
    for row in range(8):
        rooms["hidden"].put(np.roll(hidden, -row, axis=0))
        single()
        card.wait()
        for k in outcomes:
            alone[k].append(rooms[k].get().reshape(8, -1)[0].copy())
    single.close()
    rooms["hidden"].put(hidden)
    first: dict[str, np.ndarray] = {}
    for rows in range(1, 9):
        routines = []
        forms = []
        for op, values in calls.items():
            routines.append(solo.door(op, rows=rows, **values))
            fields = {k: v.at if isinstance(v, Room) else v for k, v in values.items()}
            forms.append(solo.forms["experts_" + op](rows=rows, **fields))
        launches = (Launch * 3)(*(Launch(KINDS.index("experts_" + k) + 1, C.addressof(f))
                                  for k, f in zip(calls, forms, strict=True)))
        runs = [Replay(card, routines)]
        work = []
        for lib in walks:
            build = lib.lib.round_qwen_list
            build.restype = Taken
            data = np.zeros((12, 192), np.uint8)
            shape = build(launches, len(forms), C.c_void_p(data.ctypes.data), len(data))
            assert shape.launches == len(forms) and 1 <= shape.steps <= len(data)
            listing = Room(card, data[:shape.steps])
            counts = Room(card, np.zeros(256, np.uint32))
            work.extend([listing, counts])
            run = lib.door("qwen", steps=shape.steps, list=listing, counts=counts)
            runs.append(Replay(card, [run]))
        runs[0]()
        card.wait()
        expected = {k: rooms[k].get() for k in outcomes}
        if args.spoiled:
            expected["result"][0] ^= 1
        for run in runs[1:]:
            for key, value in expected.items():
                rooms[key].put(np.bitwise_not(value))
            run()
            card.wait()
            for k, want in expected.items():
                n = len(want) // 8
                got = rooms[k].get()
                np.testing.assert_array_equal(got[:rows*n], want[:rows*n], err_msg=f"{k} at width {rows}")
                np.testing.assert_array_equal(got[:n], first.setdefault(k, got[:n]), err_msg=f"{k} with neighbours")
                np.testing.assert_array_equal(got.reshape(8, -1)[:rows], alone[k][:rows], err_msg=f"{k} versus one row")
            for counters in work[1::2]:
                assert not counters.get().any()
        if args.spoiled:
            raise RuntimeError("missed the changed output byte")
        if args.time:
            print(rows, "separate/old/new us", [[round(card.microseconds(f, 64), 2) for f in runs]
                                               for _ in range(3)], flush=True)
        if rows == 8:
            # Eight copies of a real row put all eight slots in each of
            # its experts, exercising both halves of the output tile.
            rooms["hidden"].put(np.repeat(hidden[0:1], 8, axis=0))
            for run in runs:
                for k in outcomes:
                    rooms[k].put(np.repeat(np.bitwise_not(alone[k][0])[None], 8, axis=0))
                run()
                card.wait()
                for k in outcomes:
                    want = np.repeat(alone[k][0][None], 8, axis=0)
                    np.testing.assert_array_equal(rooms[k].get().reshape(8, -1), want, err_msg=f"{k} with duplicate rows")
            rooms["hidden"].put(hidden)
        for run in runs:
            run.close()
        for room in work:
            room.free()
    for room in rooms.values():
        room.free()
    print("all eight expert walks agree with direct dispatch, all rows alone and eight duplicates", flush=True)


if __name__ == "__main__":
    main()
