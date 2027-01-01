# SPDX-License-Identifier: Apache-2.0
"""qwen_layers_one_cmp.py LIBS [--times] BASE DATA: compare two one-card builds (LIBS vs BASE) bit-for-bit (3090) and by turns (V100)."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

KERNELS = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(KERNELS / p) for p in ("test", "links/tests", "experts/test", "round/test")]
import qwen_layers_one as q1  # noqa: E402
import qwen_moe as moe4  # noqa: E402
from card import Card  # noqa: E402
from qwen_letters import FLOAT, HALF, HIDDEN, MOST, STREAMS, same  # noqa: E402


def resolve_base(libs: Path, base: str) -> Path:
    p = Path(base)
    return p if p.exists() else libs.parents[1] / base / libs.name


def run_cmp(libs_new: Path, libs_old: Path, data: Path, do_times: bool) -> None:
    card = Card(0)
    print(f"{card.name}: new={libs_new} vs old={libs_old}", flush=True)
    new_l = q1.Libs(card, libs_new)
    old_l = q1.Libs(card, libs_old)
    pack = moe4.Pack(data / "tp1/rank0.hpk")
    capture = data / "capture-129"
    text = np.fromfile(capture / "multiply_half_rows.input.in", HALF).reshape(-1, HIDDEN)
    wide = np.fromfile(capture / "state_inject.wide.in", FLOAT).reshape(-1, STREAMS, HIDDEN)
    gains = np.fromfile(capture / "state_inject.gains.in", FLOAT).reshape(-1, STREAMS)
    weights = q1.WeightsOne(card, pack, q1.TIME_LAYERS, router=1)
    start = {"before": np.zeros((q1.SLOTS, q1.HEADS, q1.WIDE, q1.WIDE), FLOAT),
             "tail": np.zeros((q1.SLOTS, q1.PAST, q1.MIXED), HALF)}

    for chats, n in ((1, 1), (1, 4), (1, 8), (2, 4), (4, 4)):
        rows = chats * n
        chat_list = [(c, n) for c in range(chats)]
        seed_args = (*(np.concatenate([v[:MOST]] * q1.COMPANIES) for v in (text, wide, gains)),
                     np.tile(np.array([min(n, 5), 0, 0, 0], np.uint32), (q1.SLOTS, 1)))
        worlds = []
        graphs = []
        for lib in (old_l, new_l):
            w = q1.WorldOne(card, weights, start)
            w.begin(*seed_args)
            calls = [w.call(lib, kind, i, chat_list, 0) for i in q1.TIME_LAYERS for kind in ("state", "experts")]
            taken, steps = lib.join(calls)
            assert taken.launches == len(calls) and taken.cards == 1
            whole = np.zeros((256, 48), np.uint32)
            whole[: len(steps)] = steps
            w.list.put(whole)
            door = lib.kinds["round"].door("qwen_layers_one", steps=taken.steps, second=taken.heads,
                                           rows=taken.rows, list=w.list, counts=w.counts)
            worlds.append(w)
            graphs.append(moe4.record(card, [door]) if do_times else door)

        if not do_times:
            for d in graphs:
                d()
            card.wait()
            for w in worlds:
                assert not w.state.get().any(), f"fault in {chats}x{n}"
            for name, a in worlds[0].rooms().items():
                if name not in ("hidden", "wide", "gains", "taps") and not name.startswith(("before ", "tail ", "tapes ")):
                    continue
                b = worlds[1].rooms()[name]
                assert same(a.get(), b.get()), f"{chats}x{n}: {name} differs bit-for-bit vs baseline"
            print(f"{chats}x{n} ({rows:2d}r): bit-exact match across all {len(q1.TIME_LAYERS)} layers", flush=True)
        else:
            laps = []
            for lap in range(17):
                row = [0.0, 0.0]
                for i in ((0, 1) if lap % 2 == 0 else (1, 0)):
                    card.wait()
                    time.sleep(0.008)
                    row[i] = card.microseconds(graphs[i], 1) / len(q1.TIME_LAYERS)
                laps.append(row)
            laps = np.array(laps[1:])
            diff = laps[:, 1] - laps[:, 0]
            wins = int((diff < 0).sum())
            print(f"{chats}x{n} ({rows:2d}r): old={np.median(laps[:,0]):7.2f} us/L  new={np.median(laps[:,1]):7.2f} us/L  "
                  f"diff={np.median(diff):+7.2f} (laps {diff.min():+.2f}..{diff.max():+.2f}, {wins}/16)", flush=True)
            for w in worlds:
                assert not w.state.get().any(), f"fault in {chats}x{n}"
        for w in worlds:
            w.free()
    for of in weights.of.values():
        for rm in of.values():
            rm.free()
    if not do_times:
        print("PASS")


if __name__ == "__main__":
    do_times = "--times" in sys.argv[1:]
    args = [a for a in sys.argv[1:] if a != "--times"]
    libs_new = Path(args[0])
    if len(args) == 3:
        libs_old, data = resolve_base(libs_new, args[1]), Path(args[2])
    else:
        libs_old, data = resolve_base(libs_new, "s2b"), Path(args[1])
    run_cmp(libs_new, libs_old, data, do_times)
