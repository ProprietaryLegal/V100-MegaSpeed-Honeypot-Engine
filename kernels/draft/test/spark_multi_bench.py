# SPDX-License-Identifier: Apache-2.0
"""spark_multi_bench.py LIB_DIR [--times]

Checks and V100 alternating-lap CUDA-graph timer for Round 6 Step 2a:
  `draft_spark_chain_head_multi` + `draft_spark_scan_many` (10, 15, 20 rows for 2, 3, 4 chats)
  vs `C x (draft_spark_flat_head + draft_spark_scan)`.
Verifies 0 bytes other across random mixes of 2..4 chats (low pos 0..200, high pos ~1M, greedy & sampled)
and chat-position invariance (a chat's bytes are identical alone or at any slot in a multi-chat round).
"""
from __future__ import annotations

import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "kernels" / "test"))
from card import Card, Kind, Room  # noqa: E402
from compare import assert_same_bytes, time_pair  # noqa: E402

HIDDEN = 5120
QUARTER = 32320
TILES = 1010
PAIRS = 80
BLOCK_BYTES = 1344


def make_panel(card: Card, lib: Kind, rng: np.random.Generator) -> Room:
    raw = (rng.standard_normal((HIDDEN, QUARTER)) * 0.03).astype(np.float16)
    words_r = Room(card, raw)
    room_r = Room(card, np.zeros((QUARTER, HIDDEN), np.float16))
    panel_r = Room(card, np.zeros((TILES, PAIRS, BLOCK_BYTES), np.uint8))
    miss_r = Room(card, np.zeros(QUARTER, np.float32))
    lib.door("spark_panel", matrix=words_r, room=room_r, panel=panel_r, miss=miss_r)()
    card.wait()
    words_r.free()
    room_r.free()
    miss_r.free()
    return panel_r


def check_and_time(card: Card, lib: Kind, panel_r: Room, rng: np.random.Generator, do_times: bool) -> None:
    rooms: list[Room] = []
    mk = lambda arr: (rooms.append(Room(card, arr)), rooms[-1])[1]  # noqa: E731
    try:
        norm_r = mk(rng.uniform(0.5, 1.5, size=(HIDDEN,)).astype(np.float32))
        proj_r = mk((rng.standard_normal((HIDDEN,)) * 0.1).astype(np.float32))
        # Four distinct chats: low pos (7), mid pos (12345), near-end (1048500), sampled vs greedy.
        chat_inps = [(rng.standard_normal((5, HIDDEN)) * 0.5).astype(np.float32) for _ in range(4)]
        chat_metas = [
            np.array([1, 7, 0, 0, 11, 0, 0, 5], np.int32),
            np.array([1, 1048500, 0, 0, 22, 0, 0, 5], np.int32),
            np.array([1, 12345, 0, 0, 33, 0, 0, 5], np.int32),
            np.array([1, 180, 0, 0, 44, 0, 0, 5], np.int32),
        ]
        chat_dices = [
            np.array([0x1111, 0x2222, np.float32(0.0).view(np.int32), np.float32(-1.0).view(np.int32)], np.int32),
            np.array([0x3333, 0x4444, np.float32(0.7).view(np.int32), np.float32(-1.0).view(np.int32)], np.int32),
            np.array([0x5555, 0x6666, np.float32(0.0).view(np.int32), np.float32(-1.0).view(np.int32)], np.int32),
            np.array([0x7777, 0x8888, np.float32(1.2).view(np.int32), np.float32(-1.0).view(np.int32)], np.int32),
        ]
        chat_anchors = [np.array([100 + c * 777, 128799, 128799, 128799, 128799], np.int32) for c in range(4)]

        # Reference: each chat run alone through spark_flat_head + spark_scan.
        for barred in (-1, 32304, 0):
            solo = []
            for c in range(4):
                inp_r = mk(chat_inps[c])
                m_r, d_r, a_r = mk(chat_metas[c]), mk(chat_dices[c]), mk(chat_anchors[c])
                w_r = mk(np.zeros((640, 8, 8), np.float16))
                p_r = mk(np.full(5, 99, np.uint64))
                t_r = mk(np.full(10, 7.0, np.float32))
                ct_r = mk(np.full(16, 55, np.int32))
                out_r = mk(np.full((5, QUARTER), 77, np.float16))
                lib.door("spark_flat_head", rows=5, wide=None, pre=None, input=inp_r, meta=m_r, dice=d_r,
                         anchor=a_r, norm=norm_r, projection=proj_r, output=None, woven=w_r,
                         positions=p_r, trust=t_r, control=ct_r)()
                lib.door("spark_scan", rows=5, barred=barred, input=w_r, panel=panel_r, output=out_r)()
                card.wait()
                solo.append((p_r.get(), t_r.get(), ct_r.get(), out_r.get()))

            # Compare 2, 3, and 4 chats (including permuted order to verify slot invariance).
            for order in ((0, 1), (1, 0), (0, 1, 2), (2, 0, 1), (0, 1, 2, 3), (3, 1, 0, 2)):
                nc = len(order)
                rows = nc * 5
                bands = (rows + 7) // 8
                inp_all = mk(np.concatenate([chat_inps[i] for i in order], axis=0))
                ms = [mk(chat_metas[i]) for i in order]
                ds = [mk(chat_dices[i]) for i in order]
                ans = [mk(chat_anchors[i]) for i in order]
                ps = [mk(np.full(5, 88, np.uint64)) for _ in range(nc)]
                ts = [mk(np.full(10, 3.0, np.float32)) for _ in range(nc)]
                cts = [mk(np.full(16, 44, np.int32)) for _ in range(nc)]
                wov = mk(np.zeros((bands, 640, 8, 8), np.float16))
                out_all = mk(np.full((rows, QUARTER), 66, np.float16))
                lib.door(
                    "spark_chain_head_multi",
                    chats=nc, input=inp_all, norm=norm_r, projection=proj_r,
                    meta0=ms[0], meta1=ms[1], meta2=ms[2] if nc > 2 else None, meta3=ms[3] if nc > 3 else None,
                    dice0=ds[0], dice1=ds[1], dice2=ds[2] if nc > 2 else None, dice3=ds[3] if nc > 3 else None,
                    anchor0=ans[0], anchor1=ans[1], anchor2=ans[2] if nc > 2 else None, anchor3=ans[3] if nc > 3 else None,
                    woven=wov,
                    positions0=ps[0], positions1=ps[1], positions2=ps[2] if nc > 2 else None, positions3=ps[3] if nc > 3 else None,
                    trust0=ts[0], trust1=ts[1], trust2=ts[2] if nc > 2 else None, trust3=ts[3] if nc > 3 else None,
                    control0=cts[0], control1=cts[1], control2=cts[2] if nc > 2 else None, control3=cts[3] if nc > 3 else None,
                )()
                lib.door("spark_scan_many", rows=rows, barred=barred, input=wov, panel=panel_r, output=out_all)()
                card.wait()
                got_out = out_all.get()
                for slot, orig in enumerate(order):
                    wp, wt, wct, wout = solo[orig]
                    tag = f"barred={barred} order={order} slot={slot}(chat={orig})"
                    assert_same_bytes(f"{tag} positions", ps[slot].get(), wp)
                    assert_same_bytes(f"{tag} trust", ts[slot].get(), wt)
                    assert_same_bytes(f"{tag} control", cts[slot].get(), wct)
                    assert_same_bytes(f"{tag} logits", got_out[slot * 5 : (slot + 1) * 5], wout)

        print("PASS  2a spark_chain_head_multi + spark_scan_many: 0 bytes other vs solo (2/3/4 chats, permuted, barred=-1/0/32304)", flush=True)

        if do_times:
            ms = [mk(chat_metas[c]) for c in range(4)]
            ds = [mk(chat_dices[c]) for c in range(4)]
            ans = [mk(chat_anchors[c]) for c in range(4)]
            inps = [mk(chat_inps[c]) for c in range(4)]
            ps = [mk(np.zeros(5, np.uint64)) for _ in range(4)]
            ts = [mk(np.zeros(10, np.float32)) for _ in range(4)]
            cts = [mk(np.zeros(16, np.int32)) for _ in range(4)]
            wov1 = [mk(np.zeros((640, 8, 8), np.float16)) for _ in range(4)]
            out1 = [mk(np.zeros((5, QUARTER), np.float16)) for _ in range(4)]
            for nc in (2, 3, 4):
                rows = nc * 5
                bands = (rows + 7) // 8
                inp_all = mk(np.concatenate(chat_inps[:nc], axis=0))
                wov_all = mk(np.zeros((bands, 640, 8, 8), np.float16))
                out_all = mk(np.zeros((rows, QUARTER), np.float16))
                old_c: list[Callable[[], None]] = []
                for c in range(nc):
                    old_c.append(lib.door("spark_flat_head", rows=5, wide=None, pre=None, input=inps[c], meta=ms[c], dice=ds[c],
                                          anchor=ans[c], norm=norm_r, projection=proj_r, output=None, woven=wov1[c],
                                          positions=ps[c], trust=ts[c], control=cts[c]))
                    old_c.append(lib.door("spark_scan", rows=5, barred=32304, input=wov1[c], panel=panel_r, output=out1[c]))
                new_c: list[Callable[[], None]] = [
                    lib.door(
                        "spark_chain_head_multi",
                        chats=nc, input=inp_all, norm=norm_r, projection=proj_r,
                        meta0=ms[0], meta1=ms[1], meta2=ms[2] if nc > 2 else None, meta3=ms[3] if nc > 3 else None,
                        dice0=ds[0], dice1=ds[1], dice2=ds[2] if nc > 2 else None, dice3=ds[3] if nc > 3 else None,
                        anchor0=ans[0], anchor1=ans[1], anchor2=ans[2] if nc > 2 else None, anchor3=ans[3] if nc > 3 else None,
                        woven=wov_all,
                        positions0=ps[0], positions1=ps[1], positions2=ps[2] if nc > 2 else None, positions3=ps[3] if nc > 3 else None,
                        trust0=ts[0], trust1=ts[1], trust2=ts[2] if nc > 2 else None, trust3=ts[3] if nc > 3 else None,
                        control0=cts[0], control1=cts[1], control2=cts[2] if nc > 2 else None, control3=cts[3] if nc > 3 else None,
                    ),
                    lib.door("spark_scan_many", rows=rows, barred=32304, input=wov_all, panel=panel_r, output=out_all),
                ]
                time_pair(card, f"2a {nc} chats ({rows}r) Cx(flat_head+scan) -> chain_head_multi+scan_many", old_c, new_c, 1, reps=20, laps=12)
    finally:
        for r in rooms:
            r.free()


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("usage: spark_multi_bench.py LIB_DIR [--times]")
    lib_dir = Path(sys.argv[1]).resolve()
    do_times = "--times" in sys.argv[2:]
    card = Card(0)
    print(f"GPU: {card.name} | lib={lib_dir}", flush=True)
    lib = Kind(card, lib_dir, "draft")
    rng = np.random.default_rng(2060)
    panel_r = make_panel(card, lib, rng)
    try:
        check_and_time(card, lib, panel_r, rng, do_times)
    finally:
        panel_r.free()
    print("ALL HELD", flush=True)


if __name__ == "__main__":
    main()
