# SPDX-License-Identifier: Apache-2.0
"""seed_stamp_multi_bench.py LIB_DIR [--times]

Checks and V100 alternating-lap CUDA-graph timer for Round 6/7 Step 2f-3:
  `state_seed_stamp_many` (2..=4 chats, 5 guesses each) vs `C x state_seed_stamp`.
Verifies 0 bytes other on wide, pre, mix, kept, positions, angles, and clear across permuted mixes
of 2/3/4 chats (low pos 7, pos 180, mid pos 12345, near-1M pos 1048570).
"""
from __future__ import annotations

import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "kernels" / "test"))
from card import Card, Kind, Room  # noqa: E402
from compare import assert_same_bytes, time_pair  # noqa: E402

H = 5120
VOCAB = 129280


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("usage: seed_stamp_multi_bench.py LIB_DIR [--times]")
    lib_dir = Path(sys.argv[1]).resolve()
    do_times = "--times" in sys.argv[2:]
    card = Card(0)
    print(f"GPU: {card.name} | lib={lib_dir}", flush=True)
    lib = Kind(card, lib_dir, "state")
    rng = np.random.default_rng(202701018)

    rooms: list[Room] = []
    mk = lambda arr: (rooms.append(Room(card, arr)), rooms[-1])[1]  # noqa: E731

    try:
        # Allocate minimal valid BF16 embedding table [129280, 5120, 2]
        table_np = rng.integers(0, 256, size=(VOCAB, H, 2), dtype=np.uint8)
        # Keep finite BF16 high byte (exponent != 0xff)
        table_np[:, :, 1] = np.where((table_np[:, :, 1] & 0x7F) == 0x7F, table_np[:, :, 1] ^ 1, table_np[:, :, 1])
        table_r = mk(table_np)

        ids_list = [np.array([10 + c * 1000, 128799, 128799, 128799, 128799], np.int32) for c in range(4)]
        metas = [
            np.array([1, 7, 0, 0, 1, 0, 0, 5], np.int32),
            np.array([1, 1048570, 0, 0, 2, 0, 1, 5], np.int32),
            np.array([1, 12345, 0, 0, 3, 0, 2, 5], np.int32),
            np.array([1, 180, 0, 0, 4, 0, 3, 5], np.int32),
        ]

        solo = []
        for c in range(4):
            w_r = mk(np.zeros((5, 4, H), np.float32))
            pr_r = mk(np.zeros((5, 4), np.float32))
            mx_r = mk(np.zeros((5, 20), np.float32))
            kp_r = mk(np.zeros(1, np.int32))
            ps_r = mk(np.zeros(5, np.uint64))
            an_r = mk(np.zeros((5, 64), np.float32))
            cl_r = mk(np.full(4162, 9, np.int32))
            lib.door(
                "seed_stamp",
                rows=5, ids=mk(ids_list[c]), table=table_r, meta=mk(metas[c]),
                wide=w_r, pre=pr_r, mix=mx_r, kept=kp_r, positions=ps_r, angles=an_r, clear=cl_r,
            )()
            card.wait()
            solo.append(dict(
                wide=w_r.get(), pre=pr_r.get(), mix=mx_r.get(), kept=kp_r.get(),
                pos=ps_r.get(), ang=an_r.get(), clear=cl_r.get(),
            ))

        for order in ((0, 1), (3, 0), (2, 1, 3), (0, 2, 1), (0, 1, 2, 3), (3, 2, 1, 0)):
            nc = len(order)
            rows = nc * 5
            is_r = [mk(ids_list[i]) for i in order]
            ms_r = [mk(metas[i]) for i in order]
            w_all = mk(np.zeros((rows, 4, H), np.float32))
            pr_all = mk(np.zeros((rows, 4), np.float32))
            mx_all = mk(np.zeros((rows, 20), np.float32))
            kps = [mk(np.zeros(1, np.int32)) for _ in range(nc)]
            pss = [mk(np.zeros(5, np.uint64)) for _ in range(nc)]
            ans = [mk(np.zeros((5, 64), np.float32)) for _ in range(nc)]
            cls = [mk(np.full(4162, 9, np.int32)) for _ in range(nc)]
            lib.door(
                "seed_stamp_many",
                chats=nc, table=table_r,
                ids0=is_r[0], ids1=is_r[1], ids2=is_r[2] if nc > 2 else None, ids3=is_r[3] if nc > 3 else None,
                meta0=ms_r[0], meta1=ms_r[1], meta2=ms_r[2] if nc > 2 else None, meta3=ms_r[3] if nc > 3 else None,
                wide=w_all, pre=pr_all, mix=mx_all,
                kept0=kps[0], kept1=kps[1], kept2=kps[2] if nc > 2 else None, kept3=kps[3] if nc > 3 else None,
                positions0=pss[0], positions1=pss[1], positions2=pss[2] if nc > 2 else None, positions3=pss[3] if nc > 3 else None,
                angles0=ans[0], angles1=ans[1], angles2=ans[2] if nc > 2 else None, angles3=ans[3] if nc > 3 else None,
                clear0=cls[0], clear1=cls[1], clear2=cls[2] if nc > 2 else None, clear3=cls[3] if nc > 3 else None,
            )()
            card.wait()
            gw, gp, gm = w_all.get(), pr_all.get(), mx_all.get()
            for slot, idx in enumerate(order):
                ref = solo[idx]
                sl = slice(slot * 5, (slot + 1) * 5)
                tag = f"ord={order} slot={slot}(chat={idx})"
                assert_same_bytes(f"{tag} wide", gw[sl], ref["wide"])
                assert_same_bytes(f"{tag} pre", gp[sl], ref["pre"])
                assert_same_bytes(f"{tag} mix", gm[sl], ref["mix"])
                assert_same_bytes(f"{tag} kept", kps[slot].get(), ref["kept"])
                assert_same_bytes(f"{tag} pos", pss[slot].get(), ref["pos"])
                assert_same_bytes(f"{tag} ang", ans[slot].get(), ref["ang"])
                assert_same_bytes(f"{tag} clear", cls[slot].get(), ref["clear"])

        print("PASS  2f-3 state_seed_stamp_many: 0 bytes other vs solo (2/3/4 chats, permuted, low/mid/1M pos)", flush=True)

        if not do_times:
            print("ALL HELD", flush=True)
            return

        is_r = [mk(ids_list[c]) for c in range(4)]
        ms_r = [mk(metas[c]) for c in range(4)]
        w1 = [mk(np.zeros((5, 4, H), np.float32)) for _ in range(4)]
        pr1 = [mk(np.zeros((5, 4), np.float32)) for _ in range(4)]
        mx1 = [mk(np.zeros((5, 20), np.float32)) for _ in range(4)]
        kps = [mk(np.zeros(1, np.int32)) for _ in range(4)]
        pss = [mk(np.zeros(5, np.uint64)) for _ in range(4)]
        ans = [mk(np.zeros((5, 64), np.float32)) for _ in range(4)]
        cls = [mk(np.zeros(4162, np.int32)) for _ in range(4)]
        for nc in (2, 3, 4):
            rows = nc * 5
            w_all = mk(np.zeros((rows, 4, H), np.float32))
            pr_all = mk(np.zeros((rows, 4), np.float32))
            mx_all = mk(np.zeros((rows, 20), np.float32))
            old_c: list[Callable[[], None]] = [
                lib.door(
                    "seed_stamp",
                    rows=5, ids=is_r[c], table=table_r, meta=ms_r[c],
                    wide=w1[c], pre=pr1[c], mix=mx1[c], kept=kps[c], positions=pss[c], angles=ans[c], clear=cls[c],
                )
                for c in range(nc)
            ]
            new_c: list[Callable[[], None]] = [
                lib.door(
                    "seed_stamp_many",
                    chats=nc, table=table_r,
                    ids0=is_r[0], ids1=is_r[1], ids2=is_r[2] if nc > 2 else None, ids3=is_r[3] if nc > 3 else None,
                    meta0=ms_r[0], meta1=ms_r[1], meta2=ms_r[2] if nc > 2 else None, meta3=ms_r[3] if nc > 3 else None,
                    wide=w_all, pre=pr_all, mix=mx_all,
                    kept0=kps[0], kept1=kps[1], kept2=kps[2] if nc > 2 else None, kept3=kps[3] if nc > 3 else None,
                    positions0=pss[0], positions1=pss[1], positions2=pss[2] if nc > 2 else None, positions3=pss[3] if nc > 3 else None,
                    angles0=ans[0], angles1=ans[1], angles2=ans[2] if nc > 2 else None, angles3=ans[3] if nc > 3 else None,
                    clear0=cls[0], clear1=cls[1], clear2=cls[2] if nc > 2 else None, clear3=cls[3] if nc > 3 else None,
                )
            ]
            time_pair(card, f"2f-3 {nc} chats Cx(seed_stamp) -> seed_stamp_many", old_c, new_c, 1, reps=40, laps=12)
    finally:
        for r in rooms:
            r.free()
    print("ALL HELD", flush=True)


if __name__ == "__main__":
    main()
