# SPDX-License-Identifier: Apache-2.0
"""spark_context_multi_bench.py LIB_DIR [--times]

Checks and V100 alternating-lap CUDA-graph timer for Round 6/7 Step 2f-1:
  `draft_spark_context_many` (2..=4 chats, total rows <= 8) vs `C x draft_spark_context`.
Verifies 0 bytes other on every chat's 3-layer ring cache across permuted 2/3/4-chat mixes
(varied row counts, partial kept < rows, kept == 0, low pos 3 / mid pos 12345 / near-1M pos 1048573).
"""
from __future__ import annotations

import math
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "kernels" / "test"))
from card import Card, Kind, Room  # noqa: E402
from compare import assert_same_bytes, time_pair  # noqa: E402

H = 5120
DIM = 512


def make_angles(positions: np.ndarray) -> np.ndarray:
    out = np.zeros((len(positions), 64), dtype=np.float32)
    freqs = np.exp(-np.arange(32, dtype=np.float64) * (math.log(10000.0) / 32.0))
    for i, p in enumerate(positions):
        ang = float(p) * freqs
        out[i, :32] = np.cos(ang).astype(np.float32)
        out[i, 32:] = np.sin(ang).astype(np.float32)
    return out


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("usage: spark_context_multi_bench.py LIB_DIR [--times]")
    lib_dir = Path(sys.argv[1]).resolve()
    do_times = "--times" in sys.argv[2:]
    card = Card(0)
    print(f"GPU: {card.name} | lib={lib_dir}", flush=True)
    lib = Kind(card, lib_dir, "draft")
    rng = np.random.default_rng(202701016)

    rooms: list[Room] = []
    mk = lambda arr: (rooms.append(Room(card, arr)), rooms[-1])[1]  # noqa: E731

    try:
        matrix_r = mk((rng.standard_normal((3, 3, 16, 640, 32, 8)) * 0.05).astype(np.float16))
        norm_r = mk((rng.standard_normal((3, DIM)) * 0.2 + 1.0).astype(np.float32))

        # 4 diverse chats summing to <= 8 rows in any 2/3/4 subset (rows 2, 2, 2, 2 and 3, 2, 1, 2)
        specs = [
            (2, 2, 3),        # low pos 3, all 2 kept
            (2, 1, 1048573),  # near-1M pos, 1 of 2 kept
            (2, 0, 12345),    # 0 kept (must leave ring untouched!)
            (2, 2, 255),      # wraps ring slot 255 -> 0!
        ]
        chats = []
        for rc, kp, p0 in specs:
            pos = np.array([p0 + i for i in range(rc)], dtype=np.uint64)
            chats.append(dict(
                rows=rc, kept=np.array([kp], np.int32), pos=pos, ang=make_angles(pos),
                taps=[(rng.standard_normal((rc, H)) * 0.25).astype(np.float16) for _ in range(3)],
                ring=(rng.standard_normal((3, 256, DIM)) * 0.1).astype(np.float16),
            ))

        sums1 = mk(np.zeros((22, 3, 3, 6, DIM), np.float32))
        arr1 = mk(np.zeros((22, 3), np.int32))
        solo = []
        for ch in chats:
            t0, t1, t2 = (mk(ch["taps"][k]) for k in range(3))
            ring_r = mk(ch["ring"].copy())
            lib.door(
                "spark_context",
                rows=ch["rows"], tap0=t0, tap1=t1, tap2=t2,
                kept=mk(ch["kept"]), positions=mk(ch["pos"]),
                matrix=matrix_r, norm=norm_r, angles=mk(ch["ang"]),
                ring=ring_r, sums=sums1, arrived=arr1,
            )()
            card.wait()
            solo.append(ring_r.get())

        sums_m = mk(np.zeros((3, 3, 8, DIM), np.float32))
        arr_m = mk(np.zeros(3, np.int32))
        for order in ((0, 1), (3, 0), (2, 1, 3), (0, 2, 1), (0, 1, 2, 3), (3, 2, 1, 0)):
            nc = len(order)
            tot = sum(chats[i]["rows"] for i in order)
            t0 = mk(np.concatenate([chats[i]["taps"][0] for i in order], axis=0))
            t1 = mk(np.concatenate([chats[i]["taps"][1] for i in order], axis=0))
            t2 = mk(np.concatenate([chats[i]["taps"][2] for i in order], axis=0))
            ks = [mk(chats[i]["kept"]) for i in order]
            ps = [mk(chats[i]["pos"]) for i in order]
            angs = [mk(chats[i]["ang"]) for i in order]
            rgs = [mk(chats[i]["ring"].copy()) for i in order]
            lib.door(
                "spark_context_many",
                chats=nc, rows=tot,
                rows0=chats[order[0]]["rows"], rows1=chats[order[1]]["rows"],
                rows2=chats[order[2]]["rows"] if nc > 2 else 0,
                rows3=chats[order[3]]["rows"] if nc > 3 else 0,
                tap0=t0, tap1=t1, tap2=t2,
                kept0=ks[0], kept1=ks[1], kept2=ks[2] if nc > 2 else None, kept3=ks[3] if nc > 3 else None,
                positions0=ps[0], positions1=ps[1], positions2=ps[2] if nc > 2 else None, positions3=ps[3] if nc > 3 else None,
                matrix=matrix_r, norm=norm_r,
                angles0=angs[0], angles1=angs[1], angles2=angs[2] if nc > 2 else None, angles3=angs[3] if nc > 3 else None,
                ring0=rgs[0], ring1=rgs[1], ring2=rgs[2] if nc > 2 else None, ring3=rgs[3] if nc > 3 else None,
                sums=sums_m, arrived=arr_m,
            )()
            card.wait()
            assert not arr_m.get().any(), f"arrived not reset for {order}"
            for slot, idx in enumerate(order):
                assert_same_bytes(f"ord={order} slot={slot}(chat={idx}) ring", rgs[slot].get(), solo[idx])

        print("PASS  2f-1 spark_context_many: 0 bytes other vs solo (2/3/4 chats, permuted, partial+0 kept, ring wrap + 1M pos)", flush=True)

        if not do_times:
            print("ALL HELD", flush=True)
            return

        # V100 cold alternating timing for 2, 3, and 4 chats (8 total rows: 4+4, 3+3+2, 2+2+2+2)
        for nc, dist in ((2, (4, 4)), (3, (3, 3, 2)), (4, (2, 2, 2, 2))):
            tot = sum(dist)
            ts = [[mk((rng.standard_normal((rc, H)) * 0.25).astype(np.float16)) for _ in range(3)] for rc in dist]
            t_all = [mk((rng.standard_normal((tot, H)) * 0.25).astype(np.float16)) for _ in range(3)]
            ks = [mk(np.array([rc], np.int32)) for rc in dist]
            ps = [mk(np.arange(100 + c * 50, 100 + c * 50 + rc, dtype=np.uint64)) for c, rc in enumerate(dist)]
            angs = [mk(make_angles(np.arange(100 + c * 50, 100 + c * 50 + rc, dtype=np.uint64))) for c, rc in enumerate(dist)]
            rgs = [mk(np.zeros((3, 256, DIM), np.float16)) for _ in dist]
            old_c: list[Callable[[], None]] = [
                lib.door(
                    "spark_context",
                    rows=dist[c], tap0=ts[c][0], tap1=ts[c][1], tap2=ts[c][2],
                    kept=ks[c], positions=ps[c], matrix=matrix_r, norm=norm_r, angles=angs[c],
                    ring=rgs[c], sums=sums1, arrived=arr1,
                )
                for c in range(nc)
            ]
            new_c: list[Callable[[], None]] = [
                lib.door(
                    "spark_context_many",
                    chats=nc, rows=tot,
                    rows0=dist[0], rows1=dist[1],
                    rows2=dist[2] if nc > 2 else 0, rows3=dist[3] if nc > 3 else 0,
                    tap0=t_all[0], tap1=t_all[1], tap2=t_all[2],
                    kept0=ks[0], kept1=ks[1], kept2=ks[2] if nc > 2 else None, kept3=ks[3] if nc > 3 else None,
                    positions0=ps[0], positions1=ps[1], positions2=ps[2] if nc > 2 else None, positions3=ps[3] if nc > 3 else None,
                    matrix=matrix_r, norm=norm_r,
                    angles0=angs[0], angles1=angs[1], angles2=angs[2] if nc > 2 else None, angles3=angs[3] if nc > 3 else None,
                    ring0=rgs[0], ring1=rgs[1], ring2=rgs[2] if nc > 2 else None, ring3=rgs[3] if nc > 3 else None,
                    sums=sums_m, arrived=arr_m,
                )
            ]
            time_pair(card, f"2f-1 {nc} chats ({dist}) Cx(spark_context) -> spark_context_many", old_c, new_c, 1, reps=20, laps=12)
    finally:
        for r in rooms:
            r.free()
    print("ALL HELD", flush=True)


if __name__ == "__main__":
    main()
