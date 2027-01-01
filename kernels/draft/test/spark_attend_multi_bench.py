# SPDX-License-Identifier: Apache-2.0
"""spark_attend_multi_bench.py LIB_DIR [--times]

Checks and V100 alternating-lap CUDA-graph timer for Round 6 Step 2b:
  `draft_spark_attend_many` (10, 15, 20 rows for 2, 3, 4 chats) vs `C x draft_spark_attend`.
Verifies 0 bytes other on output, every chat's cache ring, and late pre/mix across permuted mixes
of 2..4 chats (low pos 3, pos 180, mid pos 12345, near-1M pos 1048573, disabled slots < 0).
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
LOW = 1280
DIM = 512
WIDE = 8192
MID = 2048
BLOCK = 256
PAGES = 2
TABLE_LEN = 1048576 // BLOCK
HALF_BYTES = 1976832


def make_dense(rng: np.random.Generator, out_dim: int, in_dim: int) -> tuple[np.ndarray, np.ndarray]:
    codes = rng.integers(0, 256, size=(out_dim // 32, in_dim // 16, 32, 16), dtype=np.uint8)
    codes = np.where((codes & 0x7F) == 0x7F, codes ^ 1, codes).astype(np.uint8)
    scale = rng.integers(116, 126, size=(out_dim // 32, in_dim // 32), dtype=np.uint8)
    return codes, scale


def make_angles(positions: np.ndarray) -> np.ndarray:
    out = np.zeros((5, 64), dtype=np.float32)
    freqs = np.exp(-np.arange(32, dtype=np.float64) * (math.log(10000.0) / 32.0))
    for i, p in enumerate(positions):
        ang = float(max(int(p), 0)) * freqs
        out[i, :32] = np.cos(ang).astype(np.float32)
        out[i, 32:] = np.sin(ang).astype(np.float32)
    return out


def make_chat(rng: np.random.Generator, first_pos: int, disable: tuple[int, ...] = ()) -> dict[str, np.ndarray]:
    pos = np.array([first_pos + i for i in range(5)], dtype=np.int64)
    slots = pos.copy()
    for k in disable:
        slots[k] = -1
    ang = make_angles(pos)
    cache = (rng.standard_normal((PAGES, BLOCK, DIM)) * 0.25).astype(np.float16)
    table = np.full(TABLE_LEN, -1, dtype=np.int32)
    for b in range(max(0, (first_pos - 128) // BLOCK), min(TABLE_LEN, (first_pos + 16) // BLOCK + 1)):
        table[b] = b % PAGES
    x = (rng.standard_normal((5, H)) * 0.25).astype(np.float16)
    sums = (rng.standard_normal((5, 80, 32)) * 0.1).astype(np.float32)
    sums[:, :, 24] = np.abs(sums[:, :, 24]) + 1.0
    return dict(pos=pos, slots=slots, ang=ang, cache=cache, table=table, x=x, sums=sums)


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("usage: spark_attend_multi_bench.py LIB_DIR [--times]")
    lib_dir = Path(sys.argv[1]).resolve()
    do_times = "--times" in sys.argv[2:]
    card = Card(0)
    print(f"GPU: {card.name} | lib={lib_dir}", flush=True)
    lib = Kind(card, lib_dir, "draft")
    rng = np.random.default_rng(202701012)

    rooms: list[Room] = []

    def mk(arr: np.ndarray) -> Room:
        r = Room(card, arr)
        rooms.append(r)
        return r

    try:
        qa_c, qa_s = make_dense(rng, LOW, H)
        kv_c, kv_s = make_dense(rng, DIM, H)
        qb_c, qb_s = make_dense(rng, WIDE, LOW)
        oa0_c, oa0_s = make_dense(rng, 1024, 4096)
        oa1_c, oa1_s = make_dense(rng, 1024, 4096)
        ob_c, ob_s = make_dense(rng, H, MID)

        w = dict(
            qa=mk(qa_c), qa_scale=mk(qa_s),
            kv=mk(kv_c), kv_scale=mk(kv_s),
            qb=mk(qb_c), qb_scale=mk(qb_s),
            oa0=mk(oa0_c), oa0_scale=mk(oa0_s),
            oa1=mk(oa1_c), oa1_scale=mk(oa1_s),
            ob=mk(ob_c), ob_scale=mk(ob_s),
            qnorm=mk((rng.standard_normal(LOW) * 0.2 + 1.0).astype(np.float32)),
            knorm=mk((rng.standard_normal(DIM) * 0.2 + 1.0).astype(np.float32)),
            sink=mk((rng.standard_normal(16) * 0.5).astype(np.float32)),
        )
        half_host = np.zeros(HALF_BYTES // 4, dtype=np.float32)
        half_host[24 * 4 * H : 24 * 4 * H + 3] = np.array([0.05, 0.05, 0.05], dtype=np.float32)
        half_host[24 * 4 * H + 64 : 24 * 4 * H + 64 + 24] = rng.standard_normal(24).astype(np.float32) * 0.1
        half_r = mk(half_host.view(np.uint8))

        pool = [
            make_chat(rng, 3, disable=()),
            make_chat(rng, 180, disable=(3,)),
            make_chat(rng, 12345, disable=(4,)),
            make_chat(rng, 1048573, disable=()),
        ]

        # Solo reference for each chat
        solo: list[dict[str, np.ndarray]] = []
        w1 = dict(
            low=mk(np.zeros((5, LOW), np.float16)),
            raw=mk(np.zeros((5, DIM), np.float16)),
            keys=mk(np.zeros((5, DIM), np.float16)),
            query=mk(np.zeros((5, WIDE), np.float16)),
            seen=mk(np.zeros((5, WIDE), np.float16)),
            mid=mk(np.zeros((5, MID), np.float16)),
            turn=mk(np.zeros((5, 64), np.float32)),
            scores=mk(np.zeros((5, 16, 4, 160), np.float32)),
            arrived=mk(np.zeros(1, np.uint32)),
            output=mk(np.zeros((5, H), np.float16)),
            pre=mk(np.zeros((5, 4), np.float32)),
            mix=mk(np.zeros((5, 20), np.float32)),
        )
        for ch in pool:
            d_in = mk(ch["x"])
            d_pos = mk(ch["pos"].view(np.uint64))
            d_sl = mk(ch["slots"].view(np.uint64))
            d_ang = mk(ch["ang"])
            d_cache = mk(ch["cache"].copy())
            d_tbl = mk(ch["table"])
            d_sums = mk(ch["sums"])
            w1["arrived"] = mk(np.zeros(1, np.uint32))
            lib.door(
                "spark_attend",
                block=BLOCK, pages=PAGES, **w,
                input=d_in, positions=d_pos, slots=d_sl, angles=d_ang, cache=d_cache, table=d_tbl,
                **w1, late=5, sums=d_sums, half=half_r,
            )()
            card.wait()
            solo.append(dict(
                out=w1["output"].get(),
                cache=d_cache.get(),
                pre=w1["pre"].get(),
                mix=w1["mix"].get(),
            ))

        # Verify 2, 3, and 4 chats in permuted orders
        for order in ((0, 1), (3, 0), (2, 1, 3), (0, 2, 1), (0, 1, 2, 3), (3, 2, 1, 0)):
            nc = len(order)
            rows = nc * 5
            d_in = mk(np.concatenate([pool[i]["x"] for i in order], axis=0))
            d_sums = mk(np.concatenate([pool[i]["sums"] for i in order], axis=0))
            d_pos = [mk(pool[i]["pos"].view(np.uint64)) for i in order]
            d_sl = [mk(pool[i]["slots"].view(np.uint64)) for i in order]
            d_ang = [mk(pool[i]["ang"]) for i in order]
            d_cache = [mk(pool[i]["cache"].copy()) for i in order]
            d_tbl = [mk(pool[i]["table"]) for i in order]
            wm = dict(
                low=mk(np.zeros((rows, LOW), np.float16)),
                raw=mk(np.zeros((rows, DIM), np.float16)),
                keys=mk(np.zeros((rows, DIM), np.float16)),
                query=mk(np.zeros((rows, WIDE), np.float16)),
                seen=mk(np.zeros((rows, WIDE), np.float16)),
                mid=mk(np.zeros((rows, MID), np.float16)),
                turn=mk(np.zeros((rows, 64), np.float32)),
                scores=mk(np.zeros((rows, 16, 4, 160), np.float32)),
                arrived=mk(np.zeros(1, np.uint32)),
                output=mk(np.zeros((rows, H), np.float16)),
                pre=mk(np.zeros((rows, 4), np.float32)),
                mix=mk(np.zeros((rows, 20), np.float32)),
            )
            lib.door(
                "spark_attend_many",
                chats=nc, block=BLOCK, pages=PAGES, **w,
                input=d_in,
                positions0=d_pos[0], positions1=d_pos[1],
                positions2=d_pos[2] if nc > 2 else None, positions3=d_pos[3] if nc > 3 else None,
                slots0=d_sl[0], slots1=d_sl[1],
                slots2=d_sl[2] if nc > 2 else None, slots3=d_sl[3] if nc > 3 else None,
                angles0=d_ang[0], angles1=d_ang[1],
                angles2=d_ang[2] if nc > 2 else None, angles3=d_ang[3] if nc > 3 else None,
                cache0=d_cache[0], cache1=d_cache[1],
                cache2=d_cache[2] if nc > 2 else None, cache3=d_cache[3] if nc > 3 else None,
                table0=d_tbl[0], table1=d_tbl[1],
                table2=d_tbl[2] if nc > 2 else None, table3=d_tbl[3] if nc > 3 else None,
                **wm, late=rows, sums=d_sums, half=half_r,
            )()
            card.wait()
            got_out = wm["output"].get()
            got_pre = wm["pre"].get()
            got_mix = wm["mix"].get()
            for slot, idx in enumerate(order):
                ref = solo[idx]
                tag = f"order={order} slot={slot}(chat={idx})"
                sl = slice(slot * 5, (slot + 1) * 5)
                assert_same_bytes(f"{tag} out", got_out[sl], ref["out"])
                assert_same_bytes(f"{tag} cache", d_cache[slot].get(), ref["cache"])
                assert_same_bytes(f"{tag} pre", got_pre[sl], ref["pre"])
                assert_same_bytes(f"{tag} mix", got_mix[sl], ref["mix"])

        print("PASS  2b spark_attend_many: 0 bytes other vs solo (2/3/4 chats, permuted, low/mid/1M pos, disabled slots, cache + late pre/mix)", flush=True)

        if do_times:
            in1 = [mk(pool[c]["x"]) for c in range(4)]
            s1 = [mk(pool[c]["sums"]) for c in range(4)]
            p1 = [mk(pool[c]["pos"].view(np.uint64)) for c in range(4)]
            sl1 = [mk(pool[c]["slots"].view(np.uint64)) for c in range(4)]
            a1 = [mk(pool[c]["ang"]) for c in range(4)]
            c1 = [mk(pool[c]["cache"].copy()) for c in range(4)]
            t1 = [mk(pool[c]["table"]) for c in range(4)]
            o1 = [mk(np.zeros((5, H), np.float16)) for c in range(4)]
            pr1 = [mk(np.zeros((5, 4), np.float32)) for c in range(4)]
            mx1 = [mk(np.zeros((5, 20), np.float32)) for c in range(4)]
            for nc in (2, 3, 4):
                rows = nc * 5
                d_in = mk(np.concatenate([pool[i]["x"] for i in range(nc)], axis=0))
                d_sums = mk(np.concatenate([pool[i]["sums"] for i in range(nc)], axis=0))
                wm = dict(
                    low=mk(np.zeros((rows, LOW), np.float16)),
                    raw=mk(np.zeros((rows, DIM), np.float16)),
                    keys=mk(np.zeros((rows, DIM), np.float16)),
                    query=mk(np.zeros((rows, WIDE), np.float16)),
                    seen=mk(np.zeros((rows, WIDE), np.float16)),
                    mid=mk(np.zeros((rows, MID), np.float16)),
                    turn=mk(np.zeros((rows, 64), np.float32)),
                    scores=mk(np.zeros((rows, 16, 4, 160), np.float32)),
                    arrived=mk(np.zeros(1, np.uint32)),
                    output=mk(np.zeros((rows, H), np.float16)),
                    pre=mk(np.zeros((rows, 4), np.float32)),
                    mix=mk(np.zeros((rows, 20), np.float32)),
                )
                old_c: list[Callable[[], None]] = []
                for c in range(nc):
                    old_c.append(lib.door(
                        "spark_attend",
                        block=BLOCK, pages=PAGES, **w,
                        input=in1[c], positions=p1[c], slots=sl1[c], angles=a1[c], cache=c1[c], table=t1[c],
                        low=w1["low"], raw=w1["raw"], keys=w1["keys"], query=w1["query"], seen=w1["seen"],
                        mid=w1["mid"], turn=w1["turn"], scores=w1["scores"], arrived=w1["arrived"],
                        output=o1[c], late=5, sums=s1[c], half=half_r, pre=pr1[c], mix=mx1[c],
                    ))
                new_c: list[Callable[[], None]] = [lib.door(
                    "spark_attend_many",
                    chats=nc, block=BLOCK, pages=PAGES, **w,
                    input=d_in,
                    positions0=p1[0], positions1=p1[1],
                    positions2=p1[2] if nc > 2 else None, positions3=p1[3] if nc > 3 else None,
                    slots0=sl1[0], slots1=sl1[1],
                    slots2=sl1[2] if nc > 2 else None, slots3=sl1[3] if nc > 3 else None,
                    angles0=a1[0], angles1=a1[1],
                    angles2=a1[2] if nc > 2 else None, angles3=a1[3] if nc > 3 else None,
                    cache0=c1[0], cache1=c1[1],
                    cache2=c1[2] if nc > 2 else None, cache3=c1[3] if nc > 3 else None,
                    table0=t1[0], table1=t1[1],
                    table2=t1[2] if nc > 2 else None, table3=t1[3] if nc > 3 else None,
                    **wm, late=rows, sums=d_sums, half=half_r,
                )]
                time_pair(card, f"2b {nc} chats ({rows}r) Cx(spark_attend) -> spark_attend_many (1 layer)", old_c, new_c, 1, reps=20, laps=12)
    finally:
        for r in rooms:
            r.free()
    print("ALL HELD", flush=True)


if __name__ == "__main__":
    main()
