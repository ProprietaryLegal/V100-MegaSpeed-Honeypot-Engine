# SPDX-License-Identifier: Apache-2.0
"""spark_settle_multi_bench.py LIB_DIR [--times]

Checks and V100 alternating-lap CUDA-graph timer for Round 6/7 Step 2d:
  `draft_spark_settle_many` (10, 15, 20 rows across 2, 3, 4 chats) vs `C x draft_spark_settle`.
Verifies 0 bytes other on wide, hidden/flat, sums, told signs, status==0, and peer mail boxes across
all 4 ranks, both epochs, attention/experts/last modes, permuted chat orders, and back-to-back mixed
chat-count transitions (2 -> 4 -> 3 -> 2) sharing one persistent `told` + `mail` pair.
"""
from __future__ import annotations

import ctypes as C
import statistics
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "kernels" / "test"))
from card import Card, Kind, Room  # noqa: E402
from compare import assert_same_bytes, build_graph  # noqa: E402

H = 5120
HALF_BYTES = 1976832
EMPTY = 0x7F7F7F7F
SLOT1 = 5 * H
SLOTM = 20 * H


def pack_part_words(part_f16: np.ndarray, experts: bool) -> np.ndarray:
    """Compute the exact words rank `r` puts into a peer's mail slot for a single 5-row chat."""
    if not experts:
        w = part_f16.view(np.uint32).reshape(5, H // 2)
        esc = np.where((w & 0xFFFF) == 0x7F7F, w ^ 0x017F, w)
        esc = np.where((esc >> 16) == 0x7F7F, esc ^ 0x017F0000, esc)
        return esc.reshape(-1)
    # Experts: sum 3 routes + shared expert in FP32 in order 0, 1, 2, 3
    f = part_f16.astype(np.float32)  # [20, H]
    out = np.empty((5, H), np.float32)
    for r in range(5):
        v = f[r * 3] + f[r * 3 + 1]
        v = v + f[r * 3 + 2]
        v = v + f[15 + r]
        out[r] = v
    u = out.view(np.uint32)
    u = np.where(u == EMPTY, u ^ 1, u)
    return u.reshape(-1)


def make_mail(slot: int, rank: int, epoch: int, per_rank_words: list[np.ndarray], experts: bool, fill_both_banks: bool = False) -> np.ndarray:
    """Build 4 mail boxes [4, 2, 4, slot] where box[rank][epoch][p] holds peer p's words."""
    boxes = np.full((4, 2, 4, slot), EMPTY, np.uint32)
    banks = (0, 1) if fill_both_banks else (epoch,)
    for bk in banks:
        for p in range(4):
            if p != rank:
                w = per_rank_words[p]
                boxes[rank, bk, p, : len(w)] = w
    return boxes


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("usage: spark_settle_multi_bench.py LIB_DIR [--times]")
    lib_dir = Path(sys.argv[1]).resolve()
    do_times = "--times" in sys.argv[2:]
    card = Card(0)
    print(f"GPU: {card.name} | lib={lib_dir}", flush=True)
    lib = Kind(card, lib_dir, "draft")
    rng = np.random.default_rng(202701014)

    rooms: list[Room] = []
    mk = lambda arr: (rooms.append(Room(card, arr)), rooms[-1])[1]  # noqa: E731

    try:
        # Build realistic `half` buffer: fn[24][4][5120] f32, scale[64], base[64], norm[5120] bf16
        half_u8 = np.zeros(HALF_BYTES, np.uint8)
        fn = (rng.standard_normal((24, 4, H)) * 0.05).astype(np.float32)
        half_u8[: fn.nbytes] = fn.view(np.uint8).reshape(-1)
        norm_f32 = (rng.standard_normal(H) * 0.2 + 1.0).astype(np.float32)
        norm_bf16 = (norm_f32.view(np.uint32) >> 16).astype(np.uint16)
        half_u8[HALF_BYTES - 2 * H :] = norm_bf16.view(np.uint8)
        half_r = mk(half_u8)

        # Four independent chats, each with 4 ranks of attention parts & expert routes
        chats = []
        for _ in range(4):
            attn_parts = [(rng.standard_normal((5, H)) * 0.25).astype(np.float16) for _ in range(4)]
            exp_parts = [(rng.standard_normal((20, H)) * 0.25).astype(np.float16) for _ in range(4)]
            wide = (rng.standard_normal((5, 4, H)) * 0.5).astype(np.float32)
            mix = (rng.standard_normal((5, 20)) * 0.1).astype(np.float32)
            pre = (rng.standard_normal((5, 4)) * 0.2 + 0.25).astype(np.float32)
            chats.append(dict(attn=attn_parts, exp=exp_parts, wide=wide, mix=mix, pre=pre))

        def run_solo(cidx: int, rank: int, epoch: int, experts: bool, last: bool) -> dict[str, np.ndarray]:
            ch = chats[cidx]
            parts = ch["exp"] if experts else ch["attn"]
            words = [pack_part_words(p, experts) for p in parts]
            boxes_np = make_mail(SLOT1, rank, epoch, words, experts)
            boxes = [Room(card, boxes_np[r]) for r in range(4)]
            own = Room(card, parts[rank])
            wide = Room(card, ch["wide"].copy())
            mix = Room(card, ch["mix"])
            pre = Room(card, ch["pre"])
            hidden = Room(card, np.zeros((5, H), np.float16))
            flat = Room(card, np.zeros((5, H), np.float32))
            sums = Room(card, np.zeros((5, 80, 32), np.float32))
            told = Room(card, np.full((50, 64), epoch << 31, np.uint32))
            status = Room(card, np.zeros(256, np.uint8))
            try:
                lib.door(
                    "spark_settle",
                    rank=rank, status=status,
                    box0=boxes[0], box1=boxes[1], box2=boxes[2], box3=boxes[3],
                    part=None if experts else own, routes=own if experts else None,
                    next=None if last else half_r,
                    wide=wide, mix=mix, pre=pre,
                    hidden=None if last else hidden, flat=flat if last else None,
                    sums=None if last else sums, told=told,
                )()
                card.wait()
                assert not status.get().any(), f"solo fault rank={rank}"
                return dict(
                    wide=wide.get(), hidden=hidden.get(), flat=flat.get(), sums=sums.get(),
                    peer_words=words[rank],
                )
            finally:
                for r in (*boxes, own, wide, mix, pre, hidden, flat, sums, told, status):
                    r.free()

        # 1. Exact bit check across all 4 ranks, both epochs, all 3 modes, and permuted 2/3/4 chats
        checked = 0
        for rank, epoch, experts, last in (
            (0, 0, False, False),
            (1, 1, False, False),
            (2, 0, True, False),
            (3, 1, True, True),
        ):
            solo_refs = [run_solo(c, rank, epoch, experts, last) for c in range(4)]
            for order in ((0, 1), (3, 0), (2, 0, 1), (0, 1, 2, 3), (3, 1, 2, 0)):
                nc = len(order)
                rows = nc * 5
                key = "exp" if experts else "attn"
                per_rank_words = [
                    np.concatenate([pack_part_words(chats[i][key][p], experts) for i in order])
                    for p in range(4)
                ]
                boxes_np = make_mail(SLOTM, rank, epoch, per_rank_words, experts)
                boxes = [Room(card, boxes_np[r]) for r in range(4)]
                own = Room(card, np.concatenate([chats[i][key][rank] for i in order], axis=0))
                wide = Room(card, np.concatenate([chats[i]["wide"] for i in order], axis=0))
                mix = Room(card, np.concatenate([chats[i]["mix"] for i in order], axis=0))
                pre = Room(card, np.concatenate([chats[i]["pre"] for i in order], axis=0))
                hidden = Room(card, np.zeros((rows, H), np.float16))
                flat = Room(card, np.zeros((rows, H), np.float32))
                sums = Room(card, np.zeros((rows, 80, 32), np.float32))
                told = Room(card, np.full((200, 64), epoch << 31, np.uint32))
                status = Room(card, np.zeros(256, np.uint8))
                try:
                    lib.door(
                        "spark_settle_many",
                        rank=rank, rows=rows, status=status,
                        box0=boxes[0], box1=boxes[1], box2=boxes[2], box3=boxes[3],
                        part=None if experts else own, routes=own if experts else None,
                        next=None if last else half_r,
                        wide=wide, mix=mix, pre=pre,
                        hidden=None if last else hidden, flat=flat if last else None,
                        sums=None if last else sums, told=told,
                    )()
                    card.wait()
                    assert not status.get().any(), f"many fault rank={rank} order={order}"
                    # Check told sign flipped on ALL 20 rows (including inactive rows when nc < 4!)
                    t_words, t_pad = np.split(told.get(), [8], axis=1)
                    assert (t_words >> 31 == (epoch ^ 1)).all(), f"told signs did not flip for all 20 rows ({order})"
                    assert (t_pad == (epoch << 31)).all(), "told padding touched"
                    got_wide = wide.get()
                    got_hidden = hidden.get()
                    got_flat = flat.get()
                    got_sums = sums.get()
                    for slot, cidx in enumerate(order):
                        ref = solo_refs[cidx]
                        sl = slice(slot * 5, (slot + 1) * 5)
                        tag = f"r={rank} e={epoch} exp={experts} last={last} ord={order} slot={slot}"
                        assert_same_bytes(f"{tag} wide", got_wide[sl], ref["wide"])
                        if last:
                            assert_same_bytes(f"{tag} flat", got_flat[sl], ref["flat"])
                        else:
                            assert_same_bytes(f"{tag} hidden", got_hidden[sl], ref["hidden"])
                            assert_same_bytes(f"{tag} sums", got_sums[sl], ref["sums"])
                    # Verify peer mail boxes received our words and our own box was reset to EMPTY
                    got_boxes = np.stack([b.get() for b in boxes])
                    want_boxes = np.full((4, 2, 4, SLOTM), EMPTY, np.uint32)
                    for p in range(4):
                        if p != rank:
                            want_boxes[p, epoch, rank, : len(per_rank_words[rank])] = per_rank_words[rank]
                    assert_same_bytes(f"r={rank} e={epoch} boxes", got_boxes, want_boxes)
                    checked += 1
                finally:
                    for r in (*boxes, own, wide, mix, pre, hidden, flat, sums, told, status):
                        r.free()

        # 2. Sequential mixed-chat-count sequence (2 -> 4 -> 3 -> 2) reusing one persistent told + mail
        told_seq = mk(np.zeros((200, 64), np.uint32))
        status_seq = mk(np.zeros(256, np.uint8))
        boxes_seq = [mk(np.full((2, 4, SLOTM), EMPTY, np.uint32)) for _ in range(4)]
        for step, (order, experts, last) in enumerate((
            ((0, 1), False, False),
            ((0, 1, 2, 3), True, False),
            ((2, 0, 1), True, True),
            ((3, 1), False, False),
        )):
            epoch = step & 1
            nc = len(order)
            rows = nc * 5
            key = "exp" if experts else "attn"
            per_rank_words = [
                np.concatenate([pack_part_words(chats[i][key][p], experts) for i in order])
                for p in range(4)
            ]
            b0 = boxes_seq[0].get()
            for p in range(1, 4):
                b0[epoch, p, : len(per_rank_words[p])] = per_rank_words[p]
            boxes_seq[0].put(b0)
            own = mk(np.concatenate([chats[i][key][0] for i in order], axis=0))
            wide = mk(np.concatenate([chats[i]["wide"] for i in order], axis=0))
            mix = mk(np.concatenate([chats[i]["mix"] for i in order], axis=0))
            pre = mk(np.concatenate([chats[i]["pre"] for i in order], axis=0))
            hidden = mk(np.zeros((rows, H), np.float16))
            flat = mk(np.zeros((rows, H), np.float32))
            sums = mk(np.zeros((rows, 80, 32), np.float32))
            lib.door(
                "spark_settle_many",
                rank=0, rows=rows, status=status_seq,
                box0=boxes_seq[0], box1=boxes_seq[1], box2=boxes_seq[2], box3=boxes_seq[3],
                part=None if experts else own, routes=own if experts else None,
                next=None if last else half_r,
                wide=wide, mix=mix, pre=pre,
                hidden=None if last else hidden, flat=flat if last else None,
                sums=None if last else sums, told=told_seq,
            )()
            card.wait()
            assert not status_seq.get().any(), f"seq step {step} fault"
            for slot, cidx in enumerate(order):
                ref = run_solo(cidx, 0, epoch, experts, last)
                sl = slice(slot * 5, (slot + 1) * 5)
                if last:
                    assert_same_bytes(f"seq {step} slot {slot} flat", flat.get()[sl], ref["flat"])
                else:
                    assert_same_bytes(f"seq {step} slot {slot} hidden", hidden.get()[sl], ref["hidden"])

        print(f"PASS  2d spark_settle_many: 0 bytes other vs solo ({checked} rank/epoch/mode/perm cases + 2->4->3->2 sequence)", flush=True)

        if not do_times:
            print("ALL HELD", flush=True)
            return

        # Cold alternating V100 timing for 2, 3, and 4 chats (both attention and experts modes)
        # Measure both raw (with identical-data peer refill) and net-of-refill microseconds.
        for experts in (False, True):
            mode = "experts" if experts else "attn"
            key = "exp" if experts else "attn"
            for nc in (2, 3, 4):
                rows = nc * 5
                # Old: C calls to spark_settle with C separate 5-row box sets (or 1 reused box0 refilled per chat)
                old_boxes = [[mk(np.full((2, 4, SLOT1), EMPTY, np.uint32)) for _ in range(4)] for _ in range(nc)]
                old_ready = []
                for c in range(nc):
                    w1 = [pack_part_words(chats[c][key][p], experts) for p in range(4)]
                    old_ready.append(mk(make_mail(SLOT1, 0, 0, w1, experts, fill_both_banks=True)[0]))
                old_own = [mk(chats[c][key][0]) for c in range(nc)]
                old_wide = [mk(chats[c]["wide"].copy()) for c in range(nc)]
                old_mix = [mk(chats[c]["mix"]) for c in range(nc)]
                old_pre = [mk(chats[c]["pre"]) for c in range(nc)]
                old_hid = [mk(np.zeros((5, H), np.float16)) for _ in range(nc)]
                old_sums = [mk(np.zeros((5, 80, 32), np.float32)) for _ in range(nc)]
                old_told = [mk(np.zeros((50, 64), np.uint32)) for _ in range(nc)]
                status = mk(np.zeros(256, np.uint8))

                new_boxes = [mk(np.full((2, 4, SLOTM), EMPTY, np.uint32)) for _ in range(4)]
                wm = [np.concatenate([pack_part_words(chats[c][key][p], experts) for c in range(nc)]) for p in range(4)]
                new_ready = mk(make_mail(SLOTM, 0, 0, wm, experts, fill_both_banks=True)[0])
                new_own = mk(np.concatenate([chats[c][key][0] for c in range(nc)], axis=0))
                new_wide = mk(np.concatenate([chats[c]["wide"] for c in range(nc)], axis=0))
                new_mix = mk(np.concatenate([chats[c]["mix"] for c in range(nc)], axis=0))
                new_pre = mk(np.concatenate([chats[c]["pre"] for c in range(nc)], axis=0))
                new_hid = mk(np.zeros((rows, H), np.float16))
                new_sums = mk(np.zeros((rows, 80, 32), np.float32))
                new_told = mk(np.zeros((200, 64), np.uint32))

                def refill_old_fn() -> None:
                    for c in range(nc):
                        card("cuMemcpyDtoDAsync_v2", C.c_uint64(old_boxes[c][0].at), C.c_uint64(old_ready[c].at), C.c_size_t(old_ready[c].bytes), card.queue)

                def refill_new_fn() -> None:
                    card("cuMemcpyDtoDAsync_v2", C.c_uint64(new_boxes[0].at), C.c_uint64(new_ready.at), C.c_size_t(new_ready.bytes), card.queue)

                old_calls = [refill_old_fn] + [
                    lib.door(
                        "spark_settle",
                        rank=0, status=status,
                        box0=old_boxes[c][0], box1=old_boxes[c][1], box2=old_boxes[c][2], box3=old_boxes[c][3],
                        part=None if experts else old_own[c], routes=old_own[c] if experts else None,
                        next=half_r, wide=old_wide[c], mix=old_mix[c], pre=old_pre[c],
                        hidden=old_hid[c], flat=None, sums=old_sums[c], told=old_told[c],
                    )
                    for c in range(nc)
                ]
                new_calls = [
                    refill_new_fn,
                    lib.door(
                        "spark_settle_many",
                        rank=0, rows=rows, status=status,
                        box0=new_boxes[0], box1=new_boxes[1], box2=new_boxes[2], box3=new_boxes[3],
                        part=None if experts else new_own, routes=new_own if experts else None,
                        next=half_r, wide=new_wide, mix=new_mix, pre=new_pre,
                        hidden=new_hid, flat=None, sums=new_sums, told=new_told,
                    ),
                ]
                # Measure refill alone so we can report net kernel time cleanly
                gr0, er0 = build_graph(card, [refill_old_fn])
                gr1, er1 = build_graph(card, [refill_new_fn])
                g0, e0 = build_graph(card, old_calls)
                g1, e1 = build_graph(card, new_calls)
                try:
                    run_r0 = lambda: card("cuGraphLaunch", er0, card.queue)  # noqa: E731
                    run_r1 = lambda: card("cuGraphLaunch", er1, card.queue)  # noqa: E731
                    run0 = lambda: card("cuGraphLaunch", e0, card.queue)  # noqa: E731
                    run1 = lambda: card("cuGraphLaunch", e1, card.queue)  # noqa: E731
                    for _ in range(20):
                        run_r0(); run_r1(); run0(); run1()
                    card.wait()
                    ref0 = statistics.median(card.microseconds(run_r0, 40) for _ in range(5))
                    ref1 = statistics.median(card.microseconds(run_r1, 40) for _ in range(5))
                    t0, t1 = [], []
                    for lap in range(12):
                        if lap % 2 == 0:
                            a = card.microseconds(run0, 20) - ref0
                            b = card.microseconds(run1, 20) - ref1
                        else:
                            b = card.microseconds(run1, 20) - ref1
                            a = card.microseconds(run0, 20) - ref0
                        t0.append(a); t1.append(b)
                    assert not status.get().any(), "timing fault"
                    gains = [a - b for a, b in zip(t0, t1)]
                    med0, med1, spread0 = statistics.median(t0), statistics.median(t1), max(t0) - min(t0)
                    print(
                        f"TIME  2d {mode} {nc} chats ({rows}r) Cx(spark_settle) -> spark_settle_many "
                        f"(refill {ref0:.2f}/{ref1:.2f} us): {med0:.3f} -> {med1:.3f} us/call, "
                        f"gain={statistics.median(gains):+.3f} us (base_spread={spread0:.3f}, "
                        f"lap_gains={[round(g, 3) for g in gains]}, "
                        f"all_win={all(g > 0 for g in gains)}, beats_spread={all(g > spread0 for g in gains)})",
                        flush=True,
                    )
                finally:
                    for x, fn in ((er0, "cuGraphExecDestroy"), (gr0, "cuGraphDestroy"),
                                  (er1, "cuGraphExecDestroy"), (gr1, "cuGraphDestroy"),
                                  (e0, "cuGraphExecDestroy"), (g0, "cuGraphDestroy"),
                                  (e1, "cuGraphExecDestroy"), (g1, "cuGraphDestroy")):
                        card(fn, x)
    finally:
        for r in rooms:
            r.free()
    print("ALL HELD", flush=True)


if __name__ == "__main__":
    main()
