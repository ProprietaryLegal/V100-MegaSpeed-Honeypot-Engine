# SPDX-License-Identifier: Apache-2.0
"""links_r4_bench.py LIB_DIR [--times]

Checks and V100 alternating-lap CUDA-graph timer for Batch C (`links` Points 2 & 3):
  3A. `links_six_settle_tap` vs `base` (`links_six_settle` + `state_tap`)
  3C. `links_stage` (send)   vs `base` (`links_stage`)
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
from compare import assert_same_bytes, build_graph, open_base, time_pair  # noqa: E402

ROWS = 6
H = 5120
SETTLE_MAIL_BYTES = 491520
NEXT_BYTES = 1976832
EMPTY_U32 = 0x7F7F7F7F


def make_settle_mail(rng: np.random.Generator, rank: int, rows: int, bank: int = 0) -> np.ndarray:
    """Build 491,520-byte links_six_settle mailbox with peer cards' parts pre-populated in `bank`."""
    # [2 banks][4 cards][6 rows][2560 half2] = 2 * 4 * 6 * 2560 u32 = 122,880 u32 = 491,520 B.
    buf = np.full((2, 4, 6, H // 2), EMPTY_U32, dtype=np.uint32)
    for c in range(4):
        if c == rank:
            continue
        vals = (rng.standard_normal((rows, H)) * 0.25).astype(np.float16).view(np.uint32).reshape(rows, H // 2)
        vals = np.where(vals == EMPTY_U32, np.uint32(0), vals)
        buf[bank, c, :rows, :] = vals
    return buf.view(np.uint8).reshape(-1).copy()


def check_settle_tap(card: Card, ours: Kind, base: Kind, state: Kind, rng: np.random.Generator, do_times: bool) -> None:
    rooms: list[Room] = []
    mk = lambda arr: (rooms.append(Room(card, arr)), rooms[-1])[1]  # noqa: E731
    try:
        part_np = (rng.standard_normal((ROWS, H)) * 0.25).astype(np.float16)
        routes_np = (rng.standard_normal((ROWS * 6, H)) * 0.2).astype(np.float16)
        weights_np = rng.uniform(0.05, 0.3, size=(ROWS, 6)).astype(np.float32)
        mix_np = rng.uniform(0.1, 0.5, size=(ROWS, 20)).astype(np.float32)
        pre_np = rng.uniform(0.1, 0.5, size=(ROWS, 4)).astype(np.float32)
        wide0 = (rng.standard_normal((ROWS, 4, H)) * 0.5).astype(np.float32)
        next_np = (rng.standard_normal(NEXT_BYTES // 4) * 0.05).astype(np.float32).view(np.uint8)

        part_r, routes_r, weights_r = mk(part_np), mk(routes_np), mk(weights_np)
        mix_r, pre_r, next_r = mk(mix_np), mk(pre_np), mk(next_np)

        for rows, with_routes, rank in ((6, True, 0), (6, False, 2), (3, True, 1), (1, False, 3)):
            mail_np = make_settle_mail(rng, rank, rows, bank=0)
            empty_mail = np.full(SETTLE_MAIL_BYTES, 0x7F, dtype=np.uint8)
            mails_o = [mk(mail_np.copy() if c == rank else empty_mail.copy()) for c in range(4)]
            mails_b = [mk(mail_np.copy() if c == rank else empty_mail.copy()) for c in range(4)]
            st_o, st_b = mk(np.zeros(256, np.uint8)), mk(np.zeros(256, np.uint8))
            wide_o, wide_b = mk(wide0[:rows].copy()), mk(wide0[:rows].copy())
            hid_o, hid_b = mk(np.zeros((rows, H), np.float16)), mk(np.zeros((rows, H), np.float16))
            sums_o, sums_b = mk(np.zeros((6, 80, 32), np.float32)), mk(np.zeros((6, 80, 32), np.float32))
            told_o, told_b = mk(np.zeros((60, 64), np.uint32)), mk(np.zeros((60, 64), np.uint32))
            tap_o, tap_b = mk(np.full((rows, H), 3.0, np.float16)), mk(np.full((rows, H), 7.0, np.float16))

            kw = dict(
                rows=rows, rank=rank, part=part_r,
                routes=routes_r if with_routes else None,
                weights=weights_r if with_routes else None,
                mix=mix_r, pre=pre_r, next=next_r,
            )
            base.door(
                "six_settle", status=st_b,
                mail0=mails_b[0], mail1=mails_b[1], mail2=mails_b[2], mail3=mails_b[3],
                wide=wide_b, hidden=hid_b, sums=sums_b, told=told_b, **kw,
            )()
            state.door("tap", rows=rows, wide=wide_b, mean=tap_b)()
            ours.door(
                "six_settle_tap", status=st_o,
                mail0=mails_o[0], mail1=mails_o[1], mail2=mails_o[2], mail3=mails_o[3],
                wide=wide_o, hidden=hid_o, sums=sums_o, told=told_o, tap=tap_o, **kw,
            )()
            card.wait()
            assert int(st_o.get().view(np.uint32)[0]) == 0 and int(st_b.get().view(np.uint32)[0]) == 0
            tag = f"settle_tap rows={rows} routes={with_routes} rank={rank}"
            assert_same_bytes(f"{tag} wide", wide_o.get(), wide_b.get())
            assert_same_bytes(f"{tag} hidden", hid_o.get(), hid_b.get())
            assert_same_bytes(f"{tag} sums", sums_o.get(), sums_b.get())
            assert_same_bytes(f"{tag} tap", tap_o.get(), tap_b.get())
            assert_same_bytes(f"{tag} told", told_o.get(), told_b.get())
            for c in range(4):
                assert_same_bytes(f"{tag} mail[{c}]", mails_o[c].get(), mails_b[c].get())

        print("PASS  3A links_six_settle_tap: bit-for-bit == base six_settle+state_tap (rows=1..6, attn & experts)", flush=True)

        # Also check links_host_settle_tap vs base host_settle + state_tap (with & without host-answered routes).
        for rows, rank, asked_mask in ((6, 0, 0), (6, 2, 0x5)):
            mail_np = make_settle_mail(rng, rank, rows, bank=0)
            empty_mail = np.full(SETTLE_MAIL_BYTES, 0x7F, dtype=np.uint8)
            mails_o = [mk(mail_np.copy() if c == rank else empty_mail.copy()) for c in range(4)]
            mails_b = [mk(mail_np.copy() if c == rank else empty_mail.copy()) for c in range(4)]
            st_o, st_b = mk(np.zeros(256, np.uint8)), mk(np.zeros(256, np.uint8))
            wide_o, wide_b = mk(wide0[:rows].copy()), mk(wide0[:rows].copy())
            hid_o, hid_b = mk(np.zeros((rows, H), np.float16)), mk(np.zeros((rows, H), np.float16))
            sums_o, sums_b = mk(np.zeros((6, 80, 32), np.float32)), mk(np.zeros((6, 80, 32), np.float32))
            told_o, told_b = mk(np.zeros((60, 64), np.uint32)), mk(np.zeros((60, 64), np.uint32))
            tap_o, tap_b = mk(np.full((rows, H), 3.0, np.float16)), mk(np.full((rows, H), 7.0, np.float16))
            asked_r = mk(np.array([asked_mask, 0, asked_mask, 0], np.uint32))
            turn_r = mk(np.array([3], np.uint32))
            layer = 37
            # mailbox::Output = 32 + 4092*12 + 4092*2560 = 10,524,656; Answered = Left + ... = 21,000,176 + 16*40*36 + 8*40*384 + 96
            out_off = 32 + 4092 * 12 + 4092 * 2560
            ans_off = out_off + 4092 * 2560 + 4 * 40 * 36 + 4 * 2 * 40 * 384 + 96
            reply_np = np.zeros(ans_off + 20 * 8 + 16, np.uint32)
            if asked_mask:
                reply_np[ans_off : ans_off + 20 * 8 : 8] = np.uint32(3 * 64 + layer + 1)
                ans_vals = (rng.standard_normal((rows, H)) * 0.15).astype(np.float16).view(np.uint32).reshape(-1)
                reply_np[out_off : out_off + len(ans_vals)] = ans_vals
            reply_r = mk(reply_np)
            hkw = dict(
                rows=rows, rank=rank, part=part_r, routes=routes_r, weights=weights_r,
                mix=mix_r, pre=pre_r, next=next_r, asked=asked_r, reply=reply_r, turn=turn_r, layer=layer,
            )
            base.door(
                "host_settle", status=st_b,
                mail0=mails_b[0], mail1=mails_b[1], mail2=mails_b[2], mail3=mails_b[3],
                wide=wide_b, hidden=hid_b, sums=sums_b, told=told_b, **hkw,
            )()
            state.door("tap", rows=rows, wide=wide_b, mean=tap_b)()
            ours.door(
                "host_settle_tap", status=st_o,
                mail0=mails_o[0], mail1=mails_o[1], mail2=mails_o[2], mail3=mails_o[3],
                wide=wide_o, hidden=hid_o, sums=sums_o, told=told_o, tap=tap_o, **hkw,
            )()
            card.wait()
            assert int(st_o.get().view(np.uint32)[0]) == 0 and int(st_b.get().view(np.uint32)[0]) == 0
            tag = f"host_settle_tap rows={rows} rank={rank} asked={asked_mask}"
            assert_same_bytes(f"{tag} wide", wide_o.get(), wide_b.get())
            assert_same_bytes(f"{tag} hidden", hid_o.get(), hid_b.get())
            assert_same_bytes(f"{tag} sums", sums_o.get(), sums_b.get())
            assert_same_bytes(f"{tag} tap", tap_o.get(), tap_b.get())
            assert_same_bytes(f"{tag} told", told_o.get(), told_b.get())
            for c in range(4):
                assert_same_bytes(f"{tag} mail[{c}]", mails_o[c].get(), mails_b[c].get())
        print("PASS  3B links_host_settle_tap: bit-for-bit == base host_settle+state_tap (asked=0 & asked!=0)", flush=True)

        # Also check links_eight_settle_tap vs ours eight_settle + state_tap (7 & 8 rows, attn & experts).
        part8_r = mk((rng.standard_normal((8, H)) * 0.25).astype(np.float16))
        routes8_r = mk((rng.standard_normal((8 * 6, H)) * 0.2).astype(np.float16))
        weights8_r = mk(rng.uniform(0.05, 0.3, size=(8, 6)).astype(np.float32))
        mix8_r = mk(rng.uniform(0.1, 0.5, size=(8, 20)).astype(np.float32))
        pre8_r = mk(rng.uniform(0.1, 0.5, size=(8, 4)).astype(np.float32))
        wide8_0 = (rng.standard_normal((8, 4, H)) * 0.5).astype(np.float32)
        mail8_bytes = 655360
        for rows, with_routes, rank in ((8, True, 0), (8, False, 3), (7, True, 1)):
            buf = np.full((2, 4, 8, H // 2), EMPTY_U32, dtype=np.uint32)
            for c in range(4):
                if c != rank:
                    vals = (rng.standard_normal((rows, H)) * 0.25).astype(np.float16).view(np.uint32).reshape(rows, H // 2)
                    vals = np.where(vals == EMPTY_U32, np.uint32(0), vals)
                    buf[0, c, :rows, :] = vals
            m8_np = buf.view(np.uint8).reshape(-1).copy()
            e8_np = np.full(mail8_bytes, 0x7F, dtype=np.uint8)
            mails_o = [mk(m8_np.copy() if c == rank else e8_np.copy()) for c in range(4)]
            mails_b = [mk(m8_np.copy() if c == rank else e8_np.copy()) for c in range(4)]
            st_o, st_b = mk(np.zeros(256, np.uint8)), mk(np.zeros(256, np.uint8))
            wide_o, wide_b = mk(wide8_0[:rows].copy()), mk(wide8_0[:rows].copy())
            hid_o, hid_b = mk(np.zeros((rows, H), np.float16)), mk(np.zeros((rows, H), np.float16))
            sums_o, sums_b = mk(np.zeros((8, 80, 32), np.float32)), mk(np.zeros((8, 80, 32), np.float32))
            told_o, told_b = mk(np.zeros((80, 64), np.uint32)), mk(np.zeros((80, 64), np.uint32))
            tap_o, tap_b = mk(np.full((rows, H), 3.0, np.float16)), mk(np.full((rows, H), 7.0, np.float16))
            ek = dict(
                rows=rows, rank=rank, part=part8_r,
                routes=routes8_r if with_routes else None,
                weights=weights8_r if with_routes else None,
                mix=mix8_r, pre=pre8_r, next=next_r,
            )
            ours.door("eight_settle", status=st_b, mail0=mails_b[0], mail1=mails_b[1], mail2=mails_b[2], mail3=mails_b[3],
                      wide=wide_b, hidden=hid_b, sums=sums_b, told=told_b, **ek)()
            state.door("tap", rows=rows, wide=wide_b, mean=tap_b)()
            ours.door("eight_settle_tap", status=st_o, mail0=mails_o[0], mail1=mails_o[1], mail2=mails_o[2], mail3=mails_o[3],
                      wide=wide_o, hidden=hid_o, sums=sums_o, told=told_o, tap=tap_o, **ek)()
            card.wait()
            assert int(st_o.get().view(np.uint32)[0]) == 0 and int(st_b.get().view(np.uint32)[0]) == 0
            tag = f"eight_settle_tap rows={rows} routes={with_routes} rank={rank}"
            assert_same_bytes(f"{tag} wide", wide_o.get(), wide_b.get())
            assert_same_bytes(f"{tag} hidden", hid_o.get(), hid_b.get())
            assert_same_bytes(f"{tag} sums", sums_o.get(), sums_b.get())
            assert_same_bytes(f"{tag} tap", tap_o.get(), tap_b.get())
            assert_same_bytes(f"{tag} told", told_o.get(), told_b.get())
            for c in range(4):
                assert_same_bytes(f"{tag} mail[{c}]", mails_o[c].get(), mails_b[c].get())
        print("PASS  3E links_eight_settle_tap: bit-for-bit == eight_settle+state_tap (rows=7..8, attn & experts)", flush=True)

        if do_times:
            # 4 cold next matrices (4 * 1.98 MB = 7.9 MB >> 6 MB L2) over 6 layers.
            n_layers = 6
            nexts = [next_r] + [mk((rng.standard_normal(NEXT_BYTES // 4) * 0.05).astype(np.float32).view(np.uint8)) for _ in range(3)]
            mail_src = mk(make_settle_mail(rng, 0, ROWS, bank=0))
            empty_r = mk(np.full(SETTLE_MAIL_BYTES, 0x7F, dtype=np.uint8))
            mails = [mk(np.full(SETTLE_MAIL_BYTES, 0x7F, dtype=np.uint8)) for _ in range(4)]
            told_zero = mk(np.zeros((60, 64), np.uint32))
            told_w = mk(np.zeros((60, 64), np.uint32))
            st_w = mk(np.zeros(256, np.uint8))
            wide_w = mk(wide0.copy())
            hid_w = mk(np.zeros((ROWS, H), np.float16))
            sums_w = mk(np.zeros((6, 80, 32), np.float32))
            tap_w = mk(np.zeros((ROWS, H), np.float16))

            def refill() -> None:
                card("cuMemcpyDtoDAsync_v2", C.c_uint64(mails[0].at), C.c_uint64(mail_src.at), C.c_size_t(SETTLE_MAIL_BYTES), card.queue)
                card("cuMemcpyDtoDAsync_v2", C.c_uint64(told_w.at), C.c_uint64(told_zero.at), C.c_size_t(told_w.bytes), card.queue)

            gr, er = build_graph(card, [refill] * n_layers)
            run_r = lambda: card("cuGraphLaunch", er, card.queue)  # noqa: E731
            for _ in range(20):
                run_r()
            card.wait()
            refill_us = statistics.median(card.microseconds(run_r, 20) / n_layers for _ in range(8))
            card("cuGraphExecDestroy", er)
            card("cuGraphDestroy", gr)

            old_c, new_c = [], []
            for i in range(n_layers):
                nx = nexts[i % 4]
                old_c.append(refill)
                old_c.append(base.door(
                    "six_settle", rows=ROWS, rank=0, status=st_w,
                    mail0=mails[0], mail1=mails[1], mail2=mails[2], mail3=mails[3],
                    part=part_r, routes=routes_r, weights=weights_r, mix=mix_r, pre=pre_r,
                    next=nx, wide=wide_w, hidden=hid_w, sums=sums_w, told=told_w,
                ))
                old_c.append(state.door("tap", rows=ROWS, wide=wide_w, mean=tap_w))
                new_c.append(refill)
                new_c.append(ours.door(
                    "six_settle_tap", rows=ROWS, rank=0, status=st_w,
                    mail0=mails[0], mail1=mails[1], mail2=mails[2], mail3=mails[3],
                    part=part_r, routes=routes_r, weights=weights_r, mix=mix_r, pre=pre_r,
                    next=nx, wide=wide_w, hidden=hid_w, sums=sums_w, told=told_w, tap=tap_w,
                ))
            time_pair(card, f"3A six_settle+state_tap -> six_settle_tap (6L cold, -{refill_us:.2f}us mail)", old_c, new_c, n_layers, reps=25, laps=12, subtract_us=refill_us)
    finally:
        for r in rooms:
            r.free()


def check_stage_send(card: Card, ours: Kind, base: Kind, rng: np.random.Generator, do_times: bool) -> None:
    rooms: list[Room] = []
    mk = lambda arr: (rooms.append(Room(card, arr)), rooms[-1])[1]  # noqa: E731
    try:
        stride = 4096 * 64
        boxes = [mk(np.zeros(256 + 6 * stride, np.uint8)) for _ in range(4)]
        groups = 4096
        mirror_r = mk(rng.integers(0, 256, size=(groups, 356), dtype=np.uint8))
        blocks_r = mk(rng.integers(0, 4096, size=(ROWS, 2048), dtype=np.int32))
        wide_r = mk((rng.standard_normal((ROWS, 4, H)) * 0.5).astype(np.float32))
        pre_r = mk(rng.uniform(0.1, 0.9, size=(ROWS, 4)).astype(np.float32))

        for rows, with_mirror, rank in ((6, False, 0), (6, True, 2), (3, False, 1), (1, True, 3)):
            meta_r = mk(np.array([1, 100, 11, 22, 33, 44, 0, rows], np.int32))
            rail_sz = 64 + rows * 23133
            chk_sz = ((rows * 23133 + 4095) // 4096) + 256
            rail_o, rail_b = mk(np.zeros(rail_sz, np.uint8)), mk(np.zeros(rail_sz, np.uint8))
            chk_o, chk_b = mk(np.zeros(chk_sz, np.uint32)), mk(np.zeros(chk_sz, np.uint32))
            kw = dict(
                rank=rank, peer=4 + rank, stride=stride,
                box0=boxes[0], box1=boxes[1], box2=boxes[2], box3=boxes[3],
                rows=rows, send=1, turn=True, groups=groups, meta=meta_r,
                wide=wide_r, pre=pre_r,
                mirror=mirror_r if with_mirror else None,
                blocks=blocks_r if with_mirror else None,
                chosen=None,
            )
            base.door("stage", rail=rail_b, checks=chk_b, **kw)()
            ours.door("stage", rail=rail_o, checks=chk_o, **kw)()
            card.wait()
            assert int(boxes[rank].get()[:4].view(np.uint32)[0]) == 0
            assert_same_bytes(f"stage_send rows={rows} mirror={with_mirror} rank={rank}", rail_o.get(), rail_b.get())

        print("PASS  3C links_stage (send): bit-for-bit == base (header + payload + CRC32C, X->Y & Y->P, rows=1..6)", flush=True)

        # Also test links_stage receive (send=0, gather_seal) vs base on a single card by pre-filling peers' slots & stamps.
        for rows, with_mirror, rank in ((6, False, 0), (6, True, 2), (1, True, 3)):
            meta_r = mk(np.array([1, 100, 11, 22, 33, 44, 0, rows], np.int32))
            rail_sz = 64 + rows * 23133
            chk_sz = ((rows * 23133 + 4095) // 4096) + 256
            rail_src = mk(np.zeros(rail_sz, np.uint8))
            chk_src = mk(np.zeros(chk_sz, np.uint32))
            base.door(
                "stage", rank=rank, peer=4 + rank, stride=stride,
                box0=boxes[0], box1=boxes[1], box2=boxes[2], box3=boxes[3],
                rows=rows, send=1, turn=True, groups=groups, meta=meta_r,
                rail=rail_src, checks=chk_src, wide=wide_r, pre=pre_r,
                mirror=mirror_r if with_mirror else None,
                blocks=blocks_r if with_mirror else None,
                chosen=None,
            )()
            card.wait()
            rail_bytes = rail_src.get()

            # Compute described(g, Shape{Job::Turn, rows, pages & 0xffff, 0, detail}) matching links_stage.
            pages = stride // 4096 - 1
            kind = 1 | (2 if with_mirror else 0) | 4
            detail = ((kind & 3) << 2) | (pages >> 16)
            job_turn = 7
            shape_x = (job_turn << 28) | ((rows - 1) << 16) | (pages & 0xFFFF)
            shape_u32 = np.array([shape_x, 11, 22, ((detail << 28) | (100 << 8) | 0) & 0xFFFFFFFF], np.uint32)

            def prep_recv_boxes(peer_payloads: dict[int, np.ndarray]) -> list[Room]:
                out_boxes = []
                for c in range(4):
                    buf = np.zeros(256 + 6 * stride, np.uint8)
                    if c == rank:
                        # generation=0 -> next=1, bank=1. Stamp[1][p]=1, shape[1][p]=shape_u32.
                        hdr64 = buf[:256].view(np.uint64)
                        hdr32 = buf[:256].view(np.uint32)
                        for p in range(4):
                            if p == rank:
                                continue
                            hdr64[2 + 4 + p] = np.uint64(1)  # stamp[1][p] at offset 16 + 32 + 8*p
                            hdr32[(80 + 4 * 16 + p * 16) // 4 : (80 + 4 * 16 + (p + 1) * 16) // 4] = shape_u32
                            slot_idx = 3 + p - (1 if p > rank else 0)
                            src = peer_payloads[p]
                            buf[256 + slot_idx * stride : 256 + slot_idx * stride + len(src)] = src
                    out_boxes.append(mk(buf))
                return out_boxes

            pay_len = rows * 22621
            peer_payloads = {p: rng.integers(0, 256, size=pay_len, dtype=np.uint8) for p in range(4) if p != rank}
            rb_o = prep_recv_boxes(peer_payloads)
            rb_b = prep_recv_boxes(peer_payloads)
            rail_o, rail_b = mk(rail_bytes.copy()), mk(rail_bytes.copy())
            chk_o, chk_b = mk(np.zeros(chk_sz, np.uint32)), mk(np.zeros(chk_sz, np.uint32))
            wo, wb = mk(np.zeros((ROWS, 4, H), np.float32)), mk(np.zeros((ROWS, 4, H), np.float32))
            po, pb = mk(np.zeros((ROWS, 4), np.float32)), mk(np.zeros((ROWS, 4), np.float32))
            mo = mk(np.zeros((groups, 356), np.uint8)) if with_mirror else None
            mb = mk(np.zeros((groups, 356), np.uint8)) if with_mirror else None
            bo = mk(np.zeros((ROWS, 2048), np.int32)) if with_mirror else None
            bb = mk(np.zeros((ROWS, 2048), np.int32)) if with_mirror else None

            base.door(
                "stage", rank=rank, peer=4 + rank, stride=stride,
                box0=rb_b[0], box1=rb_b[1], box2=rb_b[2], box3=rb_b[3],
                rows=rows, send=0, turn=True, groups=groups, meta=meta_r,
                rail=rail_b, checks=chk_b, wide=wb, pre=pb, mirror=mb, blocks=bb, chosen=None,
            )()
            ours.door(
                "stage", rank=rank, peer=4 + rank, stride=stride,
                box0=rb_o[0], box1=rb_o[1], box2=rb_o[2], box3=rb_o[3],
                rows=rows, send=0, turn=True, groups=groups, meta=meta_r,
                rail=rail_o, checks=chk_o, wide=wo, pre=po, mirror=mo, blocks=bo, chosen=None,
            )()
            card.wait()
            assert int(rb_o[rank].get()[:4].view(np.uint32)[0]) == 0
            assert int(rb_b[rank].get()[:4].view(np.uint32)[0]) == 0
            tag = f"stage_recv rows={rows} mirror={with_mirror} rank={rank}"
            assert_same_bytes(f"{tag} rail", rail_o.get(), rail_b.get())
            assert_same_bytes(f"{tag} wide", wo.get(), wb.get())
            assert_same_bytes(f"{tag} pre", po.get(), pb.get())
            if with_mirror:
                assert mo is not None and mb is not None and bo is not None and bb is not None
                assert_same_bytes(f"{tag} mirror", mo.get(), mb.get())
                assert_same_bytes(f"{tag} blocks", bo.get(), bb.get())
        print("PASS  3D links_stage (recv gather_seal): bit-for-bit == base (rows=1..6, with/without mirror)", flush=True)

        if do_times:
            n_layers = 12
            meta6 = mk(np.array([1, 100, 11, 22, 33, 44, 0, 6], np.int32))
            rail_sz = 64 + 6 * 23133
            chk_sz = ((6 * 23133 + 4095) // 4096) + 256
            rail_w = mk(np.zeros(rail_sz, np.uint8))
            zero4 = mk(np.zeros(4, np.uint8))
            chk_w = mk(np.zeros(chk_sz, np.uint32))
            wides = [mk((rng.standard_normal((ROWS, 4, H)) * 0.5).astype(np.float32)) for _ in range(n_layers)]

            def reset_hdr() -> None:
                card("cuMemcpyDtoDAsync_v2", C.c_uint64(rail_w.at), C.c_uint64(zero4.at), C.c_size_t(4), card.queue)

            gr, er = build_graph(card, [reset_hdr] * n_layers)
            run_r = lambda: card("cuGraphLaunch", er, card.queue)  # noqa: E731
            for _ in range(20):
                run_r()
            card.wait()
            reset_us = statistics.median(card.microseconds(run_r, 20) / n_layers for _ in range(8))
            card("cuGraphExecDestroy", er)
            card("cuGraphDestroy", gr)

            for tag, with_mirror in (("X->Y 31 tiles", False), ("Y->P 34 tiles", True)):
                old_c, new_c = [], []
                for i in range(n_layers):
                    kw = dict(
                        rank=0, peer=4, stride=stride,
                        box0=boxes[0], box1=boxes[1], box2=boxes[2], box3=boxes[3],
                        rows=6, send=1, turn=True, groups=groups, meta=meta6,
                        rail=rail_w, checks=chk_w, wide=wides[i], pre=pre_r,
                        mirror=mirror_r if with_mirror else None,
                        blocks=blocks_r if with_mirror else None,
                        chosen=None,
                    )
                    old_c.append(reset_hdr)
                    old_c.append(base.door("stage", **kw))
                    new_c.append(reset_hdr)
                    new_c.append(ours.door("stage", **kw))
                time_pair(card, f"3C links_stage send {tag} (12L, -{reset_us:.2f}us hdr)", old_c, new_c, n_layers, reps=30, laps=12, subtract_us=reset_us)
    finally:
        for r in rooms:
            r.free()


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("usage: links_r4_bench.py LIB_DIR [--times]")
    lib_dir = Path(sys.argv[1]).resolve()
    do_times = "--times" in sys.argv[2:]
    base_dir = (lib_dir.parents[1] / "base" / lib_dir.name).resolve()
    assert base_dir.is_dir() and base_dir != lib_dir

    card = Card(0)
    print(f"GPU: {card.name} | lib={lib_dir} | base={base_dir}", flush=True)
    ours = Kind(card, lib_dir, "links")
    base = open_base(card, base_dir, "links", ours.forms)
    state = open_base(card, base_dir, "state", Kind(card, lib_dir, "state").forms)
    assert ours.lib._handle != base.lib._handle
    rng = np.random.default_rng(2031)

    check_settle_tap(card, ours, base, state, rng, do_times)
    check_stage_send(card, ours, base, rng, do_times)
    print("ALL HELD", flush=True)


if __name__ == "__main__":
    main()
