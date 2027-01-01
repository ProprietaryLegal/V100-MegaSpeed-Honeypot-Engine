# SPDX-License-Identifier: Apache-2.0
"""spark_head_bench.py LIB_DIR [--times]

Checks and V100 alternating-lap CUDA-graph timer for Point 1 (`draft` head & neighbours):
  1A. `spark_scan`         vs `base` (`spark_scan`)
  1B. `spark_flat_head`    vs `base` (`spark_flat` + `spark_head`) — Target & Draft Chain modes
  1C. `spark_sift_confirm` vs `base` (`spark_sift` + `spark_confirm` + `spark_stamp`)
"""
from __future__ import annotations

import ctypes as C
import statistics
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "kernels" / "test"))
from card import Card, Kind, Room  # noqa: E402
from compare import assert_same_bytes, build_graph, open_base, time_pair  # noqa: E402

ROWS = 6
HIDDEN = 5120
QUARTER = 32320
TILES = 1010
PAIRS = 80
BLOCK_BYTES = 1344
BOX = 1280
EMPTY = 0x7F7F7F7F


def make_panel_and_words(card: Card, base: Kind, rng: np.random.Generator) -> tuple[Room, Room, Room]:
    """Build a valid 108.6 MB 5-bit panel, miss[32320], and chained full words[32320, 5120] via base spark_panel."""
    # Random realistic FP16 head quarter [5120, 32320].
    raw = (rng.standard_normal((HIDDEN, QUARTER)) * 0.03).astype(np.float16)
    words_r = Room(card, raw)
    room_r = Room(card, np.zeros((QUARTER, HIDDEN), np.float16))
    panel_r = Room(card, np.zeros((TILES, PAIRS, BLOCK_BYTES), np.uint8))
    miss_r = Room(card, np.zeros(QUARTER, np.float32))
    base.door("spark_panel", matrix=words_r, room=room_r, panel=panel_r, miss=miss_r)()
    card.wait()
    room_r.free()
    return words_r, panel_r, miss_r


def make_woven(rows: np.ndarray) -> np.ndarray:
    eight = np.full((8, HIDDEN), np.nan, np.float16)
    eight[: len(rows)] = rows
    return np.ascontiguousarray(eight.reshape(8, 640, 8).transpose(1, 0, 2))


def packets(values: np.ndarray, ids: np.ndarray) -> np.ndarray:
    n = (len(values) + 1) // 2
    out = np.zeros(4 * n, np.uint32)
    out[0 : 2 * len(values) : 2] = values.astype(np.float32).view(np.uint32)
    out[1 : 2 * len(values) : 2] = ids.astype(np.uint32)
    return out


def make_box(epoch: int, sent: dict[int, np.ndarray]) -> np.ndarray:
    words = np.full(BOX // 4, EMPTY, np.uint32)
    words[:4] = [epoch, 0, 0, 0]
    words[260:] = 0
    for rank, p in sent.items():
        at = 4 + (epoch * 4 + rank) * 32
        words[at : at + len(p)] = p
    return words


def check_scan(card: Card, ours: Kind, base: Kind, panel_r: Room, rng: np.random.Generator, do_times: bool) -> None:
    rooms: list[Room] = []
    mk = lambda arr: (rooms.append(Room(card, arr)), rooms[-1])[1]  # noqa: E731
    try:
        rows_np = (rng.standard_normal((ROWS, HIDDEN)) * 0.4).astype(np.float16)
        out_o = mk(np.full((ROWS, QUARTER), 77, np.float16))
        out_b = mk(np.full((ROWS, QUARTER), 77, np.float16))
        for n, barred in ((6, -1), (6, 32304), (5, 12345), (3, 0), (1, 32319)):
            w_r = mk(make_woven(rows_np[:n]))
            out_o.put(np.full((ROWS, QUARTER), 77, np.float16))
            out_b.put(np.full((ROWS, QUARTER), 77, np.float16))
            ours.door("spark_scan", rows=n, barred=barred, input=w_r, panel=panel_r, output=out_o)()
            base.door("spark_scan", rows=n, barred=barred, input=w_r, panel=panel_r, output=out_b)()
            card.wait()
            got, want = out_o.get(), out_b.get()
            assert_same_bytes(f"spark_scan rows={n} barred={barred}", got, want)
        # Planted fault check.
        sp = got.copy()
        sp[0, 0] = np.float16(float(sp[0, 0]) + 1.0)
        try:
            assert_same_bytes("planted", sp, want)
        except AssertionError:
            pass
        else:
            raise AssertionError("planted fault not caught")
        print("PASS  1A spark_scan: bit-for-bit == base (rows=1..6, barred=-1/0/mid/last, planted fault)", flush=True)

        if do_times:
            w6 = mk(make_woven(rows_np))
            w5 = mk(make_woven(rows_np[:5]))
            for label, n, wr in (("1A spark_scan 6 rows (108.6 MB)", 6, w6), ("1A spark_scan 5 rows (108.6 MB)", 5, w5)):
                old_c = [base.door("spark_scan", rows=n, barred=32304, input=wr, panel=panel_r, output=out_b)]
                new_c = [ours.door("spark_scan", rows=n, barred=32304, input=wr, panel=panel_r, output=out_o)]
                time_pair(card, label, old_c, new_c, 1, reps=25, laps=12)
    finally:
        for r in rooms:
            r.free()


def check_flat_head(card: Card, ours: Kind, base: Kind, rng: np.random.Generator, do_times: bool) -> None:
    rooms: list[Room] = []
    mk = lambda arr: (rooms.append(Room(card, arr)), rooms[-1])[1]  # noqa: E731
    try:
        wide_np = (rng.standard_normal((ROWS, 4, HIDDEN)) * 0.5).astype(np.float32)
        pre_np = rng.uniform(0.1, 0.9, size=(ROWS, 4)).astype(np.float32)
        inp_np = (rng.standard_normal((ROWS, HIDDEN)) * 0.5).astype(np.float32)
        norm_np = rng.uniform(0.5, 1.5, size=(HIDDEN,)).astype(np.float32)
        proj_np = (rng.standard_normal((HIDDEN,)) * 0.1).astype(np.float32)
        dice_np = np.array([0x12345678, 0x23456789, np.float32(0.7).view(np.int32), np.float32(-1.0).view(np.int32)], np.int32)
        anchor_np = np.array([4242, 128799, 128799, 128799, 128799], np.int32)

        wide_r, pre_r, inp_r = mk(wide_np), mk(pre_np), mk(inp_np)
        norm_r, proj_r, dice_r, anchor_r = mk(norm_np), mk(proj_np), mk(dice_np), mk(anchor_np)
        hid_b = mk(np.zeros((ROWS, HIDDEN), np.float32))

        for mode, rows, use_woven in (
            ("target", 6, True),
            ("target", 3, True),
            ("target", 1, True),
            ("target", 4, False),
            ("chain", 5, True),
            ("chain", 5, False),
            ("chain", 1, True),
        ):
            meta_r = mk(np.array([1, 5000, 0, 0, 77, 0, 0, rows], np.int32))
            is_target = mode == "target"
            out_shape = (640, 8, 8) if use_woven else (rows, HIDDEN)
            out_o = mk(np.full(out_shape, 3.0, np.float16))
            out_b = mk(np.full(out_shape, 3.0, np.float16))
            pos_o, pos_b = mk(np.full(rows, 99, np.uint64)), mk(np.full(rows, 88, np.uint64))
            tr_o, tr_b = mk(np.full(10, 7.0, np.float32)), mk(np.full(10, 7.0, np.float32))
            ctl_o, ctl_b = mk(np.full(16, 55, np.int32)), mk(np.full(16, 55, np.int32))
            hid_b.put(np.zeros((ROWS, HIDDEN), np.float32))

            base.door(
                "spark_flat",
                rows=rows,
                wide=wide_r if is_target else None,
                pre=pre_r if is_target else None,
                meta=meta_r,
                dice=dice_r,
                anchor=None if is_target else anchor_r,
                hidden=hid_b if is_target else None,
                positions=pos_b,
                trust=tr_b,
                control=ctl_b,
            )()
            base.door(
                "spark_head",
                rows=rows,
                input=hid_b if is_target else inp_r,
                norm=norm_r,
                projection=None if is_target else proj_r,
                output=None if use_woven else out_b,
                woven=out_b if use_woven else None,
                trust=None if is_target else tr_b,
            )()
            ours.door(
                "spark_flat_head",
                rows=rows,
                wide=wide_r if is_target else None,
                pre=pre_r if is_target else None,
                input=None if is_target else inp_r,
                meta=meta_r,
                dice=dice_r,
                anchor=None if is_target else anchor_r,
                norm=norm_r,
                projection=None if is_target else proj_r,
                output=None if use_woven else out_o,
                woven=out_o if use_woven else None,
                positions=pos_o,
                trust=tr_o,
                control=ctl_o,
            )()
            card.wait()

            tag = f"flat_head mode={mode} rows={rows} woven={use_woven}"
            if use_woven:
                # Only rows 0..rows-1 are written in woven [640, 8, 8]; spark_scan never reads padding rows rows..8.
                assert_same_bytes(f"{tag} woven", out_o.get()[:, :rows, :], out_b.get()[:, :rows, :])
                assert_same_bytes(f"{tag} woven_pad", out_o.get()[:, rows:, :], out_b.get()[:, rows:, :])
            else:
                assert_same_bytes(f"{tag} out", out_o.get(), out_b.get())
            assert_same_bytes(f"{tag} positions", pos_o.get(), pos_b.get())
            assert_same_bytes(f"{tag} trust", tr_o.get(), tr_b.get())
            assert_same_bytes(f"{tag} control", ctl_o.get(), ctl_b.get())

        print("PASS  1B spark_flat_head: bit-for-bit == base flat+head (target & chain, rows=1..6, woven & flat)", flush=True)

        # Multi-chat 7- and 8-row spark_flat_head_multi vs base (C x spark_flat + spark_head).
        wide8_np = (rng.standard_normal((8, 4, HIDDEN)) * 0.5).astype(np.float32)
        pre8_np = rng.uniform(0.1, 0.9, size=(8, 4)).astype(np.float32)
        wide8_r, pre8_r = mk(wide8_np), mk(pre8_np)
        flat8_b = mk(np.zeros((8, HIDDEN), np.float32))
        for chat_rows in ((4, 4), (4, 3), (3, 3, 2), (2, 2, 2, 2), (6, 2), (1, 1)):
            total = sum(chat_rows)
            nchats = len(chat_rows)
            metas = [mk(np.array([1, 5000 + c * 313, 0, 0, 77 + c, 0, 0, rc], np.int32)) for c, rc in enumerate(chat_rows)]
            dices = [mk(np.array([0x1234 + c, 0x5678 + c, np.float32(0.5 + 0.1 * c).view(np.int32), np.float32(-1.0).view(np.int32)], np.int32)) for c in range(nchats)]
            pos_o = [mk(np.full(rc, 99, np.uint64)) for rc in chat_rows]
            pos_b = [mk(np.full(rc, 88, np.uint64)) for rc in chat_rows]
            tr_o = [mk(np.full(10, 7.0, np.float32)) for _ in range(nchats)]
            tr_b = [mk(np.full(10, 7.0, np.float32)) for _ in range(nchats)]
            ctl_o = [mk(np.full(16, 55, np.int32)) for _ in range(nchats)]
            ctl_b = [mk(np.full(16, 55, np.int32)) for _ in range(nchats)]
            wov_o, wov_b = mk(np.full((640, 8, 8), 3.0, np.float16)), mk(np.full((640, 8, 8), 3.0, np.float16))
            flat8_b.put(np.zeros((8, HIDDEN), np.float32))
            off = 0
            for c, rc in enumerate(chat_rows):
                w_sub = mk(wide8_np[off : off + rc].copy())
                p_sub = mk(pre8_np[off : off + rc].copy())
                h_sub = mk(np.zeros((rc, HIDDEN), np.float32))
                base.door("spark_flat", rows=rc, wide=w_sub, pre=p_sub, meta=metas[c], dice=dices[c],
                          anchor=None, hidden=h_sub, positions=pos_b[c], trust=tr_b[c], control=ctl_b[c])()
                card.wait()
                cur = flat8_b.get()
                cur[off : off + rc] = h_sub.get()
                flat8_b.put(cur)
                off += rc
            base.door("spark_head", rows=total, input=flat8_b, norm=norm_r, projection=None, output=None, woven=wov_b, trust=None)()
            ours.door(
                "spark_flat_head_multi",
                rows=total, chats=nchats,
                rows0=chat_rows[0], rows1=chat_rows[1],
                rows2=chat_rows[2] if nchats > 2 else 0, rows3=chat_rows[3] if nchats > 3 else 0,
                wide=mk(wide8_np[:total].copy()), pre=mk(pre8_np[:total].copy()), norm=norm_r,
                meta0=metas[0], meta1=metas[1], meta2=metas[2] if nchats > 2 else None, meta3=metas[3] if nchats > 3 else None,
                dice0=dices[0], dice1=dices[1], dice2=dices[2] if nchats > 2 else None, dice3=dices[3] if nchats > 3 else None,
                woven=wov_o,
                positions0=pos_o[0], positions1=pos_o[1], positions2=pos_o[2] if nchats > 2 else None, positions3=pos_o[3] if nchats > 3 else None,
                trust0=tr_o[0], trust1=tr_o[1], trust2=tr_o[2] if nchats > 2 else None, trust3=tr_o[3] if nchats > 3 else None,
                control0=ctl_o[0], control1=ctl_o[1], control2=ctl_o[2] if nchats > 2 else None, control3=ctl_o[3] if nchats > 3 else None,
            )()
            card.wait()
            tag = f"flat_head_multi chats={chat_rows}"
            assert_same_bytes(f"{tag} woven", wov_o.get()[:, :total, :], wov_b.get()[:, :total, :])
            assert_same_bytes(f"{tag} woven_pad", wov_o.get()[:, total:, :], wov_b.get()[:, total:, :])
            for c in range(nchats):
                assert_same_bytes(f"{tag} pos[{c}]", pos_o[c].get(), pos_b[c].get())
                assert_same_bytes(f"{tag} trust[{c}]", tr_o[c].get(), tr_b[c].get())
                assert_same_bytes(f"{tag} control[{c}]", ctl_o[c].get(), ctl_b[c].get())
        print("PASS  1M spark_flat_head_multi: bit-for-bit == base Cxflat+head (2..4 chats, rows=2..8)", flush=True)

        if do_times:
            n_layers = 12
            meta6 = mk(np.array([1, 5000, 0, 0, 77, 0, 0, 6], np.int32))
            meta5 = mk(np.array([1, 5006, 0, 0, 77, 0, 0, 5], np.int32))
            # Cold copies > 6 MB L2 (12 * 0.5 MB = 6 MB + 12 * 0.12 MB).
            wides = [mk((rng.standard_normal((ROWS, 4, HIDDEN)) * 0.5).astype(np.float32)) for _ in range(n_layers)]
            inps = [mk((rng.standard_normal((ROWS, HIDDEN)) * 0.5).astype(np.float32)) for _ in range(n_layers)]
            out_o = mk(np.zeros((640, 8, 8), np.float16))
            out_b = mk(np.zeros((640, 8, 8), np.float16))
            pos_o, pos_b = mk(np.zeros(6, np.uint64)), mk(np.zeros(6, np.uint64))
            tr_o, tr_b = mk(np.zeros(10, np.float32)), mk(np.zeros(10, np.float32))
            ctl_o, ctl_b = mk(np.zeros(16, np.int32)), mk(np.zeros(16, np.int32))

            old_t: list[Callable[[], None]] = []
            new_t: list[Callable[[], None]] = []
            old_c: list[Callable[[], None]] = []
            new_c: list[Callable[[], None]] = []
            for i in range(n_layers):
                old_t.append(base.door("spark_flat", rows=6, wide=wides[i], pre=pre_r, meta=meta6, dice=dice_r,
                                       anchor=None, hidden=hid_b, positions=pos_b, trust=tr_b, control=ctl_b))
                old_t.append(base.door("spark_head", rows=6, input=hid_b, norm=norm_r, projection=None,
                                       output=None, woven=out_b, trust=None))
                new_t.append(ours.door("spark_flat_head", rows=6, wide=wides[i], pre=pre_r, input=None, meta=meta6,
                                       dice=dice_r, anchor=None, norm=norm_r, projection=None, output=None, woven=out_o,
                                       positions=pos_o, trust=tr_o, control=ctl_o))
                old_c.append(base.door("spark_flat", rows=5, wide=None, pre=None, meta=meta5, dice=dice_r,
                                       anchor=anchor_r, hidden=None, positions=pos_b, trust=tr_b, control=ctl_b))
                old_c.append(base.door("spark_head", rows=5, input=inps[i], norm=norm_r, projection=proj_r,
                                       output=None, woven=out_b, trust=tr_b))
                new_c.append(ours.door("spark_flat_head", rows=5, wide=None, pre=None, input=inps[i], meta=meta5,
                                       dice=dice_r, anchor=anchor_r, norm=norm_r, projection=proj_r, output=None,
                                       woven=out_o, positions=pos_o, trust=tr_o, control=ctl_o))
            time_pair(card, "1B Target flat+head -> flat_head (12L cold)", old_t, new_t, n_layers, reps=40, laps=12)
            time_pair(card, "1B Chain  flat+head -> flat_head (12L cold)", old_c, new_c, n_layers, reps=40, laps=12)
    finally:
        for r in rooms:
            r.free()


def check_sift_confirm(
    card: Card, ours: Kind, base: Kind, words_r: Room, panel_r: Room, miss_r: Room, rng: np.random.Generator, do_times: bool
) -> None:
    rooms: list[Room] = []
    mk = lambda arr: (rooms.append(Room(card, arr)), rooms[-1])[1]  # noqa: E731
    try:
        rows_np = (rng.standard_normal((ROWS, HIDDEN)) * 0.4).astype(np.float16)
        w6_r = mk(make_woven(rows_np))
        rough_r = mk(np.zeros((ROWS, QUARTER), np.float16))
        base.door("spark_scan", rows=ROWS, barred=-1, input=w6_r, panel=panel_r, output=rough_r)()
        card.wait()
        work_o = mk(np.zeros(838800, np.uint8))
        work_b = mk(np.zeros(838800, np.uint8))

        for rows, temp, with_ctx, rank in (
            (6, 0.0, True, 0),
            (6, 0.7, True, 2),
            (3, 0.0, True, 1),
            (1, 0.0, False, 3),
        ):
            first = 5000 + rows * 17
            meta_np = np.array([1, first, 0, 0, 111, 222, 0, rows if with_ctx else rows + 10], np.int32)
            meta_r = mk(meta_np)
            pos_r = mk(np.arange(first, first + rows, dtype=np.uint64))
            temp_r = mk(np.array([temp], np.float32))
            key_r = mk(np.array([0x123456789ABCDEF], np.uint64))
            drafts_r = mk(np.arange(rows, dtype=np.int32))
            # Pre-fill the other 3 ranks' packets in our mailbox (rank's own mail).
            sent = {r: packets(np.full(rows, -1e3), np.full(rows, r * QUARTER)) for r in range(4) if r != rank}
            ready_np = np.concatenate([make_box(0, sent), make_box(0, sent)])[: 2320 // 4].view(np.uint8)
            mails_o = [mk(ready_np.copy() if r == rank else np.zeros(2320, np.uint8)) for r in range(4)]
            mails_b = [mk(ready_np.copy() if r == rank else np.zeros(2320, np.uint8)) for r in range(4)]
            cnt_o, cnt_b = mk(np.zeros(5, np.uint32)), mk(np.zeros(5, np.uint32))
            st_o, st_b = mk(np.zeros(1, np.uint32)), mk(np.zeros(1, np.uint32))
            tok_o, tok_b = mk(np.full(rows, 5, np.uint64)), mk(np.full(rows, 5, np.uint64))
            kept_o, kept_b = mk(np.zeros(1, np.int32)), mk(np.zeros(1, np.int32))
            rep_o, rep_b = mk(np.full(14, -77, np.int32)), mk(np.full(14, -77, np.int32))
            fol_o, fol_b = mk(np.full(8, -66, np.int32)), mk(np.full(8, -66, np.int32))
            noi_o, noi_b = mk(np.full(5, -55, np.int32)), mk(np.full(5, -55, np.int32))

            ck_o, ck_b = mk(np.full(1, -1, np.int32)), mk(np.full(1, -1, np.int32))
            cp_o, cp_b = mk(np.full(rows, 99, np.uint64)), mk(np.full(rows, 99, np.uint64))
            ca_o, ca_b = mk(np.full((rows, 64), 3.0, np.float32)), mk(np.full((rows, 64), 3.0, np.float32))
            car_o = mk(np.full((22, 3), 9, np.int32))
            clr_b = mk(np.full(4162, 9, np.int32))

            base.door(
                "spark_sift",
                status=st_b, rank=rank, rows=rows,
                mail0=mails_b[0], mail1=mails_b[1], mail2=mails_b[2], mail3=mails_b[3],
                input=w6_r, rough=rough_r, words=words_r, miss=miss_r,
                temperature=temp_r, key=key_r, positions=pos_r, drafts=drafts_r,
                counts=cnt_b, room=work_b, tokens=tok_b, kept=kept_b,
            )()
            base.door(
                "spark_confirm",
                rows=rows, meta=meta_r, kept=kept_b, tokens=tok_b,
                report=rep_b, following=fol_b, noise=noi_b,
            )()
            if with_ctx:
                base.door(
                    "spark_stamp",
                    rows=rows, meta=meta_r, following=fol_b,
                    kept=ck_b, positions=cp_b, angles=ca_b, clear=clr_b,
                )()

            ours.door(
                "spark_sift_confirm",
                status=st_o, rank=rank, rows=rows,
                mail0=mails_o[0], mail1=mails_o[1], mail2=mails_o[2], mail3=mails_o[3],
                input=w6_r, rough=rough_r, words=words_r, miss=miss_r,
                temperature=temp_r, key=key_r, positions=pos_r, drafts=drafts_r,
                counts=cnt_o, room=work_o, tokens=tok_o, kept=kept_o,
                meta=meta_r, report=rep_o, following=fol_o, noise=noi_o,
                ctx_kept=ck_o if with_ctx else None,
                ctx_positions=cp_o if with_ctx else None,
                ctx_angles=ca_o if with_ctx else None,
                ctx_arrived=car_o if with_ctx else None,
            )()
            card.wait()
            assert int(st_o.get()[0]) == 0 and int(st_b.get()[0]) == 0
            tag = f"sift_confirm rows={rows} T={temp} ctx={with_ctx} rank={rank}"
            # room is internal sift scratch overwritten before use and never read after sift_confirm.
            assert_same_bytes(f"{tag} counts", cnt_o.get(), cnt_b.get())
            assert_same_bytes(f"{tag} tokens", tok_o.get(), tok_b.get())
            assert_same_bytes(f"{tag} kept", kept_o.get(), kept_b.get())
            assert_same_bytes(f"{tag} report", rep_o.get(), rep_b.get())
            assert_same_bytes(f"{tag} following", fol_o.get(), fol_b.get())
            assert_same_bytes(f"{tag} noise", noi_o.get(), noi_b.get())
            if with_ctx:
                assert_same_bytes(f"{tag} ctx_kept", ck_o.get(), ck_b.get())
                assert_same_bytes(f"{tag} ctx_positions", cp_o.get(), cp_b.get())
                assert_same_bytes(f"{tag} ctx_angles", ca_o.get(), ca_b.get())
                assert_same_bytes(f"{tag} ctx_arrived", car_o.get().reshape(-1), clr_b.get()[:66])
            for r in range(4):
                assert_same_bytes(f"{tag} mail[{r}]", mails_o[r].get(), mails_b[r].get())

        print("PASS  1C spark_sift_confirm: bit-for-bit == base sift+confirm+stamp (T=0/0.7, rows=1..6, with/without ctx)", flush=True)

        if do_times:
            n_layers = 6
            rows = 6
            meta_r = mk(np.array([1, 5000, 0, 0, 111, 222, 0, rows], np.int32))
            pos_r = mk(np.arange(5000, 5006, dtype=np.uint64))
            temp_r = mk(np.array([0.0], np.float32))
            key_r = mk(np.array([0], np.uint64))
            drafts_r = mk(np.arange(rows, dtype=np.int32))
            # Use realistic floor (close to best rough score so ~30-200 open words).
            rough_np = rough_r.get().astype(np.float32)
            top_v = rough_np.max(axis=1) - 0.1
            sent = {r: packets(top_v, np.full(rows, r * QUARTER)) for r in range(1, 4)}
            ready_r = mk(np.concatenate([make_box(0, sent), make_box(0, sent)])[: 2320 // 4].view(np.uint8))
            blank_r = mk(np.zeros(5, np.uint32))
            mails = [mk(np.zeros(2320, np.uint8)) for _ in range(4)]
            cnt_w = mk(np.zeros(5, np.uint32))
            st_w = mk(np.zeros(1, np.uint32))
            tok_w = mk(np.zeros(rows, np.uint64))
            kept_w = mk(np.zeros(1, np.int32))
            rep_w = mk(np.zeros(14, np.int32))
            fol_w = mk(np.zeros(8, np.int32))
            noi_w = mk(np.zeros(5, np.int32))
            ck_w = mk(np.zeros(1, np.int32))
            cp_w = mk(np.zeros(rows, np.uint64))
            ca_w = mk(np.zeros((rows, 64), np.float32))
            car_w = mk(np.zeros((22, 3), np.int32))
            clr_w = mk(np.zeros(4162, np.int32))

            def refill() -> None:
                card("cuMemcpyDtoDAsync_v2", C.c_uint64(mails[0].at), C.c_uint64(ready_r.at), C.c_size_t(2320), card.queue)
                card("cuMemcpyDtoDAsync_v2", C.c_uint64(cnt_w.at), C.c_uint64(blank_r.at), C.c_size_t(20), card.queue)

            gr, er = build_graph(card, [refill] * n_layers)
            run_r = lambda: card("cuGraphLaunch", er, card.queue)  # noqa: E731
            for _ in range(20):
                run_r()
            card.wait()
            refill_us = statistics.median(card.microseconds(run_r, 20) / n_layers for _ in range(8))
            card("cuGraphExecDestroy", er)
            card("cuGraphDestroy", gr)

            old_c: list[Callable[[], None]] = []
            new_c: list[Callable[[], None]] = []
            for _ in range(n_layers):
                old_c.append(refill)
                old_c.append(base.door(
                    "spark_sift",
                    status=st_w, rank=0, rows=rows,
                    mail0=mails[0], mail1=mails[1], mail2=mails[2], mail3=mails[3],
                    input=w6_r, rough=rough_r, words=words_r, miss=miss_r,
                    temperature=temp_r, key=key_r, positions=pos_r, drafts=drafts_r,
                    counts=cnt_w, room=work_b, tokens=tok_w, kept=kept_w,
                ))
                old_c.append(base.door("spark_confirm", rows=rows, meta=meta_r, kept=kept_w, tokens=tok_w,
                                       report=rep_w, following=fol_w, noise=noi_w))
                old_c.append(base.door("spark_stamp", rows=rows, meta=meta_r, following=fol_w,
                                       kept=ck_w, positions=cp_w, angles=ca_w, clear=clr_w))
                new_c.append(refill)
                new_c.append(ours.door(
                    "spark_sift_confirm",
                    status=st_w, rank=0, rows=rows,
                    mail0=mails[0], mail1=mails[1], mail2=mails[2], mail3=mails[3],
                    input=w6_r, rough=rough_r, words=words_r, miss=miss_r,
                    temperature=temp_r, key=key_r, positions=pos_r, drafts=drafts_r,
                    counts=cnt_w, room=work_o, tokens=tok_w, kept=kept_w,
                    meta=meta_r, report=rep_w, following=fol_w, noise=noi_w,
                    ctx_kept=ck_w, ctx_positions=cp_w, ctx_angles=ca_w, ctx_arrived=car_w,
                ))
            time_pair(card, f"1C sift+confirm+stamp -> sift_confirm (6L, -{refill_us:.2f}us mail)", old_c, new_c, n_layers, reps=25, laps=12, subtract_us=refill_us)
    finally:
        for r in rooms:
            r.free()


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("usage: spark_head_bench.py LIB_DIR [--times]")
    lib_dir = Path(sys.argv[1]).resolve()
    do_times = "--times" in sys.argv[2:]
    base_dir = (lib_dir.parents[1] / "base" / lib_dir.name).resolve()
    assert base_dir.is_dir() and base_dir != lib_dir, f"base lib required at {base_dir}"

    card = Card(0)
    print(f"GPU: {card.name} | lib={lib_dir} | base={base_dir}", flush=True)
    ours = Kind(card, lib_dir, "draft")
    base = open_base(card, base_dir, "draft", ours.forms)
    assert ours.lib._handle != base.lib._handle
    rng = np.random.default_rng(2029)

    words_r, panel_r, miss_r = make_panel_and_words(card, base, rng)
    try:
        check_scan(card, ours, base, panel_r, rng, do_times)
        check_flat_head(card, ours, base, rng, do_times)
        check_sift_confirm(card, ours, base, words_r, panel_r, miss_r, rng, do_times)
    finally:
        words_r.free()
        panel_r.free()
        miss_r.free()
    print("ALL HELD", flush=True)


if __name__ == "__main__":
    main()
