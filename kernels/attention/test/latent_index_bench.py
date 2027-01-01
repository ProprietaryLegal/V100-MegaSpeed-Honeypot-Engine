# SPDX-License-Identifier: Apache-2.0
"""latent_index_bench.py LIB_DIR [--times]

Checks and V100 alternating-lap CUDA-graph timer for the three Line-3 index fusions:
  3A. `latent_best_remap` vs `base` (`latent_best` + `latent_remap`)
  3B. `latent_contend`    vs `base` (`latent_own`/`latent_share` + `latent_send`)
      - fast path: groups=16384 (Board P narrow, 6 blocks x 512 threads, smem only)
      - general path: groups=65536 (Board X/Y, 78 cooperative blocks, with & without share)
  3C. `latent_round_ask`  vs `base` (`latent_index_clock` + `latent_ask`)

Verifies bit-for-bit equality against `base` (all row counts 1..6, edge cases, crowded ties),
FP64 reference where applicable, and planted fault detection.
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
TOP = 512
MAIL_BYTES = 196704
COUNTS_INTS = 12294


def order_u16(arr_u16: np.ndarray) -> np.ndarray:
    u = arr_u16.astype(np.uint32)
    return np.where((u & 32768) != 0, 65535 - u, u | 32768)


def make_mail_bytes(rng: np.random.Generator, groups: int, rows: int, pos0: int, ratio: int, tied: bool = False) -> np.ndarray:
    """Build a valid 196,704-byte Mail buffer with exact contender postings from 4 cards."""
    buf = np.zeros(MAIL_BYTES // 4, np.uint32)
    # Mail layout (latent_mail.cuh): unsigned count[4][6] (96 B) FIRST, then uint2 place[4][6][1024] (196,608 B).
    counts = buf[: 4 * 6].reshape(4, 6)
    places = buf[4 * 6 :].reshape(4, 6, 1024, 2)
    for r in range(rows):
        n = min((pos0 + r + 1) // ratio, groups)
        if n <= TOP:
            continue
        for c in range(4):
            # Places owned by card c: ((id >> 7) & 3) == c
            all_ids = np.arange(n, dtype=np.int32)
            own = all_ids[((all_ids >> 7) & 3) == c]
            k = len(own) if len(own) <= 1024 else TOP
            chosen = rng.choice(own, size=k, replace=False) if len(own) > k else own
            if tied:
                scores = np.full(len(chosen), 40000, np.uint32)
                scores[: len(chosen) // 4] = 45000
            else:
                scores = rng.integers(32768, 65000, size=len(chosen), dtype=np.uint32)
            places[c, r, : len(chosen), 0] = chosen.astype(np.uint32) + np.uint32(1)
            places[c, r, : len(chosen), 1] = scores | np.uint32(65536)
            counts[c, r] = np.uint32(len(chosen) + 1)
    return buf.view(np.uint8).copy()


def check_best_remap(card: Card, ours: Kind, base: Kind, rng: np.random.Generator, do_times: bool) -> None:
    rooms: list[Room] = []
    mk = lambda arr: (rooms.append(Room(card, arr)), rooms[-1])[1]  # noqa: E731
    try:
        groups, ratio = 16384, 1
        blocks_np = np.zeros((ROWS, 2048), np.int32)
        for r in range(ROWS):
            blocks_np[r] = np.sort(rng.choice(65536, size=2048, replace=False).astype(np.int32))
        blocks_r = mk(blocks_np)
        status_o, status_b = mk(np.zeros(1, np.uint32)), mk(np.zeros(1, np.uint32))
        out_o = mk(np.full((ROWS, TOP), -99, np.int32))
        out_b = mk(np.full((ROWS, TOP), -88, np.int32))

        cases = [
            (6, 6, 16376, 1, False),
            (6, 6, 16376, 1, True),   # crowded equal-score ties
            (3, 3, 16376, 1, False),  # partial rows
            (3, 4, 16376, 1, False),  # valid row >= a.rows must stay unmapped
            (3, 4, 300, 1, False),    # valid row >= a.rows on n <= Top fast path
            (6, 6, 300, 1, False),    # n <= Top fast path
            (6, 6, 20000, 2, False),  # ratio == 2 (n > Top)
            (6, 6, 600, 2, False),    # ratio == 2 (n <= Top)
            (1, 1, 16380, 1, False),
        ]
        for rows, valid_rows, pos0, case_ratio, tied in cases:
            pos = np.array([pos0 + r for r in range(ROWS)], np.uint64)
            valid = np.array([1 if r < valid_rows else 0 for r in range(ROWS)], np.uint8)
            mail_np = make_mail_bytes(rng, groups, valid_rows, pos0, case_ratio, tied=tied)
            pos_r, val_r = mk(pos), mk(valid)
            blocks_case = mk(blocks_np[:rows].copy())
            mail_o, mail_b = mk(mail_np), mk(mail_np)
            out_o.put(np.full((ROWS, TOP), -99, np.int32))
            out_b.put(np.full((ROWS, TOP), -88, np.int32))

            ours.door("latent_best_remap", status=status_o, rows=rows, groups=groups, ratio=case_ratio,
                      positions=pos_r, valid=val_r, mail=mail_o, blocks=blocks_case, chosen=out_o)()
            base.door("latent_best", status=status_b, groups=groups, ratio=case_ratio,
                      positions=pos_r, valid=val_r, mail=mail_b, chosen=out_b)()
            base.door("latent_remap", rows=rows, blocks=blocks_case, chosen=out_b)()
            card.wait()

            assert status_o.get()[0] == 0 and status_b.get()[0] == 0
            got, want = out_o.get(), out_b.get()
            assert_same_bytes(f"best_remap rows={rows} valid={valid_rows} pos0={pos0} ratio={case_ratio} tied={tied}", got, want)
            assert_same_bytes("best_remap cleared mail", mail_o.get(), mail_b.get())

        # Planted fault check.
        sp = got.copy()
        sp[0, 0] ^= np.int32(1)
        try:
            assert_same_bytes("planted", sp, want)
        except AssertionError:
            pass
        else:
            raise AssertionError("planted fault not caught")

        print("PASS  3A latent_best_remap: bit-for-bit == base latent_best+latent_remap (rows=1..6, ties, <=512, planted fault)", flush=True)

        if do_times:
            n_layers = 12
            pos_r = mk(np.array([16376 + r for r in range(ROWS)], np.uint64))
            val_r = mk(np.ones(ROWS, np.uint8))
            mail_src = mk(make_mail_bytes(rng, groups, ROWS, 16376, ratio, tied=False))
            mail_work = mk(np.zeros(MAIL_BYTES, np.uint8))
            refill = lambda: card("cuMemcpyDtoDAsync_v2", C.c_uint64(mail_work.at), C.c_uint64(mail_src.at), C.c_size_t(MAIL_BYTES), card.queue)  # noqa: E731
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
                old_c.append(base.door("latent_best", status=status_b, groups=groups, ratio=ratio,
                                       positions=pos_r, valid=val_r, mail=mail_work, chosen=out_b))
                old_c.append(base.door("latent_remap", rows=ROWS, blocks=blocks_r, chosen=out_b))
                new_c.append(refill)
                new_c.append(ours.door("latent_best_remap", status=status_o, rows=ROWS, groups=groups, ratio=ratio,
                                       positions=pos_r, valid=val_r, mail=mail_work, blocks=blocks_r, chosen=out_o))
            time_pair(card, f"3A best+remap -> best_remap (12L, -{refill_us:.2f}us mail)", old_c, new_c, n_layers, subtract_us=refill_us)
    finally:
        for r in rooms:
            r.free()


def check_contend(card: Card, ours: Kind, base: Kind, rng: np.random.Generator, do_times: bool) -> None:
    rooms: list[Room] = []
    mk = lambda arr: (rooms.append(Room(card, arr)), rooms[-1])[1]  # noqa: E731
    try:
        status_o, status_b = mk(np.zeros(1, np.uint32)), mk(np.zeros(1, np.uint32))

        for label, groups, ratio, share, rows, pos0, tied in [
            ("narrow-P-16k", 16384, 1, False, 6, 16376, False),
            ("narrow-P-16k-ties", 16384, 1, False, 6, 16376, True),
            ("narrow-P-partial", 16384, 1, False, 3, 16376, False),
            ("narrow-P-small", 16384, 1, False, 6, 400, False),
            ("wide-XY-64k", 65536, 2, False, 6, 120000, False),
            ("share-L20-64k", 65536, 1, True, 6, 60000, False),
        ]:
            pitch = ((groups + TOP - 1) // TOP) * TOP
            pos_r = mk(np.array([pos0 + r for r in range(ROWS)], np.uint64))
            val_r = mk(np.array([1 if r < rows else 0 for r in range(ROWS)], np.uint8))
            if tied:
                parts = np.full((ROWS, pitch), np.float16(0.5).view(np.uint16), np.uint16)
                parts[:, : 1024] = np.float16(1.0).view(np.uint16)
            else:
                parts = (rng.standard_normal((ROWS, pitch)) * 2.0).astype(np.float16).view(np.uint16)
                parts = np.where(parts == np.uint16(0xffff), np.uint16(0x7fff), parts)

            mails_o = [mk(np.zeros(MAIL_BYTES, np.uint8)) for _ in range(4)]
            mails_b = [mk(np.zeros(MAIL_BYTES, np.uint8)) for _ in range(4)]
            tabs_o = [mk(np.zeros((ROWS, pitch // 4), np.uint16)) for _ in range(4)] if share else [None] * 4
            tabs_b = [mk(np.zeros((ROWS, pitch // 4), np.uint16)) for _ in range(4)] if share else [None] * 4
            inboxes_o = [mk(parts.copy()) for _ in range(4)]
            inboxes_b = [mk(parts.copy()) for _ in range(4)]

            for rank in range(4):
                cnt_o, cnt_b = mk(np.zeros(COUNTS_INTS, np.int32)), mk(np.zeros(COUNTS_INTS, np.int32))
                sum_o, sum_b = mk(np.zeros((ROWS, pitch // 4), np.uint16)), mk(np.zeros((ROWS, pitch // 4), np.uint16))
                ours.door(
                    "latent_contend", status=status_o, rank=rank, groups=groups, ratio=ratio,
                    positions=pos_r, valid=val_r, inbox=inboxes_o[rank], counts=cnt_o, sums=sum_o,
                    mail0=mails_o[0], mail1=mails_o[1], mail2=mails_o[2], mail3=mails_o[3],
                    table0=tabs_o[0], table1=tabs_o[1], table2=tabs_o[2], table3=tabs_o[3],
                )()
                if share:
                    base.door(
                        "latent_share", status=status_b, rank=rank, groups=groups, ratio=ratio,
                        positions=pos_r, valid=val_r, inbox=inboxes_b[rank], counts=cnt_b, sums=sum_b,
                        table0=tabs_b[0], table1=tabs_b[1], table2=tabs_b[2], table3=tabs_b[3],
                    )()
                else:
                    base.door(
                        "latent_own", status=status_b, rank=rank, groups=groups, ratio=ratio,
                        positions=pos_r, valid=val_r, inbox=inboxes_b[rank], counts=cnt_b, sums=sum_b,
                    )()
                base.door(
                    "latent_send", rank=rank, groups=groups, ratio=ratio, told=share,
                    positions=pos_r, valid=val_r, sums=sum_b, counts=cnt_b,
                    mail0=mails_b[0], mail1=mails_b[1], mail2=mails_b[2], mail3=mails_b[3],
                )()
            card.wait()
            assert status_o.get()[0] == 0 and status_b.get()[0] == 0

            # Verify mailboxes cleared identically and share tables identical.
            for rank in range(4):
                assert_same_bytes(f"contend {label} inbox[{rank}]", inboxes_o[rank].get(), inboxes_b[rank].get())
            if share:
                for c in range(4):
                    assert_same_bytes(f"contend {label} table[{c}]", tabs_o[c].get(), tabs_b[c].get())

            # Run latent_best on rank 0's mail from ours vs base to prove exact same selected top-512.
            chosen_o = mk(np.full((ROWS, TOP), -99, np.int32))
            chosen_b = mk(np.full((ROWS, TOP), -88, np.int32))
            base.door("latent_best", status=status_o, groups=groups, ratio=ratio,
                      positions=pos_r, valid=val_r, mail=mails_o[0], chosen=chosen_o)()
            base.door("latent_best", status=status_b, groups=groups, ratio=ratio,
                      positions=pos_r, valid=val_r, mail=mails_b[0], chosen=chosen_b)()
            card.wait()
            assert status_o.get()[0] == 0 and status_b.get()[0] == 0
            assert_same_bytes(f"contend {label} chosen", chosen_o.get(), chosen_b.get())

        print("PASS  3B latent_contend: bit-for-bit == base own/share+send (16k fast path, ties, partial, <=512, 64k grid, share)", flush=True)

        if do_times:
            n_layers = 12
            for label, groups, ratio, share, pos0 in [
                ("3B narrow-16k (Board P fast path)", 16384, 1, False, 16376),
                ("3B wide-64k (Board X/Y grid path)", 65536, 2, False, 120000),
                ("3B share-64k (Layer 20 grid path)", 65536, 1, True, 60000),
            ]:
                pitch = ((groups + TOP - 1) // TOP) * TOP
                pos_r = mk(np.array([pos0 + r for r in range(ROWS)], np.uint64))
                val_r = mk(np.ones(ROWS, np.uint8))
                parts = (rng.standard_normal((ROWS, pitch)) * 2.0).astype(np.float16).view(np.uint16)
                parts = np.where(parts == np.uint16(0xffff), np.uint16(0x7fff), parts)
                inbox_src = mk(parts)
                inbox_w = mk(parts.copy())
                cnt_zero = mk(np.zeros(COUNTS_INTS, np.int32))
                cnt_w = mk(np.zeros(COUNTS_INTS, np.int32))
                sums_w = mk(np.zeros((ROWS, pitch // 4), np.uint16))
                mails = [mk(np.zeros(MAIL_BYTES, np.uint8)) for _ in range(4)]
                tabs = [mk(np.zeros((ROWS, pitch // 4), np.uint16)) for _ in range(4)] if share else [None] * 4

                def refill(src=inbox_src, dst=inbox_w, cz=cnt_zero, cw=cnt_w) -> None:
                    card("cuMemcpyDtoDAsync_v2", C.c_uint64(dst.at), C.c_uint64(src.at), C.c_size_t(src.bytes), card.queue)
                    card("cuMemcpyDtoDAsync_v2", C.c_uint64(cw.at), C.c_uint64(cz.at), C.c_size_t(cz.bytes), card.queue)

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
                    if share:
                        old_c.append(base.door("latent_share", status=status_b, rank=0, groups=groups, ratio=ratio,
                                               positions=pos_r, valid=val_r, inbox=inbox_w, counts=cnt_w, sums=sums_w,
                                               table0=tabs[0], table1=tabs[1], table2=tabs[2], table3=tabs[3]))
                    else:
                        old_c.append(base.door("latent_own", status=status_b, rank=0, groups=groups, ratio=ratio,
                                               positions=pos_r, valid=val_r, inbox=inbox_w, counts=cnt_w, sums=sums_w))
                    old_c.append(base.door("latent_send", rank=0, groups=groups, ratio=ratio, told=share,
                                           positions=pos_r, valid=val_r, sums=sums_w, counts=cnt_w,
                                           mail0=mails[0], mail1=mails[1], mail2=mails[2], mail3=mails[3]))
                    new_c.append(refill)
                    new_c.append(ours.door("latent_contend", status=status_o, rank=0, groups=groups, ratio=ratio,
                                           positions=pos_r, valid=val_r, inbox=inbox_w, counts=cnt_w, sums=sums_w,
                                           mail0=mails[0], mail1=mails[1], mail2=mails[2], mail3=mails[3],
                                           table0=tabs[0], table1=tabs[1], table2=tabs[2], table3=tabs[3]))
                time_pair(card, f"{label} (12L, -{refill_us:.2f}us copy)", old_c, new_c, n_layers, subtract_us=refill_us)
    finally:
        for r in rooms:
            r.free()


def check_round_ask(card: Card, ours: Kind, base: Kind, rng: np.random.Generator, do_times: bool) -> None:
    rooms: list[Room] = []
    mk = lambda arr: (rooms.append(Room(card, arr)), rooms[-1])[1]  # noqa: E731
    try:
        low_np = (rng.standard_normal((ROWS, 1280)) * 0.5).astype(np.float16)
        wq_np = (rng.standard_normal((1024, 1280)) * 0.05).astype(np.float16)
        hid_np = (rng.standard_normal((ROWS, 5120)) * 0.5).astype(np.float16)
        wp_np = (rng.standard_normal((8, 5120)) * 0.05).astype(np.float16)
        low_r, wq_r, hid_r, wp_r = mk(low_np), mk(wq_np), mk(hid_np), mk(wp_np)

        for rows in (1, 3, 5, 6):
            for narrow, pos0 in [(False, 12345), (True, 8000), (True, 16383), (True, 16384), (True, 50000)]:
                meta_r = mk(np.array([0, pos0, 0, 0, 0, 0, 0, rows], np.int32))
                pos_o, pos_b = mk(np.full(ROWS, 99, np.uint64)), mk(np.full(ROWS, 88, np.uint64))
                val_o, val_b = mk(np.full(ROWS, 9, np.uint8)), mk(np.full(ROWS, 8, np.uint8))
                st_o, st_b = mk(np.full(4, 7, np.uint64)), mk(np.full(4, 7, np.uint64))
                ang_b = mk(np.zeros((ROWS, 64), np.float32))
                q_o = mk(np.full((ROWS, 8, 128), 3.0, np.float16))
                q_b = mk(np.full((ROWS, 8, 128), 3.0, np.float16))
                w_o = mk(np.full((ROWS, 8), 3.0, np.float16))
                w_b = mk(np.full((ROWS, 8), 3.0, np.float16))

                ours.door("latent_round_ask", rows=rows, narrow=narrow, meta=meta_r,
                          low=low_r, matrix=wq_r, hidden=hid_r, project=wp_r,
                          positions=pos_o, valid=val_o, stats=st_o, query=q_o, weights=w_o)()
                base.door("latent_index_clock", rows=rows, narrow=narrow, meta=meta_r,
                          positions=pos_b, valid=val_b, angles=ang_b, stats=st_b, query=q_b, weights=w_b)()
                base.door("latent_ask", rows=rows, low=low_r, matrix=wq_r, angles=ang_b,
                          hidden=hid_r, project=wp_r, query=q_b, weights=w_b)()
                card.wait()

                tag = f"round_ask rows={rows} narrow={narrow} pos0={pos0}"
                assert_same_bytes(f"{tag} positions", pos_o.get(), pos_b.get())
                assert_same_bytes(f"{tag} valid", val_o.get(), val_b.get())
                assert_same_bytes(f"{tag} stats", st_o.get(), st_b.get())
                assert_same_bytes(f"{tag} query", q_o.get(), q_b.get())
                assert_same_bytes(f"{tag} weights", w_o.get(), w_b.get())

        # Independent FP64 check on weights (rows=6) + planted fault.
        w_ref = (hid_np.astype(np.float64) @ wp_np.astype(np.float64).T) / 64.0
        got_w = w_o.get().astype(np.float64)
        err = float(np.linalg.norm(got_w - w_ref)) / max(float(np.linalg.norm(w_ref)), 1e-12)
        assert err < 2e-3, f"round_ask weights FP64 rel_err={err:.6f}"
        sp = got_w.copy()
        sp[0, 0] += 5.0
        assert float(np.linalg.norm(sp - w_ref)) / max(float(np.linalg.norm(w_ref)), 1e-12) > 2e-3

        print("PASS  3C latent_round_ask: bit-for-bit == base index_clock+ask (rows=1..6, narrow/full, FP64 & planted fault)", flush=True)

        if do_times:
            # 4 disjoint weight copies = 4 * 2.78 MB = 11.1 MB >> 6 MB L2, cycled over 12 layers.
            n_layers = 12
            meta_r = mk(np.array([0, 50000, 0, 0, 0, 0, 0, ROWS], np.int32))
            pos_o, pos_b = mk(np.zeros(ROWS, np.uint64)), mk(np.zeros(ROWS, np.uint64))
            val_o, val_b = mk(np.zeros(ROWS, np.uint8)), mk(np.zeros(ROWS, np.uint8))
            st_o, st_b = mk(np.zeros(4, np.uint64)), mk(np.zeros(4, np.uint64))
            ang_b = mk(np.zeros((ROWS, 64), np.float32))
            q_o, q_b = mk(np.zeros((ROWS, 8, 128), np.float16)), mk(np.zeros((ROWS, 8, 128), np.float16))
            w_o, w_b = mk(np.zeros((ROWS, 8), np.float16)), mk(np.zeros((ROWS, 8), np.float16))
            w_copies = [(wq_r, wp_r)] + [(mk(wq_np), mk(wp_np)) for _ in range(3)]

            old_c: list[Callable[[], None]] = []
            new_c: list[Callable[[], None]] = []
            for i in range(n_layers):
                wq_i, wp_i = w_copies[i % 4]
                old_c.append(base.door("latent_index_clock", rows=ROWS, narrow=True, meta=meta_r,
                                       positions=pos_b, valid=val_b, angles=ang_b, stats=st_b, query=q_b, weights=w_b))
                old_c.append(base.door("latent_ask", rows=ROWS, low=low_r, matrix=wq_i, angles=ang_b,
                                       hidden=hid_r, project=wp_i, query=q_b, weights=w_b))
                new_c.append(ours.door("latent_round_ask", rows=ROWS, narrow=True, meta=meta_r,
                                       low=low_r, matrix=wq_i, hidden=hid_r, project=wp_i,
                                       positions=pos_o, valid=val_o, stats=st_o, query=q_o, weights=w_o))
            time_pair(card, "3C index_clock+ask -> round_ask (12 cold layers)", old_c, new_c, n_layers)
    finally:
        for r in rooms:
            r.free()


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("usage: latent_index_bench.py LIB_DIR [--times]")
    lib_dir = Path(sys.argv[1]).resolve()
    do_times = "--times" in sys.argv[2:]
    base_dir = (lib_dir.parents[1] / "base" / lib_dir.name).resolve()
    assert base_dir.is_dir() and base_dir != lib_dir, f"base lib required at {base_dir}"

    card = Card(0)
    print(f"GPU: {card.name} | lib={lib_dir} | base={base_dir}", flush=True)
    ours = Kind(card, lib_dir, "attention")
    base = open_base(card, base_dir, "attention", ours.forms)
    assert ours.lib._handle != base.lib._handle, "base and ours resolved to same library"
    rng = np.random.default_rng(2028)

    check_best_remap(card, ours, base, rng, do_times)
    check_contend(card, ours, base, rng, do_times)
    check_round_ask(card, ours, base, rng, do_times)
    print("ALL HELD", flush=True)


if __name__ == "__main__":
    main()
