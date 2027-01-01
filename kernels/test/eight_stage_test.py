# SPDX-License-Identifier: Apache-2.0
"""Check links_stage_eight (multi-chat 1..4 chats, up to 8 rows) and links_receipt_multi (2..4 chats) on one card.

Usage: python3 kernels/test/eight_stage_test.py LIBDIR
"""
from __future__ import annotations

from pathlib import Path
import struct
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from card import Card, Kind, Room  # noqa: E402


def crc32c_sw(data: bytes) -> int:
    crc = 0xFFFFFFFF
    for b in data:
        crc ^= b
        for _ in range(8):
            crc = (crc >> 1) ^ (0x82F63B78 if (crc & 1) else 0)
    return (~crc) & 0xFFFFFFFF


def test_stage_eight(card: Card, links: Kind, rng: np.random.Generator) -> None:
    stride = 65536
    box_bytes = 256 + 6 * stride
    boxes = [Room(card, np.zeros(box_bytes, np.uint8)) for _ in range(4)]

    cases = [
        # (row_counts, with_mirror, with_chosen)
        ([4, 4], False, False),
        ([4, 4], True, False),
        ([4, 4], True, True),
        ([3, 3, 2], True, True),
        ([2, 2, 2, 2], True, True),
        ([5, 1, 2], True, False),
    ]
    groups = 1024
    for counts, with_mirror, with_chosen in cases:
        chats = len(counts)
        rows = sum(counts)
        firsts = [100 + 71 * c for c in range(chats)]
        metas_h = [
            np.array([1, firsts[c], 0x10203040 + c, 0x50607080, 99, 0, c, counts[c]], np.uint32)
            for c in range(chats)
        ]
        metas = [Room(card, m) for m in metas_h]
        want_metas_crc = crc32c_sw(b"".join(m.tobytes() for m in metas_h))
        wide_h = rng.standard_normal((rows, 4, 5120)).astype(np.float32)
        pre_h = rng.standard_normal((rows, 4)).astype(np.float32)
        mirrors_h = [rng.integers(0, 256, size=(groups, 356), dtype=np.uint8) for _ in range(chats)]
        blocks_h = rng.integers(0, 1_000_000, size=(rows, 2048), dtype=np.int32)
        chosen_h = rng.integers(0, 1_000_000, size=(rows, 512), dtype=np.int32)

        wide_r = Room(card, wide_h)
        pre_r = Room(card, pre_h)
        mirrors_r = [Room(card, m) for m in mirrors_h]
        blocks_r = Room(card, blocks_h)
        chosen_r = Room(card, chosen_h)

        wide_b = wide_h.tobytes()
        pre_b = pre_h.tobytes()
        mirror_b = b"".join(mirrors_h[c][firsts[c] : firsts[c] + counts[c]].tobytes() for c in range(chats))
        blocks_b = blocks_h.tobytes()
        chosen_b = chosen_h.tobytes()

        rs = counts + [0] * (4 - chats)
        ms = metas + [None] * (4 - chats)
        mirs = (mirrors_r + [None] * (4 - chats)) if with_mirror else [None] * 4

        for rank in range(4):
            rail_r = Room(card, np.zeros(64 + rows * 23133, np.uint8))
            checks_r = Room(card, np.zeros((rows * 23133 + 4095) // 4096 + 256, np.uint32))
            links.door(
                "stage_eight",
                rank=rank, peer=(8 if with_mirror else 4) + rank, stride=stride,
                box0=boxes[0], box1=boxes[1], box2=boxes[2], box3=boxes[3],
                rows=rows, chats=chats, send=1, groups=groups,
                rows0=rs[0], rows1=rs[1], rows2=rs[2], rows3=rs[3],
                meta0=ms[0], meta1=ms[1], meta2=ms[2], meta3=ms[3],
                rail=rail_r, checks=checks_r,
                wide=wide_r, pre=pre_r,
                mirror0=mirs[0], mirror1=mirs[1], mirror2=mirs[2], mirror3=mirs[3],
                blocks=blocks_r if with_mirror else None,
                chosen=chosen_r if with_chosen else None,
            )()
            card.wait()
            raw = rail_r.get().tobytes()
            state, lo, hi, slot, f0, r0, crc, kind, lane, piece, high, metas_crc = struct.unpack("<12I", raw[:48])
            assert state == 1, f"expected Ready(1), got {state}"
            assert (lo, hi, slot, f0, r0, lane, piece, high) == (0x10203040, 0x50607080, 0, firsts[0], rows, rank, 99, 0)
            assert metas_crc == want_metas_crc, f"metas_crc={metas_crc:#x}, want {want_metas_crc:#x}"
            want_kind = 1 | (int(with_mirror) << 1) | (1 << 2) | (int(with_chosen) << 3) | ((chats - 1) << 4)
            assert kind == want_kind, f"kind={kind:#x}, want {want_kind:#x}"
            w_q = rows * 20480
            p_q = rows * 4
            want = wide_b[rank * w_q : (rank + 1) * w_q] + pre_b[rank * p_q : (rank + 1) * p_q]
            if with_mirror:
                m_q = rows * 89
                b_q = rows * 2048
                want += mirror_b[rank * m_q : (rank + 1) * m_q] + blocks_b[rank * b_q : (rank + 1) * b_q]
            if with_chosen:
                c_q = rows * 512
                want += chosen_b[rank * c_q : (rank + 1) * c_q]
            got = raw[64 : 64 + len(want)]
            assert got == want, f"payload mismatch counts={counts} mirror={with_mirror} chosen={with_chosen} rank={rank}"
            assert crc == crc32c_sw(want), f"CRC mismatch counts={counts} rank={rank}"
            rail_r.free(); checks_r.free()

        for r in [*metas, wide_r, pre_r, *mirrors_r, blocks_r, chosen_r]:
            r.free()

    # Swapping two chats (with chat 0 identical) or changing chat 2's meta must be caught by gate8 as Wrong (257).
    counts = [2, 3, 3]
    rows = 8
    firsts = [100, 171, 242]
    metas_h = [
        np.array([1, firsts[c], 0x10203040 + c, 0x50607080, 99, 0, c, counts[c]], np.uint32)
        for c in range(3)
    ]
    metas_r = [Room(card, m) for m in metas_h]
    mutated_h = metas_h[1].copy()
    mutated_h[1] += 1  # change chat 1's first row while keeping chat 0 identical
    mutated_r = Room(card, mutated_h)
    wide_r = Room(card, np.zeros((rows, 4, 5120), np.float32))
    pre_r = Room(card, np.zeros((rows, 4), np.float32))
    for label, recv_metas in (
        ("swap chats 1 and 2 (chat 0 unchanged)", [metas_r[0], metas_r[2], metas_r[1], None]),
        ("mutate chat 1 first row (chat 0 unchanged)", [metas_r[0], mutated_r, metas_r[2], None]),
    ):
        for bx in boxes:
            bx.put(np.zeros(box_bytes, np.uint8))
        rail_r = Room(card, np.zeros(64 + rows * 23133, np.uint8))
        checks_r = Room(card, np.zeros((rows * 23133 + 4095) // 4096 + 256, np.uint32))
        links.door(
            "stage_eight",
            rank=0, peer=4, stride=stride,
            box0=boxes[0], box1=boxes[1], box2=boxes[2], box3=boxes[3],
            rows=rows, chats=3, send=1, groups=groups,
            rows0=2, rows1=3, rows2=3, rows3=0,
            meta0=metas_r[0], meta1=metas_r[1], meta2=metas_r[2], meta3=None,
            rail=rail_r, checks=checks_r, wide=wide_r, pre=pre_r,
            mirror0=None, mirror1=None, mirror2=None, mirror3=None,
            blocks=None, chosen=None,
        )()
        card.wait()
        links.door(
            "stage_eight",
            rank=0, peer=0, stride=stride,
            box0=boxes[0], box1=boxes[1], box2=boxes[2], box3=boxes[3],
            rows=rows, chats=3, send=0, groups=groups,
            rows0=2, rows1=3, rows2=3, rows3=0,
            meta0=recv_metas[0], meta1=recv_metas[1], meta2=recv_metas[2], meta3=recv_metas[3],
            rail=rail_r, checks=checks_r, wide=wide_r, pre=pre_r,
            mirror0=None, mirror1=None, mirror2=None, mirror3=None,
            blocks=None, chosen=None,
        )()
        card.wait()
        fault = struct.unpack("<I", boxes[0].get().tobytes()[:4])[0]
        state = struct.unpack("<I", rail_r.get().tobytes()[:4])[0]
        assert fault == 257, f"stage_eight {label}: expected Wrong(257), got fault={fault}"
        assert state == 2, f"stage_eight {label}: expected Broken(2), got state={state}"
        rail_r.free(); checks_r.free()
    for r in (*metas_r, mutated_r, wide_r, pre_r):
        r.free()
    for bx in boxes:
        bx.put(np.zeros(box_bytes, np.uint8))

    # Refusal check: mismatched sum of rows
    meta_r = Room(card, np.array([1, 0, 1, 0, 1, 0, 0, 3], np.uint32))
    rail_r = Room(card, np.zeros(64 + 8 * 23133, np.uint8))
    checks_r = Room(card, np.zeros(512, np.uint32))
    wide_r = Room(card, np.zeros((7, 4, 5120), np.float32))
    pre_r = Room(card, np.zeros((7, 4), np.float32))
    try:
        links.door(
            "stage_eight",
            rank=0, peer=4, stride=stride,
            box0=boxes[0], box1=boxes[1], box2=boxes[2], box3=boxes[3],
            rows=7, chats=2, send=1, groups=groups,
            rows0=3, rows1=3, rows2=0, rows3=0,
            meta0=meta_r, meta1=meta_r, meta2=None, meta3=None,
            rail=rail_r, checks=checks_r, wide=wide_r, pre=pre_r,
            mirror0=None, mirror1=None, mirror2=None, mirror3=None,
            blocks=None, chosen=None,
        )()
    except RuntimeError:
        pass
    else:
        raise AssertionError("stage_eight accepted sum(rows_c) != rows")
    for r in (*boxes, meta_r, rail_r, checks_r, wide_r, pre_r):
        r.free()


def test_receipt_multi(card: Card, links: Kind, rng: np.random.Generator) -> None:
    for chats in (2, 3, 4):
        piece_lo, piece_hi = 0x12345678, 0x00000005
        metas_h = [
            np.array([1, 10 + 7 * c, 0x2000 + c, 0x3000, piece_lo, piece_hi, c, 2], np.uint32)
            for c in range(chats)
        ]
        metas_r = [Room(card, m) for m in metas_h]
        ms = metas_r + [None] * (4 - chats)
        want_metas_crc = crc32c_sw(b"".join(m.tobytes() for m in metas_h))
        status_r = Room(card, np.zeros(4, np.uint32))
        rail_r = Room(card, np.zeros(256, np.uint8))
        report_h = rng.integers(0, 100000, size=(chats, 14), dtype=np.int32)
        for c in range(chats):
            report_h[c, 0] = np.int32(piece_lo)
            report_h[c, 1] = np.int32(piece_hi)
            report_h[c, 2] = np.int32(1 + (c % 3))
        send_rep_r = Room(card, report_h)
        recv_rep_r = Room(card, np.zeros_like(report_h))

        # Send P -> host rail
        links.door(
            "receipt_multi", send=1, peer=0, chats=chats,
            meta0=ms[0], meta1=ms[1], meta2=ms[2], meta3=ms[3],
            rail=rail_r, report=send_rep_r, status=status_r,
        )()
        card.wait()
        assert int(status_r.get()[0]) == 0
        raw = rail_r.get().tobytes()
        state, crc, got_chats, metas_crc = struct.unpack("<4I", raw[:16])
        assert (state, got_chats, metas_crc) == (1, chats, want_metas_crc)
        payload = report_h.tobytes()
        assert raw[16 : 16 + len(payload)] == payload
        assert crc == crc32c_sw(payload)

        # Receive host rail -> X report
        links.door(
            "receipt_multi", send=0, peer=8, chats=chats,
            meta0=ms[0], meta1=ms[1], meta2=ms[2], meta3=ms[3],
            rail=rail_r, report=recv_rep_r, status=status_r,
        )()
        card.wait()
        assert int(status_r.get()[0]) == 0
        assert np.array_equal(recv_rep_r.get(), report_h)
        assert struct.unpack("<I", rail_r.get().tobytes()[:4])[0] == 0  # Empty again

        # Swapping two chats (chats 1 and 2 when chats >= 3, so chat 0 is unchanged!) must fail with Wrong (257).
        links.door(
            "receipt_multi", send=1, peer=0, chats=chats,
            meta0=ms[0], meta1=ms[1], meta2=ms[2], meta3=ms[3],
            rail=rail_r, report=send_rep_r, status=status_r,
        )()
        card.wait()
        swapped = list(ms)
        a, b = (1, 2) if chats >= 3 else (0, 1)
        swapped[a], swapped[b] = swapped[b], swapped[a]
        links.door(
            "receipt_multi", send=0, peer=8, chats=chats,
            meta0=swapped[0], meta1=swapped[1], meta2=swapped[2], meta3=swapped[3],
            rail=rail_r, report=recv_rep_r, status=status_r,
        )()
        card.wait()
        assert int(status_r.get()[0]) == 257, f"receipt_multi chats={chats} swap: expected Wrong(257), got {status_r.get()}"
        assert struct.unpack("<I", rail_r.get().tobytes()[:4])[0] == 2  # Broken

        for r in (*metas_r, status_r, rail_r, send_rep_r, recv_rep_r):
            r.free()


def main() -> None:
    libdir = Path(sys.argv[1])
    card = Card(0)
    links = Kind(card, libdir, "links")
    rng = np.random.default_rng(20261231)
    test_stage_eight(card, links, rng)
    test_receipt_multi(card, links, rng)
    print("PASS links_stage_eight (2..4 chats, 8 rows, mirror/blocks/chosen, CRC32C) and links_receipt_multi (2..4 chats)")


if __name__ == "__main__":
    main()
