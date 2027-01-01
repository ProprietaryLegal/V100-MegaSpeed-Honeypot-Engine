# SPDX-License-Identifier: Apache-2.0
"""Check links_stage with and without optional chosen index blocks on one card.

Usage: python3 kernels/test/stage_chosen_test.py LIBDIR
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


def main() -> None:
    libdir = Path(sys.argv[1])
    card = Card(0)
    links = Kind(card, libdir, "links")
    rng = np.random.default_rng(20261231)

    stride = 65536
    box_bytes = 256 + 6 * stride
    boxes = [Room(card, np.zeros(box_bytes, np.uint8)) for _ in range(4)]

    for rows, turn in ((1, True), (6, True), (7, True), (8, True), (17, False)):
        groups = 1024
        first = 123
        meta = Room(card, np.array([1, first, 0x11223344, 0x55667788, 7, 0, 2, rows], np.uint32))
        wide_h = rng.standard_normal((rows, 4, 5120)).astype(np.float32)
        pre_h = rng.standard_normal((rows, 4)).astype(np.float32)
        mirror_h = rng.integers(0, 256, size=(groups, 356), dtype=np.uint8)
        blocks_h = rng.integers(0, 1_000_000, size=(rows, 2048), dtype=np.int32)
        chosen_h = rng.integers(0, 1_000_000, size=(rows, 512), dtype=np.int32)

        wide_r = Room(card, wide_h)
        pre_r = Room(card, pre_h)
        mirror_r = Room(card, mirror_h)
        blocks_r = Room(card, blocks_h)
        chosen_r = Room(card, chosen_h)

        wide_b = wide_h.tobytes()
        pre_b = pre_h.tobytes()
        mirror_b = mirror_h[first : first + rows].tobytes()
        blocks_b = blocks_h.tobytes()
        chosen_b = chosen_h.tobytes()

        for rank in range(4):
            # 1. links_stage with chosen: verify header, CRC32C, kind bit 3, and all 5 quarter payloads.
            rail_bytes = 64 + rows * 23133
            rail_r = Room(card, np.zeros(rail_bytes, np.uint8))
            checks_r = Room(card, np.zeros((rows * 23133 + 4095) // 4096 + 256, np.uint32))
            links.door(
                "stage",
                rank=rank, peer=8 + rank, stride=stride,
                box0=boxes[0], box1=boxes[1], box2=boxes[2], box3=boxes[3],
                rows=rows, send=1, turn=turn, groups=groups,
                meta=meta, rail=rail_r, checks=checks_r,
                wide=wide_r, pre=pre_r, mirror=mirror_r, blocks=blocks_r, chosen=chosen_r,
            )()
            card.wait()
            raw = rail_r.get().tobytes()
            state, lo, hi, slot, f0, r0, crc, kind, lane, piece, high = struct.unpack("<11I", raw[:44])
            assert state == 1, f"expected Ready(1), got {state}"
            assert (lo, hi, slot, f0, r0, lane, piece, high) == (0x11223344, 0x55667788, 2, first, rows, rank, 7, 0)
            want_kind = 1 | 2 | (int(turn) << 2) | 8
            assert kind == want_kind, f"kind={kind}, want {want_kind}"
            w_q = rows * 20480
            p_q = rows * 4
            m_q = rows * 89
            b_q = rows * 2048
            c_q = rows * 512
            want_payload = (
                wide_b[rank * w_q : (rank + 1) * w_q]
                + pre_b[rank * p_q : (rank + 1) * p_q]
                + mirror_b[rank * m_q : (rank + 1) * m_q]
                + blocks_b[rank * b_q : (rank + 1) * b_q]
                + chosen_b[rank * c_q : (rank + 1) * c_q]
            )
            got_payload = raw[64 : 64 + len(want_payload)]
            assert got_payload == want_payload, f"payload mismatch rows={rows} rank={rank}"
            assert crc == crc32c_sw(want_payload), f"CRC mismatch: got {crc:#x}, want {crc32c_sw(want_payload):#x}"

            # 2. links_stage without chosen: verify exact 22621 bytes/row and kind without bit 3.
            rail2_r = Room(card, np.zeros(64 + rows * 23133, np.uint8))
            checks2_r = Room(card, np.zeros((rows * 23133 + 4095) // 4096 + 256, np.uint32))
            links.door(
                "stage",
                rank=rank, peer=8 + rank, stride=stride,
                box0=boxes[0], box1=boxes[1], box2=boxes[2], box3=boxes[3],
                rows=rows, send=1, turn=turn, groups=groups,
                meta=meta, rail=rail2_r, checks=checks2_r,
                wide=wide_r, pre=pre_r, mirror=mirror_r, blocks=blocks_r, chosen=None,
            )()
            card.wait()
            raw2 = rail2_r.get().tobytes()
            hdr2 = struct.unpack("<11I", raw2[:44])
            assert hdr2[0] == 1 and hdr2[7] == (1 | 2 | (int(turn) << 2))
            want2 = want_payload[: rows * 22621]
            assert raw2[64 : 64 + len(want2)] == want2
            assert hdr2[6] == crc32c_sw(want2)

        # 3. Mirror-only on stage (chosen=None, wide=None, pre=None, blocks=None) works cleanly.
        if not turn:
            rail3_r = Room(card, np.zeros(64 + rows * 23133, np.uint8))
            checks3_r = Room(card, np.zeros((rows * 23133 + 4095) // 4096 + 256, np.uint32))
            links.door(
                "stage",
                rank=0, peer=8, stride=stride,
                box0=boxes[0], box1=boxes[1], box2=boxes[2], box3=boxes[3],
                rows=rows, send=1, turn=False, groups=groups,
                meta=meta, rail=rail3_r, checks=checks3_r,
                wide=None, pre=None, mirror=mirror_r, blocks=None, chosen=None,
            )()
            card.wait()
            raw3 = rail3_r.get().tobytes()
            hdr3 = struct.unpack("<11I", raw3[:44])
            assert hdr3[0] == 1 and hdr3[7] == 2
            assert raw3[64 : 64 + rows * 89] == mirror_b[: rows * 89]
            assert hdr3[6] == crc32c_sw(mirror_b[: rows * 89])

            # 4. chosen without blocks must be refused.
            try:
                links.door(
                    "stage",
                    rank=0, peer=8, stride=stride,
                    box0=boxes[0], box1=boxes[1], box2=boxes[2], box3=boxes[3],
                    rows=rows, send=1, turn=False, groups=groups,
                    meta=meta, rail=rail3_r, checks=checks3_r,
                    wide=None, pre=None, mirror=mirror_r, blocks=None, chosen=chosen_r,
                )()
            except RuntimeError:
                pass
            else:
                raise AssertionError("stage accepted chosen without blocks")

    # 5. turn=True with 9 rows must be refused (cap is 8 rows).
    meta9 = Room(card, np.array([1, 0, 1, 2, 7, 0, 0, 9], np.uint32))
    rail9 = Room(card, np.zeros(64 + 9 * 23133, np.uint8))
    checks9 = Room(card, np.zeros((9 * 23133 + 4095) // 4096 + 256, np.uint32))
    wide9 = Room(card, np.zeros((9, 4, 5120), np.float32))
    pre9 = Room(card, np.zeros((9, 4), np.float32))
    mirror9 = Room(card, np.zeros((16, 356), np.uint8))
    blocks9 = Room(card, np.zeros((9, 2048), np.int32))
    chosen9 = Room(card, np.zeros((9, 512), np.int32))
    for label, chosen_arg in (("without chosen", None), ("with chosen", chosen9)):
        try:
            links.door(
                "stage",
                rank=0, peer=8, stride=stride,
                box0=boxes[0], box1=boxes[1], box2=boxes[2], box3=boxes[3],
                rows=9, send=1, turn=True, groups=16,
                meta=meta9, rail=rail9, checks=checks9,
                wide=wide9, pre=pre9, mirror=mirror9, blocks=blocks9,
                chosen=chosen_arg,
            )()
        except RuntimeError:
            pass
        else:
            raise AssertionError(f"stage ({label}) accepted turn=True with 9 rows")

    print("PASS links_stage (with and without chosen: ranks 0..3, rows 1/6/7/8/17, CRC32C, mirror-only, refusal)")


if __name__ == "__main__":
    main()
