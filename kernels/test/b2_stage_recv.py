# SPDX-License-Identifier: Apache-2.0
"""b2_stage_recv.py LIB_DIR

Independent B2 test of `links_stage` (especially the untested receiving half `gather_seal`)
with four boxes and four concurrent streams on one card, comparing `ours` against `base`:
  - normal send+recv (`rows=1,3,6`, with/without mirror, `turn=True/False`)
  - exactly 256 tiles (`rows=51`, wide+pre, `bytes=1,044,684`, `stride=1048576` and `stride=262144`)
  - stride smaller than packet (`rows=6`, `stride=65536 < 135,726`)
  - deliberately damaged packets (payload bit-flip at first/mid/last byte at 34 and 256 tiles,
    header mismatch, `Range` fault, and mid-transfer `publish` fault) and `checks[tiles]` after each.
"""
from __future__ import annotations

import ctypes as C
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "kernels" / "test"))
from card import Card, Kind, NUMBERS, Room  # noqa: E402


def open_base(card: Card, folder: Path, name: str, forms: dict[str, type[C.Structure]]) -> Kind:
    obj = Kind.__new__(Kind)
    obj.card, obj.name, obj.forms = card, name, forms
    obj.lib = C.CDLL(str(folder / f"libhoneypot_{name}.so"))
    obj.why = getattr(obj.lib, f"{name}_why")
    obj.why.restype = C.c_char_p
    obj.said(getattr(obj.lib, f"{name}_open")(card.queue))
    return obj


def assert_same_bytes(what: str, got: np.ndarray, want: np.ndarray) -> None:
    assert got.shape == want.shape and got.dtype == want.dtype, what
    bad = np.flatnonzero(got.reshape(-1).view(np.uint8) != want.reshape(-1).view(np.uint8))
    if len(bad):
        raise AssertionError(f"{what}: {len(bad)} of {got.nbytes} bytes differ, first at {bad[0]}")

H = 5120
POISON_U32 = np.uint32(0xDEADBEEF)
FAULT_WRONG = 257
FAULT_DAMAGE = 258
FAULT_RANGE = 261
STATE_EMPTY = 0
STATE_READY = 1
STATE_BROKEN = 2


def load_stage_forms() -> dict[str, type[C.Structure]]:
    header = (ROOT / "kernels" / "include" / "links_doors.h").read_text()
    m = re.search(r"typedef struct (links_stage)_t \{\n(.*?)\n\} links_stage_t;", header, re.S)
    assert m, "links_stage_t not found in links_doors.h"
    fields = []
    for line in m[2].splitlines():
        fm = re.match(r"\s*(const void\*|void\*|\w+) (\w+)(?:\[(\d+)\])?;", line)
        assert fm, line
        t = NUMBERS[fm[1]]
        fields.append((fm[2], t * int(fm[3]) if fm[3] else t))
    return {"links_stage": type("links_stage", (C.Structure,), {"_fields_": fields})}


def launch_stage(kind: Kind, stream: C.c_void_p, **fields: object) -> None:
    form = kind.forms["links_stage"]
    missing = {f for f, _ in form._fields_} ^ set(fields)
    assert not missing, f"links_stage fields mismatch: {missing}"
    given = form()
    for fname, ftype in form._fields_:
        val = fields[fname]
        setattr(given, fname, val.at if isinstance(val, Room) else val)
    fn = kind.lib.links_stage
    fn.argtypes = [C.c_void_p, C.c_void_p]
    kind.said(fn(C.byref(given), stream))


def make_streams(card: Card, n: int = 4) -> list[C.c_void_p]:
    qs = []
    for _ in range(n):
        q = C.c_void_p()
        card("cuStreamCreate", C.byref(q), 1)  # CU_STREAM_NON_BLOCKING
        qs.append(q)
    return qs


def sync_all(card: Card, streams: list[C.c_void_p]) -> None:
    for q in streams:
        card.wait(q)


def pkt_bytes_tiles(rows: int, with_mirror: bool) -> tuple[int, int]:
    per_row = 20484 + (89 + 2048 if with_mirror else 0)
    b = rows * per_row
    return b, (b + 4095) // 4096


def run_four_rank_case(
    card: Card,
    streams: list[C.c_void_p],
    ours: Kind,
    base: Kind,
    rng: np.random.Generator,
    label: str,
    rows: int,
    with_mirror: bool,
    turn: bool,
    stride: int,
    *,
    corrupt_payload: dict[int, int] | None = None,
    corrupt_header: dict[int, tuple[int, int]] | None = None,
    meta_override: dict[int, tuple[int, int]] | None = None,
    expect_fault: dict[int, int] | None = None,
    expect_state: dict[int, int] | None = None,
    check_zero_counter: bool = True,
) -> None:
    rooms: list[Room] = []
    mk = lambda arr: (rooms.append(Room(card, arr)), rooms[-1])[1]  # noqa: E731
    try:
        pbytes, tiles = pkt_bytes_tiles(rows, with_mirror)
        groups = max(4096, rows + 256)
        first = 100
        rail_sz = 64 + rows * 22621
        chk_sz = ((rows * 22621 + 4095) // 4096) + 256

        # Source data per sending rank (all 4 ranks have the same full tensors, each sends its quarter).
        src_wide = (rng.standard_normal((rows, 4, H)) * 0.5).astype(np.float32)
        src_pre = rng.uniform(0.1, 0.9, size=(rows, 4)).astype(np.float32)
        src_mirror = rng.integers(0, 256, size=(groups, 356), dtype=np.uint8)
        src_blocks = rng.integers(0, 4096, size=(rows, 2048), dtype=np.int32)

        meta_base = np.array([1, first, 11, 22, 33, 44, 0, rows], np.int32)

        def run_one(kind: Kind):
            boxes_tx = [mk(np.zeros(256 + 6 * stride, np.uint8)) for _ in range(4)]
            boxes_rx = [mk(np.zeros(256 + 6 * stride, np.uint8)) for _ in range(4)]
            rails = [mk(np.zeros(rail_sz, np.uint8)) for _ in range(4)]
            chk_tx = [mk(np.full(chk_sz, POISON_U32, np.uint32)) for _ in range(4)]
            chk_rx = [mk(np.full(chk_sz, POISON_U32, np.uint32)) for _ in range(4)]

            sw = mk(src_wide.copy())
            sp = mk(src_pre.copy())
            sm = mk(src_mirror.copy()) if with_mirror else None
            sb = mk(src_blocks.copy()) if with_mirror else None
            meta_tx = mk(meta_base.copy())

            # 1. Send on all 4 ranks (valid packets from sender).
            for r in range(4):
                launch_stage(
                    kind, streams[r],
                    rank=r, peer=4 + r, stride=stride,
                    box0=boxes_tx[0], box1=boxes_tx[1], box2=boxes_tx[2], box3=boxes_tx[3],
                    rows=rows, send=1, turn=turn, groups=groups, meta=meta_tx,
                    rail=rails[r], checks=chk_tx[r],
                    wide=sw, pre=sp, mirror=sm, blocks=sb, chosen=None,
                )
            sync_all(card, streams)

            # Optional deliberate damage to wire packets before receive.
            if corrupt_payload:
                for r, byte_off in corrupt_payload.items():
                    wire = rails[r].get()
                    wire[64 + byte_off] ^= np.uint8(0x01)
                    rails[r].put(wire)
            if corrupt_header:
                for r, (word_idx, delta) in corrupt_header.items():
                    wire = rails[r].get()
                    hdr = wire[:64].view(np.uint32)
                    hdr[word_idx] = np.uint32(int(hdr[word_idx]) + delta)
                    rails[r].put(wire)

            # 2. Receive on all 4 ranks concurrently (4 boxes on 1 card).
            dst_wide = [mk(np.full((rows, 4, H), -9.0, np.float32)) for _ in range(4)]
            dst_pre = [mk(np.full((rows, 4), -9.0, np.float32)) for _ in range(4)]
            dst_mirror = [mk(np.full((groups, 356), 0x5A, np.uint8)) for _ in range(4)] if with_mirror else [None] * 4
            dst_blocks = [mk(np.full((rows, 2048), -7, np.int32)) for _ in range(4)] if with_mirror else [None] * 4
            metas_rx = []
            for r in range(4):
                m_np = meta_base.copy()
                if meta_override and r in meta_override:
                    idx, val = meta_override[r]
                    m_np[idx] = val
                metas_rx.append(mk(m_np))

            for r in range(4):
                launch_stage(
                    kind, streams[r],
                    rank=r, peer=r, stride=stride,
                    box0=boxes_rx[0], box1=boxes_rx[1], box2=boxes_rx[2], box3=boxes_rx[3],
                    rows=rows, send=0, turn=turn, groups=groups, meta=metas_rx[r],
                    rail=rails[r], checks=chk_rx[r],
                    wide=dst_wide[r], pre=dst_pre[r], mirror=dst_mirror[r], blocks=dst_blocks[r], chosen=None,
                )
            sync_all(card, streams)

            return {
                "tx_fault": [int(boxes_tx[r].get()[:4].view(np.uint32)[0]) for r in range(4)],
                "rx_fault": [int(boxes_rx[r].get()[:4].view(np.uint32)[0]) for r in range(4)],
                "rx_resv": [int(boxes_rx[r].get()[4:8].view(np.uint32)[0]) for r in range(4)],
                "rx_gen": [int(boxes_rx[r].get()[8:16].view(np.uint64)[0]) for r in range(4)],
                "rail_state": [int(rails[r].get()[:4].view(np.uint32)[0]) for r in range(4)],
                "chk_tx_slot": [int(chk_tx[r].get()[tiles]) for r in range(4)],
                "chk_rx_slot": [int(chk_rx[r].get()[tiles]) for r in range(4)],
                "wide": [dst_wide[r].get() for r in range(4)],
                "pre": [dst_pre[r].get() for r in range(4)],
                "mirror": [dst_mirror[r].get() if with_mirror else None for r in range(4)],
                "blocks": [dst_blocks[r].get() if with_mirror else None for r in range(4)],
            }

        res_b = run_one(base)
        res_o = run_one(ours)

        assert res_o["tx_fault"] == [0, 0, 0, 0] and res_b["tx_fault"] == [0, 0, 0, 0], f"{label}: tx fault {res_o['tx_fault']} vs {res_b['tx_fault']}"
        assert res_o["rx_fault"] == res_b["rx_fault"], f"{label}: rx fault mismatch ours={res_o['rx_fault']} base={res_b['rx_fault']}"
        assert res_o["rx_resv"] == res_b["rx_resv"], f"{label}: rx peer mismatch ours={res_o['rx_resv']} base={res_b['rx_resv']}"
        assert res_o["rx_gen"] == res_b["rx_gen"], f"{label}: rx gen mismatch ours={res_o['rx_gen']} base={res_b['rx_gen']}"
        assert res_o["rail_state"] == res_b["rail_state"], f"{label}: rail state mismatch ours={res_o['rail_state']} base={res_b['rail_state']}"

        for r in range(4):
            want_f = expect_fault.get(r, 0) if expect_fault else 0
            if want_f >= 0:
                assert res_o["rx_fault"][r] == want_f, f"{label} rank={r}: got fault {res_o['rx_fault'][r]}, want {want_f}"
            else:
                assert res_o["rx_fault"][r] != 0, f"{label} rank={r}: expected nonzero fault, got 0"
            if expect_state and r in expect_state:
                assert res_o["rail_state"][r] == expect_state[r], f"{label} rank={r}: got state {res_o['rail_state'][r]}, want {expect_state[r]}"
            if tiles <= 256:
                assert res_o["chk_tx_slot"][r] == 0, f"{label} rank={r}: tx checks[{tiles}]={res_o['chk_tx_slot'][r]} != 0"
                if check_zero_counter:
                    assert res_o["chk_rx_slot"][r] == 0, f"{label} rank={r}: rx checks[{tiles}]={res_o['chk_rx_slot'][r]} != 0"
            if res_o["rx_fault"][r] == 0:
                assert_same_bytes(f"{label} rank={r} wide vs base", res_o["wide"][r], res_b["wide"][r])
                assert_same_bytes(f"{label} rank={r} pre vs base", res_o["pre"][r], res_b["pre"][r])
                if not corrupt_payload:
                    assert_same_bytes(f"{label} rank={r} wide", res_o["wide"][r], src_wide)
                    assert_same_bytes(f"{label} rank={r} pre", res_o["pre"][r], src_pre)
                if with_mirror:
                    assert_same_bytes(f"{label} rank={r} mirror vs base", res_o["mirror"][r], res_b["mirror"][r])
                    assert_same_bytes(f"{label} rank={r} blocks vs base", res_o["blocks"][r], res_b["blocks"][r])
                    if not corrupt_payload:
                        assert_same_bytes(
                            f"{label} rank={r} mirror",
                            res_o["mirror"][r][first : first + rows],
                            src_mirror[first : first + rows],
                        )
                        assert_same_bytes(f"{label} rank={r} blocks", res_o["blocks"][r], src_blocks)
        print(f"PASS  {label} (rows={rows} tiles={tiles} stride={stride} rx_fault={res_o['rx_fault']} state={res_o['rail_state']} chk_rx={res_o['chk_rx_slot']})", flush=True)
    finally:
        for r in rooms:
            r.free()


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("usage: b2_stage_recv.py LIB_DIR")
    lib_dir = Path(sys.argv[1]).resolve()
    base_dir = (lib_dir.parents[1] / "base" / lib_dir.name).resolve()
    assert base_dir.is_dir() and base_dir != lib_dir

    card = Card(0)
    print(f"GPU: {card.name} | lib={lib_dir} | base={base_dir}", flush=True)
    forms = load_stage_forms()
    ours = open_base(card, lib_dir, "links", forms)
    base = open_base(card, base_dir, "links", forms)
    assert ours.lib._handle != base.lib._handle
    streams = make_streams(card, 4)
    rng = np.random.default_rng(20270101)

    try:
        # 1. Normal 4-box recv (fused gather_seal) across row counts, mirrors, turn flags.
        for rows, with_mirror, turn in (
            (6, False, True),
            (6, True, True),
            (3, True, False),
            (1, False, True),
            (1, True, False),
        ):
            run_four_rank_case(
                card, streams, ours, base, rng,
                f"recv_fused_r{rows}_m{int(with_mirror)}_t{int(turn)}",
                rows=rows, with_mirror=with_mirror, turn=turn, stride=4096 * 64,
                expect_state={0: STATE_EMPTY, 1: STATE_EMPTY, 2: STATE_EMPTY, 3: STATE_EMPTY},
            )

        # 2. Exactly 256 tiles: rows=51, wide+pre -> 51*20484 = 1,044,684 B -> 256 tiles.
        run_four_rank_case(
            card, streams, ours, base, rng,
            "recv_exact_256_tiles_fused",
            rows=51, with_mirror=False, turn=False, stride=1048576,
            expect_state={0: STATE_EMPTY, 1: STATE_EMPTY, 2: STATE_EMPTY, 3: STATE_EMPTY},
        )
        run_four_rank_case(
            card, streams, ours, base, rng,
            "recv_exact_256_tiles_small_stride",
            rows=51, with_mirror=False, turn=False, stride=262144,
            expect_state={0: STATE_EMPTY, 1: STATE_EMPTY, 2: STATE_EMPTY, 3: STATE_EMPTY},
        )

        # 3. Stride smaller than packet (rows=6, mirror=True, 135,726 B > 65,536 B).
        run_four_rank_case(
            card, streams, ours, base, rng,
            "recv_small_stride_r6",
            rows=6, with_mirror=True, turn=True, stride=65536,
            expect_state={0: STATE_EMPTY, 1: STATE_EMPTY, 2: STATE_EMPTY, 3: STATE_EMPTY},
        )

        # 4a. Damaged payload in gather_seal (first byte, mid byte, last byte).
        pbytes6, _ = pkt_bytes_tiles(6, True)
        for tag, off in (("first_byte", 0), ("mid_byte", pbytes6 // 2), ("last_byte", pbytes6 - 1)):
            run_four_rank_case(
                card, streams, ours, base, rng,
                f"recv_damaged_payload_{tag}",
                rows=6, with_mirror=True, turn=True, stride=4096 * 64,
                corrupt_payload={2: off},
                expect_fault={0: 0, 1: 0, 2: FAULT_DAMAGE, 3: 0},
                expect_state={0: STATE_EMPTY, 1: STATE_EMPTY, 2: STATE_BROKEN, 3: STATE_EMPTY},
            )

        # 4b. Damaged payload at exact 256 tiles (last byte of tile 255).
        pbytes51, _ = pkt_bytes_tiles(51, False)
        run_four_rank_case(
            card, streams, ours, base, rng,
            "recv_damaged_payload_256_tiles",
            rows=51, with_mirror=False, turn=False, stride=1048576,
            corrupt_payload={3: pbytes51 - 1},
            expect_fault={0: 0, 1: 0, 2: 0, 3: FAULT_DAMAGE},
            expect_state={0: STATE_EMPTY, 1: STATE_EMPTY, 2: STATE_EMPTY, 3: STATE_BROKEN},
        )

        # 4c. Damaged header (rows mismatch on all 4 ranks -> Wrong, Broken, checks[tiles]==0).
        run_four_rank_case(
            card, streams, ours, base, rng,
            "recv_damaged_header_rows",
            rows=6, with_mirror=True, turn=True, stride=4096 * 64,
            corrupt_header={0: (5, 1), 1: (5, 1), 2: (5, 1), 3: (5, 1)},
            expect_fault={0: FAULT_WRONG, 1: FAULT_WRONG, 2: FAULT_WRONG, 3: FAULT_WRONG},
            expect_state={0: STATE_BROKEN, 1: STATE_BROKEN, 2: STATE_BROKEN, 3: STATE_BROKEN},
        )

        # 4d. Fault in the middle during publish (rank 0 chunk id differs -> publish faults before gather_seal).
        run_four_rank_case(
            card, streams, ours, base, rng,
            "recv_mid_fault_publish",
            rows=6, with_mirror=True, turn=True, stride=4096 * 64,
            meta_override={0: (2, 999)},
            corrupt_header={0: (1, 988)},  # match gate header lo=999 so gate passes and publish faults!
            expect_fault={0: -1, 1: -1, 2: -1, 3: -1},
            expect_state={0: STATE_READY, 1: STATE_READY, 2: STATE_READY, 3: STATE_READY},
        )

        # 4e. Range fault before gate zeroes checks[tiles] (meta[0] = 0).
        run_four_rank_case(
            card, streams, ours, base, rng,
            "recv_range_fault",
            rows=6, with_mirror=False, turn=True, stride=4096 * 64,
            meta_override={0: (0, 0), 1: (0, 0), 2: (0, 0), 3: (0, 0)},
            expect_fault={0: FAULT_RANGE, 1: FAULT_RANGE, 2: FAULT_RANGE, 3: FAULT_RANGE},
            expect_state={0: STATE_READY, 1: STATE_READY, 2: STATE_READY, 3: STATE_READY},
            check_zero_counter=False,  # gate returns before zeroing checks[tiles] on Range
        )

        print("ALL HELD", flush=True)
    finally:
        for q in streams:
            card("cuStreamDestroy_v2", q)


if __name__ == "__main__":
    main()
