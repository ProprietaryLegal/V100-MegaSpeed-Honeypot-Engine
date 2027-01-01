# SPDX-License-Identifier: Apache-2.0
"""Verify and time eight_index_ask against per-chat latent_index_clock + latent_ask.

PYTHONPATH=kernels/test python3 crates/deepseek/tests/round_eight_index_ask.py BUILD_DIR [--times]
"""
from __future__ import annotations

from pathlib import Path
from statistics import median
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "kernels/test"))
from card import Card, Kind, Room


def equal_bytes(label: str, got: np.ndarray, want: np.ndarray) -> None:
    assert got.shape == want.shape and got.dtype == want.dtype, (label, got.shape, want.shape)
    bad = np.flatnonzero(got.ravel().view(np.uint8) != want.ravel().view(np.uint8))
    assert not len(bad), f"{label}: {len(bad)} differing bytes starting at offset {int(bad[0])}"


def check_mix(card: Card, attn: Kind, label: str, specs: list[tuple[int, int]], narrow: bool, seed: int) -> None:
    rng = np.random.default_rng(seed)
    total_rows = sum(rc for rc, _ in specs)
    counts = tuple([rc for rc, _ in specs] + [0] * (4 - len(specs)))

    matrix_h = rng.normal(0.0, 0.25, (1024, 1280)).astype(np.float16)
    project_h = rng.normal(0.0, 0.25, (8, 5120)).astype(np.float16)
    low_h = rng.normal(0.0, 0.5, (total_rows, 1280)).astype(np.float16)
    hid_h = rng.normal(0.0, 0.5, (total_rows, 5120)).astype(np.float16)

    rooms: list[Room] = []
    def put(a: np.ndarray) -> Room:
        r = Room(card, a)
        rooms.append(r)
        return r

    try:
        matrix = put(matrix_h)
        project = put(project_h)
        low_all = put(low_h)
        hid_all = put(hid_h)
        metas = [None] * 4

        exp_pos = np.zeros(8, dtype=np.uint64)
        exp_val = np.zeros(8, dtype=np.uint8)
        exp_q = np.zeros((8, 8, 128), dtype=np.float16)
        exp_w = np.zeros((8, 8), dtype=np.float16)

        off = 0
        for ci, (rc, pos0) in enumerate(specs):
            m_arr = np.zeros(8, dtype=np.int32)
            m_arr[1] = pos0
            metas[ci] = put(m_arr)

            p6 = put(np.zeros(6, dtype=np.uint64))
            v6 = put(np.zeros(6, dtype=np.uint8))
            a6 = put(np.zeros((6, 64), dtype=np.float32))
            st6 = put(np.full(4, 7, dtype=np.uint64))
            q6 = put(np.full((6, 8, 128), 0x7E00, dtype=np.uint16).view(np.float16))
            w6 = put(np.full((6, 8), 0x7E00, dtype=np.uint16).view(np.float16))

            attn.door(
                "latent_index_clock",
                rows=rc,
                narrow=narrow,
                meta=metas[ci],
                positions=p6,
                valid=v6,
                angles=a6,
                stats=st6,
                query=q6,
                weights=w6,
            )()
            attn.door(
                "latent_ask",
                rows=rc,
                low=put(low_h[off : off + rc].copy()),
                matrix=matrix,
                angles=a6,
                hidden=put(hid_h[off : off + rc].copy()),
                project=project,
                query=q6,
                weights=w6,
            )()
            card.wait()
            exp_pos[off : off + rc] = p6.get()[:rc]
            exp_val[off : off + rc] = v6.get()[:rc]
            exp_q[off : off + rc] = q6.get()[:rc]
            exp_w[off : off + rc] = w6.get()[:rc]
            off += rc

        p8 = put(np.full(8, 99, dtype=np.uint64))
        v8 = put(np.full(8, 9, dtype=np.uint8))
        st8 = put(np.full(4, 99, dtype=np.uint64))
        q8 = put(np.full((8, 8, 128), 0x7E00, dtype=np.uint16).view(np.float16))
        w8 = put(np.full((8, 8), 0x7E00, dtype=np.uint16).view(np.float16))

        attn.door(
            "eight_index_ask",
            rows=total_rows,
            counts=counts,
            narrow=narrow,
            meta0=metas[0],
            meta1=metas[1],
            meta2=metas[2],
            meta3=metas[3],
            low=low_all,
            matrix=matrix,
            hidden=hid_all,
            project=project,
            positions=p8,
            valid=v8,
            stats=st8,
            query=q8,
            weights=w8,
        )()
        card.wait()

        equal_bytes(f"{label} positions", p8.get(), exp_pos)
        equal_bytes(f"{label} valid", v8.get(), exp_val)
        equal_bytes(f"{label} stats", st8.get(), np.zeros(4, dtype=np.uint64))
        equal_bytes(f"{label} query", q8.get(), exp_q)
        equal_bytes(f"{label} weights", w8.get(), exp_w)
        assert np.any(q8.get()[:total_rows]) and np.any(w8.get()[:total_rows])
        print(f"OK {label}: rows={total_rows} counts={counts} narrow={narrow}")
    finally:
        for r in rooms:
            r.free()


def check_faults(card: Card, attn: Kind) -> None:
    rng = np.random.default_rng(42)
    rooms: list[Room] = []
    def put(a: np.ndarray) -> Room:
        r = Room(card, a)
        rooms.append(r)
        return r

    try:
        m0 = put(np.zeros(8, dtype=np.int32))
        m1 = put(np.zeros(8, dtype=np.int32))
        base = dict(
            rows=4,
            counts=(2, 2, 0, 0),
            narrow=False,
            meta0=m0,
            meta1=m1,
            meta2=None,
            meta3=None,
            low=put(rng.normal(0, 0.5, (4, 1280)).astype(np.float16)),
            matrix=put(rng.normal(0, 0.25, (1024, 1280)).astype(np.float16)),
            hidden=put(rng.normal(0, 0.5, (4, 5120)).astype(np.float16)),
            project=put(rng.normal(0, 0.25, (8, 5120)).astype(np.float16)),
            positions=put(np.zeros(8, dtype=np.uint64)),
            valid=put(np.zeros(8, dtype=np.uint8)),
            stats=put(np.zeros(4, dtype=np.uint64)),
            query=put(np.zeros((8, 8, 128), dtype=np.float16)),
            weights=put(np.zeros((8, 8), dtype=np.float16)),
        )
        for bad in (
            {"counts": (2, 1, 0, 0)},
            {"counts": (2, 0, 2, 0)},
            {"meta1": None},
            {"counts": (0, 4, 0, 0)},
        ):
            try:
                attn.door("eight_index_ask", **{**base, **bad})()
                raise AssertionError(f"accepted bad args {bad}")
            except RuntimeError:
                pass
        print("OK faults: 4 refusal cases caught")
    finally:
        for r in rooms:
            r.free()


def bench_v100(card: Card, attn: Kind) -> None:
    layers = 8
    rng = np.random.default_rng(2027)
    print(f"V100 cold-layer timing: {layers} search layers", flush=True)
    for label, specs in (
        ("2chats(4+4)", [(4, 24000), (4, 12000)]),
        ("3chats(3+3+2)", [(3, 28000), (3, 14000), (2, 1800)]),
        ("4chats(2+2+2+2)", [(2, 30000), (2, 18000), (2, 6000), (2, 900)]),
    ):
        total_rows = sum(rc for rc, _ in specs)
        counts = tuple([rc for rc, _ in specs] + [0] * (4 - len(specs)))
        rooms: list[Room] = []
        def put(a: np.ndarray) -> Room:
            r = Room(card, a)
            rooms.append(r)
            return r

        try:
            old_calls, new_calls = [], []
            for _ in range(layers):
                mat = put(rng.normal(0.0, 0.25, (1024, 1280)).astype(np.float16))
                proj = put(rng.normal(0.0, 0.25, (8, 5120)).astype(np.float16))
                low_h = rng.normal(0.0, 0.5, (total_rows, 1280)).astype(np.float16)
                hid_h = rng.normal(0.0, 0.5, (total_rows, 5120)).astype(np.float16)
                low_all = put(low_h)
                hid_all = put(hid_h)
                metas = [None] * 4
                off = 0
                for ci, (rc, pos0) in enumerate(specs):
                    m_arr = np.zeros(8, dtype=np.int32)
                    m_arr[1] = pos0
                    metas[ci] = put(m_arr)
                    p6 = put(np.zeros(6, dtype=np.uint64))
                    v6 = put(np.zeros(6, dtype=np.uint8))
                    a6 = put(np.zeros((6, 64), dtype=np.float32))
                    st6 = put(np.zeros(4, dtype=np.uint64))
                    q6 = put(np.zeros((6, 8, 128), dtype=np.float16))
                    w6 = put(np.zeros((6, 8), dtype=np.float16))
                    old_calls.append(
                        attn.door(
                            "latent_index_clock",
                            rows=rc,
                            narrow=False,
                            meta=metas[ci],
                            positions=p6,
                            valid=v6,
                            angles=a6,
                            stats=st6,
                            query=q6,
                            weights=w6,
                        )
                    )
                    old_calls.append(
                        attn.door(
                            "latent_ask",
                            rows=rc,
                            low=put(low_h[off : off + rc].copy()),
                            matrix=mat,
                            angles=a6,
                            hidden=put(hid_h[off : off + rc].copy()),
                            project=proj,
                            query=q6,
                            weights=w6,
                        )
                    )
                    off += rc
                new_calls.append(
                    attn.door(
                        "eight_index_ask",
                        rows=total_rows,
                        counts=counts,
                        narrow=False,
                        meta0=metas[0],
                        meta1=metas[1],
                        meta2=metas[2],
                        meta3=metas[3],
                        low=low_all,
                        matrix=mat,
                        hidden=hid_all,
                        project=proj,
                        positions=put(np.zeros(8, dtype=np.uint64)),
                        valid=put(np.zeros(8, dtype=np.uint8)),
                        stats=put(np.zeros(4, dtype=np.uint64)),
                        query=put(np.zeros((8, 8, 128), dtype=np.float16)),
                        weights=put(np.zeros((8, 8), dtype=np.float16)),
                    )
                )

            def run_all(fns: list) -> None:
                for fn in fns:
                    fn()

            run_all(old_calls)
            run_all(new_calls)
            card.wait()
            t_old, t_new = [], []
            for lap in range(7):
                order = ((old_calls, t_old), (new_calls, t_new)) if lap % 2 == 0 else ((new_calls, t_new), (old_calls, t_old))
                for fns, dst in order:
                    dst.append(card.microseconds(lambda f=fns: run_all(f), 10) / layers)
            mo, mn = median(t_old), median(t_new)
            print(
                f"TIME index_ask {label:16s} old={mo:6.2f} us/L  new={mn:6.2f} us/L  delta={mo - mn:+6.2f} us/L ({mo / mn:.2f}x)  "
                f"old_laps={[round(x, 2) for x in t_old]}  new_laps={[round(x, 2) for x in t_new]}",
                flush=True,
            )
        finally:
            for r in rooms:
                r.free()


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("usage: round_eight_index_ask.py BUILD_DIR [--times]")
    build = Path(sys.argv[1])
    times = "--times" in sys.argv[2:]
    card = Card(0)
    print(f"{card.name} {build}", flush=True)
    attn = Kind(card, build, "attention")

    check_mix(card, attn, "2chats_full", [(4, 5), (4, 500000)], narrow=False, seed=11)
    check_mix(card, attn, "3chats_full", [(3, 0), (3, 180), (2, 1048570)], narrow=False, seed=12)
    check_mix(card, attn, "4chats_narrow", [(2, 12), (2, 16380), (2, 16384), (2, 500000)], narrow=True, seed=13)
    check_mix(card, attn, "4chats_5111_narrow", [(5, 90000), (1, 0), (1, 16383), (1, 16385)], narrow=True, seed=14)
    check_mix(card, attn, "2chats_short_pad", [(2, 50), (3, 4000)], narrow=False, seed=15)
    check_mix(card, attn, "1chat_1row", [(1, 0)], narrow=False, seed=16)
    check_faults(card, attn)

    if times:
        if "V100" not in card.name:
            raise SystemExit("--times requires a V100")
        bench_v100(card, attn)
    print("ALL PASS", flush=True)


if __name__ == "__main__":
    main()
