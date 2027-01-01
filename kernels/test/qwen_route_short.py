# SPDX-License-Identifier: Apache-2.0
"""Verify and ABAB-time experts_route across short & long passes (32..4096 rows) against build/base/{ptx,sm} and FP64."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from card import Card, Kind, Room  # noqa: E402

HALF, F32, I32 = np.float16, np.float32, np.int32


def load_meta(root: Path) -> tuple[Path, int, dict, np.ndarray]:
    pack = root / "tp1/rank0.hpk"
    with pack.open("rb") as f:
        prefix = f.read(24)
        assert prefix[:8] == b"HONEYPK\0"
        hdr = json.loads(f.read(int.from_bytes(prefix[12:16], "little")))
    start = pack.stat().st_size - hdr["data_bytes"]
    cap = np.fromfile(root / "capture-129/experts_skinny.hidden.in", HALF).reshape(-1, 2048)
    return pack, start, hdr, cap


def run_route(card: Card, exp: Kind, x: np.ndarray, r_w: Room) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rows = x.shape[0]
    r_x = Room(card, np.ascontiguousarray(x))
    r_wt = Room(card, np.zeros((rows, 8), F32))
    r_p = Room(card, np.zeros(rows * 8, I32))
    r_i = Room(card, np.zeros(rows * 8, I32))
    r_o = Room(card, np.zeros(rows * 8 + 1, I32))
    try:
        exp.door("route", rows=rows, hidden=r_x, router=r_w, weights=r_wt, perm=r_p, ids=r_i, offsets=r_o)()
        card.wait()
        return r_wt.get(), r_p.get(), r_i.get(), r_o.get()
    finally:
        for r in (r_x, r_wt, r_p, r_i, r_o):
            r.free()


def unpack(rows: int, wt: np.ndarray, perm: np.ndarray, ids: np.ndarray, offsets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    out_id = np.full(rows * 8, -1, I32)
    g = 0
    while g < rows * 8 and ids[g] >= 0:
        out_id[perm[offsets[g] : offsets[g + 1]]] = ids[g]
        g += 1
    assert (out_id >= 0).all()
    return out_id.reshape(rows, 8), wt.reshape(rows, 8)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("lib_dir", type=Path)
    ap.add_argument("data_dir", type=Path)
    ap.add_argument("--times", action="store_true")
    args = ap.parse_args()

    new_dir = args.lib_dir.resolve()
    base_dir = new_dir.parent.parent / "base_join" / new_dir.name
    if not base_dir.exists():
        base_dir = new_dir.parent.parent / "base" / new_dir.name
    card = Card(0)
    print(f"Card: {card.name} | new={new_dir} | base={base_dir}", flush=True)
    old_exp = Kind(card, base_dir, "experts")
    new_exp = Kind(card, new_dir, "experts")

    pack, start, hdr, cap = load_meta(args.data_dir)
    routers = [t for t in hdr["tensors"] if t["name"].endswith(".mlp.gate.weight")]
    w0 = np.array(np.memmap(pack, mode="r", dtype=HALF, offset=start + routers[0]["offset"], shape=(256, 2048)))
    rng = np.random.default_rng(20270105)
    x_big = (rng.standard_normal((4096, 2048)) * 0.35).astype(HALF)
    x_big[: len(cap)] = cap
    r_w0 = Room(card, w0)

    def run_bench(check_only: bool) -> None:
        # Timing half: runs 1 lap in check mode too (3090 sees every launch/buffer before V100).
        # Buffer sizes match kernels/experts/doors.def (`door route`):
        #   hidden [rows][2048] half, router [256][2048] half,
        #   weights [rows][8] f32, perm/ids [rows*8] i32, offsets [rows*8+1] i32.
        for rows in (32, 64, 128, 256, 512, 1024, 2048, 4096):
            r_h = Room(card, np.ascontiguousarray(x_big[:rows]))
            r_w = Room(card, np.zeros((rows, 8), F32))
            r_p = Room(card, np.zeros(rows * 8, I32))
            r_i = Room(card, np.zeros(rows * 8, I32))
            r_o = Room(card, np.zeros(rows * 8 + 1, I32))
            try:
                c_old = old_exp.door("route", rows=rows, hidden=r_h, router=r_w0, weights=r_w, perm=r_p, ids=r_i, offsets=r_o)
                c_new = new_exp.door("route", rows=rows, hidden=r_h, router=r_w0, weights=r_w, perm=r_p, ids=r_i, offsets=r_o)
                if check_only:
                    c_old()
                    c_new()
                    card.wait()
                    continue
                for _ in range(3):
                    c_old()
                    c_new()
                card.wait()
                reps = 6 if rows == 4096 else 16
                ot, nt = [], []
                for p in range(12):
                    if p % 2 == 0:
                        to = card.microseconds(c_old, reps)
                        tn = card.microseconds(c_new, reps)
                    else:
                        tn = card.microseconds(c_new, reps)
                        to = card.microseconds(c_old, reps)
                    ot.append(to)
                    nt.append(tn)
                mo, mn = float(np.median(ot)), float(np.median(nt))
                wins = sum(1 for a, b in zip(ot, nt) if b < a)
                print(
                    f"ABAB experts_route rows={rows:4d}: old={mo:7.1f} us -> new={mn:7.1f} us "
                    f"({(mn-mo)/mo*100:+6.2f}%) wins={wins:2d}/12 | 40x={(mn-mo)*40/1000:+.2f} ms/pass",
                    flush=True,
                )
            finally:
                for r in (r_h, r_w, r_p, r_i, r_o):
                    r.free()

    try:
        if not args.times:
            # 1. Exact match below 128, and 100% bit-for-bit prefix invariance across 128..4096 (B=8, 16, 32).
            ref128 = None
            for rows in (1, 7, 8, 32, 64, 127, 128, 129, 255, 256, 512, 513, 1024, 1025, 4096):
                ow, op, oi, oo = run_route(card, old_exp, x_big[:rows], r_w0)
                nw, np_, ni, no = run_route(card, new_exp, x_big[:rows], r_w0)
                n_ids, n_wts = unpack(rows, nw, np_, ni, no)
                if rows < 128:
                    assert np.array_equal(nw.view(np.uint32), ow.view(np.uint32)), f"rows={rows} weights differed"
                    assert np.array_equal(np_, op) and np.array_equal(ni, oi) and np.array_equal(no, oo)
                elif rows == 128:
                    ref128 = (n_ids.copy(), n_wts.copy())
                else:
                    assert np.array_equal(n_ids[:128], ref128[0]), f"prefix ids mismatch at rows={rows}"
                    assert np.array_equal(n_wts[:128].view(np.uint32), ref128[1].view(np.uint32)), f"prefix wts mismatch at rows={rows}"
                if rows == 128:
                    scores128 = cap[:128].astype(np.float64) @ w0.astype(np.float64).T
                    top128 = np.argsort(-scores128, axis=1, kind="stable")[:, :8]
                    set_diff = sum(set(n_ids[r].tolist()) != set(top128[r].tolist()) for r in range(128))
                    assert set_diff == 0, f"set_diff={set_diff} vs FP64 at rows=128"
            run_bench(check_only=True)
            print("OK experts_route: <128 bitwise=EXACT, 128..4096 (B=8/16/32) 100% prefix-invariant, 0/128 FP64 set diffs, bench 1-lap ok", flush=True)
            print("PASS", flush=True)
            return

        run_bench(check_only=False)
    finally:
        r_w0.free()


if __name__ == "__main__":
    main()
