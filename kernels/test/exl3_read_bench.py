# SPDX-License-Identifier: Apache-2.0
"""Check and time `experts.exl3_read` on a realistic 198-expert mixed-bit EXL3 bank.

Verifies bit-exactness against `../mixed-base/<variant>` across 7, 16, 448, 1536, and 4092 rows
(with all 5 real `(gbits, dbits)` pairs: (2,2), (2,3), (3,3), (3,4), (4,4) and 4/5-block widths),
plus invalid expert rejection. With `--times`, runs 8 warmed ABAB pairs on V100 against `mixed-base`.
"""
from __future__ import annotations

import ctypes as C
import hashlib
import os
import sys
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "crates/deepseek/tests"))
from trellis import (  # noqa: E402
    BLOCK,
    EXPERTS,
    H,
    READ_INDEX_BYTES,
    READ_MAX_SLOTS,
    READ_PART_BYTES,
    SCALES,
    TOP,
    UNIT_WORDS,
    Card,
    Kind,
    Room,
    upload_bank,
)

# Realistic 5-pair mix matching 8-card DeepSeek EXL3 layers.
PAIR_SPEC = [(2, 2), (2, 3), (3, 3), (3, 4), (4, 4)]


class Energy:
    def __init__(self) -> None:
        self.lib = None
        self.device = C.c_void_p()
        try:
            uuid = os.environ.get("CUDA_VISIBLE_DEVICES", "")
            if not uuid.startswith("GPU-") or "," in uuid:
                return
            lib = C.CDLL("libnvidia-ml.so.1")
            if lib.nvmlInit_v2() != 0:
                return
            if lib.nvmlDeviceGetHandleByUUID(uuid.encode(), C.byref(self.device)) != 0:
                return
            self.lib = lib
            cap = C.c_uint()
            if lib.nvmlDeviceGetPowerManagementLimit(self.device, C.byref(cap)) == 0:
                print(f"Power limit: {cap.value / 1000.0:.1f} W", flush=True)
        except OSError:
            self.lib = None

    def read(self) -> int | None:
        if self.lib is None:
            return None
        total = C.c_ulonglong()
        if self.lib.nvmlDeviceGetTotalEnergyConsumption(self.device, C.byref(total)) != 0:
            return None
        return int(total.value)


def make_mixed_bit_bank(held: int = 198, seed: int = 20261231) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    local = np.full(EXPERTS, -1, np.int32)
    blocks = np.empty(held, np.int32)
    bits = np.empty((2, held), np.int32)
    # Interleave bit-width pairs across expert IDs just like a real quantized layer.
    for slot in range(held):
        eid = slot
        local[eid] = slot
        blocks[slot] = 5 if (slot & 1) == 0 else 4
        gb, db = PAIR_SPEC[slot % len(PAIR_SPEC)]
        bits[0, slot] = gb
        bits[1, slot] = db
    lengths = bits[[0, 0, 1]].astype(np.int64) * blocks[None, :] * UNIT_WORDS
    off = (lengths.cumsum() - lengths.ravel()).reshape(3, held).astype(np.uint64)
    total_words = int(lengths.sum())
    # Fast deterministic fill for ~200M u32 words (~800 MB) without slowing down CPU setup.
    pat = rng.integers(0, 1 << 32, size=1 << 20, dtype=np.uint32)
    tr = np.resize(pat, total_words)
    scales = (rng.standard_normal((3, held, SCALES)) * 0.04).astype(np.float16)
    return {"local": local, "blocks": blocks, "bits": bits, "off": off, "tr": tr, "scales": scales}


def make_ids(rows: int, seed: int, skewed: bool, tail_rows: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    if skewed:
        w = rng.lognormal(mean=0.0, sigma=0.72, size=EXPERTS)
    else:
        w = np.ones(EXPERTS, dtype=np.float64)
    p = w / w.sum()
    ids = np.empty((rows, TOP), np.int32)
    for r in range(rows):
        ids[r] = rng.choice(EXPERTS, size=TOP, replace=False, p=p)
    if tail_rows > 0:
        n = min(rows, tail_rows)
        for r in range(n):
            if 0 not in ids[r]:
                ids[r, 0] = 0
    return ids


def run_once(card: Card, kind: Kind, dev: dict[str, Room], bank: dict[str, np.ndarray],
             x: np.ndarray, ids: np.ndarray, gains: np.ndarray, slots: int = READ_MAX_SLOTS) -> tuple[np.ndarray, int]:
    rows = x.shape[0]
    held = len(bank["blocks"])
    words = len(bank["tr"])
    r_x = Room(card, x)
    r_ids = Room(card, ids)
    r_gains = Room(card, gains)
    r_status = Room(card, np.zeros(1, np.uint32))
    r_out = Room(card, np.zeros((rows, H), np.float16))
    r_scratch = Room(card, np.zeros(READ_INDEX_BYTES + min(rows * TOP, slots) * READ_PART_BYTES, np.uint8))
    try:
        call = kind.door(
            "exl3_read",
            status=r_status, rows=rows, held=held, words=words, add=0, slots=slots,
            hidden=r_x, ids=r_ids, gains=r_gains,
            local=dev["local"], blocks=dev["blocks"], bits=dev["bits"],
            off=dev["off"], scales=dev["scales"], tr=dev["tr"],
            scratch=r_scratch, output=r_out,
        )
        call()
        card.wait()
        return r_out.get(), int(r_status.get()[0])
    finally:
        for r in (r_scratch, r_out, r_status, r_gains, r_ids, r_x):
            r.free()


def bench_abab(card: Card, old_kind: Kind, new_kind: Kind, dev: dict[str, Room],
               bank: dict[str, np.ndarray], energy: Energy, label: str,
               rows: int, seed: int, skewed: bool, tail_rows: int = 0) -> None:
    rng = np.random.default_rng(seed)
    x = (rng.standard_normal((rows, H)) * 0.4).astype(np.float16)
    ids = make_ids(rows, seed + 1, skewed=skewed, tail_rows=tail_rows)
    gains = rng.uniform(0.05, 0.35, size=(rows, TOP)).astype(np.float32)
    held = len(bank["blocks"])
    words = len(bank["tr"])
    slots = READ_MAX_SLOTS
    r_x = Room(card, x)
    r_ids = Room(card, ids)
    r_gains = Room(card, gains)
    r_status = Room(card, np.zeros(1, np.uint32))
    r_out = Room(card, np.zeros((rows, H), np.float16))
    r_scratch = Room(card, np.zeros(READ_INDEX_BYTES + min(rows * TOP, slots) * READ_PART_BYTES, np.uint8))
    try:
        def make_call(kind: Kind):
            return kind.door(
                "exl3_read",
                status=r_status, rows=rows, held=held, words=words, add=0, slots=slots,
                hidden=r_x, ids=r_ids, gains=r_gains,
                local=dev["local"], blocks=dev["blocks"], bits=dev["bits"],
                off=dev["off"], scales=dev["scales"], tr=dev["tr"],
                scratch=r_scratch, output=r_out,
            )
        c_old, c_new = make_call(old_kind), make_call(new_kind)
        # Warm up for 2 full seconds so V100 clocks & power settle before ABAB laps.
        t_warm = time.monotonic()
        while time.monotonic() - t_warm < 2.0:
            c_old()
            c_new()
            card.wait()
        reps = 4 if rows >= 1536 else 12
        laps = 24
        t_old, t_new = [], []
        e_old, e_new = [], []
        for lap in range(laps):
            order = (("old", c_old, t_old, e_old), ("new", c_new, t_new, e_new)) if lap % 2 == 0 else (
                    ("new", c_new, t_new, e_new), ("old", c_old, t_old, e_old))
            for _, fn, tlist, elist in order:
                e0 = energy.read()
                t_us = card.microseconds(fn, reps)
                e1 = energy.read()
                tlist.append(t_us)
                if e0 is not None and e1 is not None and e1 >= e0:
                    elist.append((e1 - e0) / reps)
        mo, mn = float(np.median(t_old)), float(np.median(t_new))
        so = float(np.percentile(t_old, 75) - np.percentile(t_old, 25))
        sn = float(np.percentile(t_new, 75) - np.percentile(t_new, 25))
        ro = float(max(t_old) - min(t_old))
        rn = float(max(t_new) - min(t_new))
        pct = (mo - mn) / mo * 100.0
        wins = sum(n < o for o, n in zip(t_old, t_new))
        estr = ""
        if e_old and e_new:
            eo, en = float(np.median(e_old)), float(np.median(e_new))
            if eo > 0.0:
                estr = f" energy={eo:.1f}->{en:.1f} mJ ({(eo - en) / eo * 100.0:+.2f}%)"
        hits = int(np.sum(bank["local"][ids] >= 0))
        print(
            f"ABAB {label:22s}: hits={hits:5d} | old={mo:7.1f} us (iqr={so:5.1f} rng={ro:5.1f}) "
            f"new={mn:7.1f} us (iqr={sn:5.1f} rng={rn:5.1f}) ({pct:+6.2f}%) wins={wins}/{laps}{estr}",
            flush=True,
        )
    finally:
        for r in (r_scratch, r_out, r_status, r_gains, r_ids, r_x):
            r.free()


def main() -> None:
    args = sys.argv[1:]
    if not args:
        raise SystemExit("usage: exl3_read_bench.py LIB_DIR [--times]")
    lib_dir = Path(args[0]).resolve()
    times = "--times" in args[1:]
    base_dir = lib_dir.parent.parent / "mixed-base" / lib_dir.name
    if not base_dir.is_dir():
        raise SystemExit(f"missing baseline {base_dir}")

    card = Card(0)
    print(f"Card: {card.name}", flush=True)
    print(f"Comparing against baseline: {base_dir}", flush=True)
    old_kind = Kind(card, base_dir, "experts")
    new_kind = Kind(card, lib_dir, "experts")

    bank = make_mixed_bit_bank(198, seed=20261231)
    dev = upload_bank(card, bank, None)
    try:
        for rows in (7, 16, 448, 1536, 4092):
            rng = np.random.default_rng(1000 + rows)
            x = (rng.standard_normal((rows, H)) * 0.4).astype(np.float16)
            ids = make_ids(rows, 2000 + rows, skewed=True, tail_rows=600 if rows == 4092 else 0)
            gains = rng.uniform(0.05, 0.35, size=(rows, TOP)).astype(np.float32)
            out_old, st_old = run_once(card, old_kind, dev, bank, x, ids, gains)
            out_new, st_new = run_once(card, new_kind, dev, bank, x, ids, gains)
            assert st_old == 0 and st_new == 0, f"rows={rows}: status old={st_old} new={st_new}"
            assert np.array_equal(out_old.view(np.uint16), out_new.view(np.uint16)), f"rows={rows}: bitwise mismatch!"
            digest = hashlib.sha256(out_new.tobytes()).hexdigest()[:16]
            print(f"OK exl3_read rows={rows:4d} sha256={digest} bitwise=EXACT", flush=True)

        # Invalid expert ID must still set fault 22.
        bad_ids = np.zeros((7, TOP), np.int32)
        bad_ids[0, 0] = 384
        _, st_bad = run_once(card, new_kind, dev, bank, np.zeros((7, H), np.float16), bad_ids, np.ones((7, TOP), np.float32))
        assert st_bad == 22, f"expected fault 22, got {st_bad}"
        print("OK invalid expert ID rejected with fault 22", flush=True)

        if times:
            energy = Energy()
            bench_abab(card, old_kind, new_kind, dev, bank, energy, "4092_uniform_198exl3", 4092, 101, skewed=False)
            bench_abab(card, old_kind, new_kind, dev, bank, energy, "4092_skewed_198exl3", 4092, 202, skewed=True)
            bench_abab(card, old_kind, new_kind, dev, bank, energy, "4092_tail600_198exl3", 4092, 303, skewed=True, tail_rows=600)
    finally:
        for r in dev.values():
            r.free()


if __name__ == "__main__":
    main()
