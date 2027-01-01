# SPDX-License-Identifier: Apache-2.0
"""Check and time `experts.mixed_read` (+ `flash_join`) across 7, 16, 448, 1536, 1540, and 4092 rows.

Verifies FP64 accuracy and bitwise identity against `../mixed-base/<variant>` across uniform,
skewed, and extreme 600-row long-tail routing (plus real `routes.ids` if passed as a 3rd arg or
via `HONEYPOT_ROUTES`). With `--times`, runs 8 warmed ABAB pairs on V100 against `mixed-base`,
reporting median us, lap wins, NVML energy (mJ/call), and optional `%globaltimer` tail stamps.
"""
from __future__ import annotations

import ctypes as C
import hashlib
import os
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "crates/deepseek/tests"))
from trellis import (  # noqa: E402
    EXPERTS,
    H,
    QUARTER_BYTES,
    TOP,
    Card,
    Kind,
    Room,
    decode_native_f64,
    pack_native_panels,
    pack_scale_words,
    rel_err,
)


class Energy:
    """NVML cumulative millijoules on the assigned GPU, or None if unavailable."""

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


def make_native_cache(n_nat: int, seed: int = 20261231):
    rng = np.random.default_rng(seed)
    places = np.full(EXPERTS, -1, np.int32)
    cache = np.empty((n_nat, QUARTER_BYTES), np.uint8)
    raw = {}
    for eid in range(n_nat):
        uc = rng.integers(0, 256, size=(1152, 2560), dtype=np.uint8)
        us = rng.integers(115, 121, size=(1152, 160), dtype=np.uint8)
        dc = rng.integers(0, 256, size=(5120, 288), dtype=np.uint8)
        ds = rng.integers(115, 121, size=(5120, 18), dtype=np.uint8)
        up_p, us_p = pack_native_panels(uc, us)
        dn_p, ds_p = pack_native_panels(dc, ds)
        us_w = pack_scale_words(us_p, 1152, 160)
        ds_w = pack_scale_words(ds_p, 5120, 18)
        cache[eid] = np.concatenate([up_p, us_w, dn_p, ds_w])
        places[eid] = eid
        if eid < 8:
            raw[eid] = (uc, us, dc, ds)
    return places, cache, raw


def make_skewed_ids(rows: int, seed: int, tail_expert_rows: int = 0) -> np.ndarray:
    """Realistic DeepSeek-V3/V4 skewed top-6 routing (CV ~ 0.75) with optional super-hot tail expert."""
    rng = np.random.default_rng(seed)
    weights = rng.lognormal(mean=0.0, sigma=0.72, size=EXPERTS)
    weights /= weights.sum()
    ids = np.empty((rows, TOP), np.int32)
    for r in range(rows):
        ids[r] = rng.choice(EXPERTS, size=TOP, replace=False, p=weights)
    if tail_expert_rows > 0:
        hot_rows = min(rows, tail_expert_rows)
        # Put expert 0 (native) into the first `hot_rows` rows without creating duplicates.
        for r in range(hot_rows):
            if 0 not in ids[r]:
                ids[r, 0] = 0
    return ids


def load_real_routes(routes_dir: Path, layers: tuple[int, ...] = (3, 10, 14, 19)):
    """Load recorded routing IDs from `routes.docs` + `routes.ids` and layer native masks from `priority.bin`."""
    header, *docs = (routes_dir / "routes.docs").read_text().splitlines()
    total_rows = int(header.split()[0])
    # Prefer a >= 4092-row document; fall back to offset 0 across concatenated docs.
    first = 0
    for line in docs:
        a, b, *_ = line.split()
        if int(b) - int(a) >= 4092:
            first = int(a)
            break
    ids_mm = np.memmap(routes_dir / "routes.ids", "<u2", "r", shape=(40, total_rows, TOP))
    prio_path = ROOT / "crates/deepseek/src/priority.bin"
    prio = np.fromfile(prio_path, "<u2").reshape(40, EXPERTS) if prio_path.exists() else None
    out = []
    for layer in layers:
        picks = ids_mm[layer, first : first + 4092].astype(np.int32).copy()
        places = np.full(EXPERTS, -1, np.int32)
        if prio is not None:
            # ~198 hottest experts native (matching 8-card EXL3 Board X mean).
            hot = np.flatnonzero(prio[layer] < 198)
            places[hot] = np.arange(len(hot), dtype=np.int32)
        else:
            places[:198] = np.arange(198, dtype=np.int32)
        out.append((layer, picks, places))
    return out


def report_stamps(label: str, plan_bytes: np.ndarray) -> None:
    """Decode `%globaltimer` (start, end) stamps from `work->tile[512..1152]` when compiled with `-DHONEYPOT_MIXED_STAMPS`."""
    tiles = int(np.frombuffer(plan_bytes[:4], dtype=np.int32)[0])
    if tiles > 512:
        return
    u64 = np.frombuffer(plan_bytes[16:], dtype=np.uint64)
    for phase, tile_off in (("Up", 512), ("Down", 832)):
        st = u64[2 * tile_off : 2 * (tile_off + 320)].reshape(320, 2)
        valid = (st[:, 0] > 0) & (st[:, 1] >= st[:, 0])
        if not valid.any():
            continue
        t0 = st[valid, 0].min()
        ends = (st[valid, 1] - t0) / 1000.0
        durs = (st[valid, 1] - st[valid, 0]) / 1000.0
        print(
            f"  STAMPS {label} {phase:4s} (n={int(valid.sum())}): "
            f"last_end={ends.max():.1f} us, mean_end={ends.mean():.1f} us, "
            f"last/mean={ends.max() / ends.mean():.3f}, "
            f"max_dur={durs.max():.1f} us, mean_dur={durs.mean():.1f} us",
            flush=True,
        )


def main() -> None:
    lib_dir = Path(sys.argv[1])
    args = sys.argv[2:]
    times = "--times" in args
    once = "--once" in args
    stamps_mode = "--stamps" in args or "stamp" in lib_dir.parents[0].name
    extra = [a for a in args if not a.startswith("--")]
    routes_path = Path(extra[0]) if extra else (Path(os.environ["HONEYPOT_ROUTES"]) if os.environ.get("HONEYPOT_ROUTES") else None)

    card = Card(0)
    print(f"Card: {card.name}", flush=True)
    ours = Kind(card, lib_dir, "experts")
    if once:
        # Single 4,092-row skewed (or real L14) `mixed_read` launch for Nsight Compute (`ncu`) profiling.
        n_nat = 198
        _, one_cache, _ = make_native_cache(1, seed=7)
        cache_big = np.repeat(one_cache, n_nat, axis=0)
        rng = np.random.default_rng(2026)
        x_full = (rng.standard_normal((4092, H)) * 0.6).astype(np.float16)
        if routes_path is not None and (routes_path / "routes.ids").exists():
            _, ids, pl = load_real_routes(routes_path, layers=(14,))[0]
            label = "real_L14_4092"
        else:
            ids = make_skewed_ids(4092, seed=2027, tail_expert_rows=0)
            pl = np.full(EXPERTS, -1, np.int32)
            pl[:n_nat] = np.arange(n_nat, dtype=np.int32)
            label = "4092_skewed_198nat"
        r_cache = Room(card, cache_big)
        r_status = Room(card, np.zeros(1, np.uint32))
        r_x = Room(card, x_full)
        r_places = Room(card, pl)
        r_ids = Room(card, ids)
        r_plan = Room(card, np.zeros(1153 * 16, np.uint8))
        r_ord = Room(card, np.zeros((4092, TOP), np.uint16))
        r_mid = Room(card, np.zeros((4092 * TOP, 576), np.float16))
        r_temp = Room(card, np.zeros((4092 * TOP, H), np.float16))
        try:
            ours.door(
                "mixed_read", status=r_status, rows=4092, hidden=r_x, ids=r_ids,
                plan=r_plan, order=r_ord, mid=r_mid, output=r_temp,
                slots=n_nat, places=r_places, cache=r_cache,
            )()
            card.wait()
            assert int(r_status.get()[0]) == 0
            print(f"ONCE {label} OK (plan_tiles={int(np.frombuffer(r_plan.get()[:4], dtype=np.int32)[0])})", flush=True)
        finally:
            for rm in (r_cache, r_status, r_x, r_places, r_ids, r_plan, r_ord, r_mid, r_temp):
                rm.free()
        return

    base_dir = lib_dir.parents[1] / "mixed-base" / lib_dir.name
    base = Kind(card, base_dir, "experts") if base_dir.exists() and base_dir.resolve() != lib_dir.resolve() else None
    if base is not None:
        print(f"Comparing against baseline: {base_dir}", flush=True)
    join_has_places = any(name == "places" for name, *_ in ours.forms["experts_flash_join"]._fields_)

    # 1. Correctness: FP64 accuracy + bitwise identity against `mixed-base` across all lengths + long tail.
    n_nat = 12
    places, cache, raw = make_native_cache(n_nat, seed=42)
    decoded = {}
    for eid in range(8):
        uc, us, dc, ds = raw[eid]
        w_up = decode_native_f64(uc, us)
        decoded[eid] = (w_up[:576], w_up[576:], decode_native_f64(dc, ds))
    r_places = Room(card, places)
    r_cache = Room(card, cache)
    try:
        for rows in (7, 16, 448, 1536, 1540, 4092):
            rng = np.random.default_rng(100 + rows)
            x = (rng.standard_normal((rows, H)) * 0.6).astype(np.float16)
            sh = (rng.standard_normal((rows, H)) * 0.2).astype(np.float16)
            gains = rng.uniform(0.1, 0.4, size=(rows, TOP)).astype(np.float32)

            # A. Mixed routing: 3 native (0..7) + 3 EXL3 (200..211) per row, with skewed hot expert 0 on long lengths.
            ids = np.empty((rows, TOP), np.int32)
            for r in range(rows):
                if rows >= 1536 and r < min(rows, 600):
                    ids[r, 0:3] = [0, 1 + (r % 7), 1 + ((r + 2) % 7)]
                else:
                    ids[r, 0:3] = [(r + k) % 8 for k in range(3)]
                ids[r, 3:6] = [200 + (r + k) % 12 for k in range(3)]

            r_status = Room(card, np.zeros(1, np.uint32))
            r_x = Room(card, x)
            r_ids = Room(card, ids)
            r_gains = Room(card, gains)
            r_sh = Room(card, sh)
            r_plan = Room(card, np.zeros(1153 * 16, np.uint8))
            r_ord = Room(card, np.zeros((rows, TOP), np.uint16))
            r_mid = Room(card, np.zeros((rows * TOP, 576), np.float16))
            r_temp = Room(card, np.full((rows * TOP, H), 123.5, np.float16))
            r_out = Room(card, np.zeros((rows, H), np.float16))
            try:
                ours.door(
                    "mixed_read", status=r_status, rows=rows, hidden=r_x, ids=r_ids,
                    plan=r_plan, order=r_ord, mid=r_mid, output=r_temp,
                    slots=n_nat, places=r_places, cache=r_cache,
                )()
                join_kw = dict(rows=rows, routes=r_temp, gains=r_gains, shared=r_sh, output=r_out)
                if join_has_places:
                    join_kw["ids"] = r_ids
                    join_kw["places"] = r_places
                ours.door("flash_join", **join_kw)()
                card.wait()
                assert int(r_status.get()[0]) == 0, f"mixed_read rows={rows} fault {int(r_status.get()[0])}"
                got_temp = r_temp.get()
                got = r_out.get()
                assert np.isfinite(got).all(), f"rows={rows} non-finite output"
                sample = sorted({0, 1, rows // 2, rows - 2, rows - 1})
                worst = 0.0
                for r in sample:
                    ref = sh[r].astype(np.float64)
                    xr64 = x[r].astype(np.float64)
                    for p in range(3):
                        wg, wu, wd = decoded[int(ids[r, p])]
                        g = np.minimum(xr64 @ wg.T, 10.0)
                        u = np.clip(xr64 @ wu.T, -10.0, 10.0)
                        ref += float(gains[r, p]) * (((g / (1.0 + np.exp(-g))) * u) @ wd.T)
                    worst = max(worst, rel_err(got[r], ref))
                assert worst < 2e-3, f"rows={rows} mixed_read worst rel_err={worst:.6f}"
                digest = hashlib.sha256(got.view(np.uint8).tobytes()).hexdigest()[:16]

                if base is not None:
                    r_temp_b = Room(card, np.full((rows * TOP, H), 123.5, np.float16))
                    r_out_b = Room(card, np.zeros((rows, H), np.float16))
                    try:
                        base.door(
                            "mixed_read", status=r_status, rows=rows, hidden=r_x, ids=r_ids,
                            plan=r_plan, order=r_ord, mid=r_mid, output=r_temp_b,
                            slots=n_nat, places=r_places, cache=r_cache,
                        )()
                        join_b = dict(rows=rows, routes=r_temp_b, gains=r_gains, shared=r_sh, output=r_out_b)
                        if join_has_places:
                            join_b["ids"] = r_ids
                            join_b["places"] = r_places
                        base.door("flash_join", **join_b)()
                        card.wait()
                        assert int(r_status.get()[0]) == 0
                        ref_temp = r_temp_b.get()
                        ref_out = r_out_b.get()
                        assert np.array_equal(got_temp.view(np.uint16), ref_temp.view(np.uint16)), f"rows={rows} temp NOT bitwise identical!"
                        assert np.array_equal(got.view(np.uint16), ref_out.view(np.uint16)), f"rows={rows} out NOT bitwise identical!"
                    finally:
                        r_temp_b.free()
                        r_out_b.free()
                print(f"OK mixed_read+flash_join rows={rows:4d} worst_rel_err={worst:.6f} sha256={digest} bitwise={'EXACT' if base else 'n/a'}", flush=True)
            finally:
                for rm in (r_status, r_x, r_ids, r_gains, r_sh, r_plan, r_ord, r_mid, r_temp, r_out):
                    rm.free()

        # B. Reject invalid expert IDs (-1 and 384) cleanly without crashing.
        for bad_id in (-1, 384):
            rows = 64
            ids_bad = np.zeros((rows, TOP), np.int32)
            ids_bad[17, 3] = bad_id
            r_status = Room(card, np.zeros(1, np.uint32))
            r_x = Room(card, np.zeros((rows, H), np.float16))
            r_ids = Room(card, ids_bad)
            r_plan = Room(card, np.zeros(1153 * 16, np.uint8))
            r_ord = Room(card, np.zeros((rows, TOP), np.uint16))
            r_mid = Room(card, np.zeros((rows * TOP, 576), np.float16))
            r_temp = Room(card, np.zeros((rows * TOP, H), np.float16))
            try:
                ours.door(
                    "mixed_read", status=r_status, rows=rows, hidden=r_x, ids=r_ids,
                    plan=r_plan, order=r_ord, mid=r_mid, output=r_temp,
                    slots=n_nat, places=r_places, cache=r_cache,
                )()
                card.wait()
                assert int(r_status.get()[0]) == 22, f"expected fault 22 for bad_id={bad_id}, got {int(r_status.get()[0])}"
            finally:
                for rm in (r_status, r_x, r_ids, r_plan, r_ord, r_mid, r_temp):
                    rm.free()
        print("OK invalid expert IDs rejected with fault 22", flush=True)
    finally:
        r_places.free()
        r_cache.free()

    if not times and not stamps_mode:
        return

    # 2. V100 ABAB timing (and/or %globaltimer stamps) on 198 native experts across lengths & routing regimes.
    energy = Energy() if times else None
    n_nat = 198
    _, one_cache, _ = make_native_cache(1, seed=7)
    cache_big = np.repeat(one_cache, n_nat, axis=0)
    rng = np.random.default_rng(2026)
    x_full = (rng.standard_normal((4092, H)) * 0.6).astype(np.float16)

    cases: list[tuple[str, int, np.ndarray, np.ndarray]] = []
    default_places = np.full(EXPERTS, -1, np.int32)
    default_places[:n_nat] = np.arange(n_nat, dtype=np.int32)

    if routes_path is not None and (routes_path / "routes.ids").exists():
        for layer, picks, pl in load_real_routes(routes_path):
            cases.append((f"real_L{layer:02d}_4092", 4092, picks, pl))
        _, picks14, pl14 = load_real_routes(routes_path, layers=(14,))[0]
        for rlen in (1536, 448, 7):
            cases.append((f"real_L14_{rlen}", rlen, picks14[:rlen].copy(), pl14))
    else:
        ids_unif = np.array([rng.choice(EXPERTS, size=TOP, replace=False) for _ in range(4092)], dtype=np.int32)
        ids_skew = make_skewed_ids(4092, seed=2027, tail_expert_rows=0)
        ids_tail = make_skewed_ids(4092, seed=2028, tail_expert_rows=600)
        cases.append(("4092_uniform_198nat", 4092, ids_unif, default_places))
        cases.append(("4092_skewed_198nat", 4092, ids_skew, default_places))
        cases.append(("4092_tail600_198nat", 4092, ids_tail, default_places))
        for rlen in (1536, 448, 7):
            cases.append((f"{rlen}_skewed_198nat", rlen, ids_skew[:rlen].copy(), default_places))

    r_cache = Room(card, cache_big)
    r_status = Room(card, np.zeros(1, np.uint32))
    r_plan = Room(card, np.zeros(1153 * 16, np.uint8))
    zeros_plan = np.zeros(1153 * 16, np.uint8)
    try:
        for name, rows, ids, pl in cases:
            # Compute native route & tile statistics directly from routing IDs.
            counts = np.bincount(ids.ravel(), minlength=EXPERTS)
            nat_counts = counts[pl >= 0]
            tall = 40 if rows >= 1536 else 32
            nat_routes = int(nat_counts.sum())
            active_nat = int((nat_counts > 0).sum())
            raw_tiles = int(((nat_counts + tall - 1) // tall).sum())
            max_e = int(nat_counts.max()) if active_nat else 0

            r_x = Room(card, x_full[:rows].copy())
            r_places = Room(card, pl)
            r_ids = Room(card, ids)
            r_ord = Room(card, np.zeros((rows, TOP), np.uint16))
            r_mid = Room(card, np.zeros((rows * TOP, 576), np.float16))
            zeros_temp = np.zeros((rows * TOP, H), np.float16)
            r_temp = Room(card, zeros_temp)
            try:
                new_fn = ours.door(
                    "mixed_read", status=r_status, rows=rows, hidden=r_x, ids=r_ids,
                    plan=r_plan, order=r_ord, mid=r_mid, output=r_temp,
                    slots=n_nat, places=r_places, cache=r_cache,
                )
                old_fn = (
                    base.door(
                        "mixed_read", status=r_status, rows=rows, hidden=r_x, ids=r_ids,
                        plan=r_plan, order=r_ord, mid=r_mid, output=r_temp,
                        slots=n_nat, places=r_places, cache=r_cache,
                    )
                    if base is not None
                    else None
                )

                # Verify bitwise identity on this exact benchmark case before timing.
                r_temp.put(zeros_temp)
                r_plan.put(zeros_plan)
                new_fn()
                card.wait()
                assert int(r_status.get()[0]) == 0
                new_plan = r_plan.get()
                new_tiles = int(np.frombuffer(new_plan[:4], dtype=np.int32)[0])
                if stamps_mode:
                    report_stamps(f"{name}[new]", new_plan)
                got_new = r_temp.get().copy()

                if old_fn is not None:
                    r_temp.put(zeros_temp)
                    r_plan.put(zeros_plan)
                    old_fn()
                    card.wait()
                    assert int(r_status.get()[0]) == 0
                    old_plan = r_plan.get()
                    if stamps_mode:
                        report_stamps(f"{name}[old]", old_plan)
                    got_old = r_temp.get()
                    assert np.array_equal(got_new.view(np.uint16), got_old.view(np.uint16)), f"{name}: NOT bitwise identical!"

                if not times:
                    continue

                reps = 4 if rows >= 1536 else 12
                pairs = 8
                for _ in range(3):
                    new_fn()
                    if old_fn is not None:
                        old_fn()
                card.wait()

                if old_fn is not None:
                    old_us, new_us = [], []
                    old_mj, new_mj = [], []
                    for p in range(pairs):
                        order_pair = (("old", old_fn, old_us, old_mj), ("new", new_fn, new_us, new_mj))
                        if p & 1:
                            order_pair = (order_pair[1], order_pair[0])
                        for _, fn, us_list, mj_list in order_pair:
                            e0 = energy.read() if energy else None
                            t_us = card.microseconds(fn, reps)
                            e1 = energy.read() if energy else None
                            us_list.append(t_us)
                            if e0 is not None and e1 is not None and e1 >= e0:
                                mj_list.append((e1 - e0) / reps)
                    med_old = float(np.median(old_us))
                    med_new = float(np.median(new_us))
                    pct = (med_old - med_new) / med_old * 100.0
                    wins = sum(1 for o, n in zip(old_us, new_us) if n < o)
                    e_str = ""
                    if old_mj and new_mj:
                        em_old, em_new = float(np.median(old_mj)), float(np.median(new_mj))
                        if em_old > 0.0:
                            e_str = f" energy={em_old:.1f}->{em_new:.1f} mJ ({(em_old-em_new)/em_old*100:+.2f}%)"
                    print(
                        f"ABAB {name:20s}: routes={nat_routes:5d} active={active_nat:3d} raw_tiles={raw_tiles:3d} plan_tiles={new_tiles:3d} max_e={max_e:3d} | "
                        f"old={med_old:7.1f} us new={med_new:7.1f} us ({pct:+6.2f}%) wins={wins}/{pairs}{e_str}",
                        flush=True,
                    )
                else:
                    laps = [card.microseconds(new_fn, reps) for _ in range(6)]
                    print(f"TIME {name:20s}: min={min(laps):.1f} us med={float(np.median(laps)):.1f} us", flush=True)
            finally:
                for rm in (r_x, r_places, r_ids, r_ord, r_mid, r_temp):
                    rm.free()
    finally:
        for rm in (r_cache, r_status, r_plan):
            rm.free()


if __name__ == "__main__":
    main()
