# SPDX-License-Identifier: Apache-2.0
"""Verify and time dense FP16 prompt products (multiply_half_rows, experts_shared, state_mix)
against the unmodified baseline in build/base/{ptx,sm} and against FP64."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from card import Card, Gate, Kind, Room  # noqa: E402

HALF = np.float16
F32 = np.float32

# Shapes covering Qwen4 (1-card and 4-card), Nano, and odd non-tile-multiple columns/rows.
SHAPES = (
    # (width, columns, row_list)
    (2048, 128, (9, 32, 33, 64, 65, 127, 128, 129, 257, 1024, 4096)),
    (2048, 136, (33, 65, 129, 257, 1025)),
    (2048, 256, (9, 33, 65, 129, 512, 1024, 4096)),
    (2048, 264, (9, 33, 129, 257, 1025, 4096)),
    (2048, 512, (9, 33, 65, 129, 512, 1024, 4096)),
    (2048, 768, (33, 129, 513, 4095)),
    (2048, 1024, (9, 32, 33, 64, 65, 128, 129, 255, 513, 1024, 4096)),
    (2048, 2048, (9, 33, 65, 127, 129, 1025, 4096)),
    (2048, 3088, (33, 65, 129, 513, 4096)),
    (2048, 3200, (65, 129, 1025, 4096)),
    (2048, 8192, (33, 65, 129, 511, 4096)),
    (2048, 9856, (9, 33, 65, 127, 129, 257, 1025, 4095, 4096)),
    (2048, 12352, (9, 17, 32, 33, 64, 65, 127, 128, 129, 255, 256, 257, 511, 512, 513, 1023, 1024, 1025, 2047, 2048, 4095, 4096)),
    (4096, 2048, (9, 33, 64, 65, 127, 128, 129, 257, 1025, 4095, 4096)),
    (512, 2048, (9, 33, 65, 129, 257, 1025, 4096)),
    (3072, 4632, (9, 33, 65, 129, 513)),  # Nano GDP
    (3072, 3072, (33, 65, 129, 513)),
)

TIMED_SHAPES = (
    ("Delta proj 4096x2048x12352", 4096, 2048, 12352),
    ("Indexed proj 4096x2048x9856", 4096, 2048, 9856),
    ("Heads out 4096x4096x2048", 4096, 4096, 2048),
    ("Shared gate 4096x2048x1024", 4096, 2048, 1024),
    ("Shared down 4096x512x2048", 4096, 512, 2048),
    ("Narrow 256 r=512", 512, 2048, 256),
    ("Narrow 256 r=1024", 1024, 2048, 256),
    ("Narrow 512 r=512", 512, 2048, 512),
    ("Narrow 512 r=1024", 1024, 2048, 512),
    ("Narrow 256 r=4096", 4096, 2048, 256),
)


def assert_bytes_equal(got: np.ndarray, want: np.ndarray, label: str) -> None:
    a, b = got.view(np.uint16), want.view(np.uint16)
    if not np.array_equal(a, b):
        diff = np.argwhere(a != b)
        idx = tuple(int(v) for v in diff[0])
        raise AssertionError(
            f"{label}: {len(diff)} mismatched halfs, first at {idx}: "
            f"got 0x{int(a[idx]):04x} ({float(got[idx])}) vs want 0x{int(b[idx]):04x} ({float(want[idx])})"
        )


def verify_spoiled_caught(got: np.ndarray, want: np.ndarray, label: str) -> None:
    """Confirm the comparator rejects a single flipped bit at start, middle, and end."""
    for where in (0, got.size // 2, got.size - 1):
        spoiled = got.copy()
        spoiled.ravel().view(np.uint16)[where] ^= 1
        try:
            assert_bytes_equal(spoiled, want, label)
        except AssertionError:
            continue
        raise RuntimeError(f"{label}: comparator failed to catch 1-bit spoil at {where}")


def check_fp64(got: np.ndarray, x: np.ndarray, w: np.ndarray, label: str) -> None:
    ref = x.astype(np.float64) @ w.astype(np.float64).T
    diff = np.abs(got.astype(np.float64) - ref)
    rel = np.linalg.norm(diff) / max(1e-12, np.linalg.norm(ref))
    assert np.isfinite(diff).all() and rel < 1e-3, f"{label}: FP64 rel_err={rel:.6g} max={diff.max():.6g}"


def load_pack_matrix(pack: Path, name: str, shape: tuple[int, int]) -> np.ndarray:
    with pack.open("rb") as f:
        prefix = f.read(24)
        assert prefix[:8] == b"HONEYPK\0", f"bad pack {pack}"
        head = json.loads(f.read(int.from_bytes(prefix[12:16], "little")))
    start = pack.stat().st_size - head["data_bytes"]
    entry = next(t for t in head["tensors"] if t["name"] == name)
    return np.array(np.memmap(pack, mode="r", dtype=HALF, offset=start + entry["offset"], shape=shape))


def check_half_rows(card: Card, old_mul: Kind, new_mul: Kind, data: Path | None) -> None:
    gate = Gate(card)
    rng = np.random.default_rng(20270101)
    max_rows, max_w, max_c = 4096, 4096, 12352
    x_host = (rng.standard_normal((max_rows, max_w)) * 0.35).astype(HALF)
    if data and (data / "capture-129/multiply_half_rows.input.in").is_file():
        cap = np.fromfile(data / "capture-129/multiply_half_rows.input.in", HALF).reshape(-1, 2048)
        x_host[:len(cap), :2048] = cap
    w_host = (rng.standard_normal((max_c, max_w)) * 0.08).astype(HALF)
    checked = 0
    for width, columns, row_list in SHAPES:
        w_sub = np.ascontiguousarray(w_host[:columns, :width])
        r_w_sub = Room(card, w_sub)
        prefix_ref: np.ndarray | None = None
        try:
            for rows in row_list:
                x_sub = np.ascontiguousarray(x_host[:rows, :width])
                r_x_sub = Room(card, x_sub)
                out_shape = (rows, columns)
                r_o = Room(card, np.full(out_shape, np.nan, HALF))
                r_n = Room(card, np.full(out_shape, np.nan, HALF))
                try:
                    call_old = old_mul.door("half_rows", rows=rows, width=width, columns=columns, input=r_x_sub, matrix=r_w_sub, output=r_o)
                    call_new = new_mul.door("half_rows", rows=rows, width=width, columns=columns, input=r_x_sub, matrix=r_w_sub, output=r_n)
                    if checked == 0:
                        assert gate.lets(call_new), "multiply_half_rows waited on queue"
                    call_old()
                    call_new()
                    card.wait()
                    got_old = r_o.get()
                    got_new = r_n.get()
                    label = f"half_rows({rows}x{width}x{columns})"
                    assert_bytes_equal(got_new, got_old, label)
                    if prefix_ref is None:
                        prefix_ref = got_new.copy()
                    else:
                        assert_bytes_equal(got_new[:len(prefix_ref)], prefix_ref, f"{label} prefix-invariance")
                    if checked == 0 or (width == 2048 and columns == 12352 and rows == 4096):
                        verify_spoiled_caught(got_new, got_old, label)
                    if rows <= 129 and columns <= 3200:
                        check_fp64(got_new[:min(rows, 16)], x_sub[:min(rows, 16)], w_sub, label)
                    checked += 1
                finally:
                    for r in (r_x_sub, r_o, r_n):
                        r.free()
        finally:
            r_w_sub.free()
    # Real pack matrix check on 4096 rows if tp1 pack is available
    if data and (data / "tp1/rank0.hpk").is_file():
        pack = data / "tp1/rank0.hpk"
        cap = np.fromfile(data / "capture-129/multiply_half_rows.input.in", HALF).reshape(-1, 2048)
        x_real = np.ascontiguousarray(cap[np.arange(4096) % len(cap)])
        for name, width, cols in (
            ("layers.0.linear_attn.in_proj_qkv.weight", 2048, 12352),
            ("layers.3.self_attn.q_proj.weight", 2048, 9856),
        ):
            w_real = load_pack_matrix(pack, name, (cols, width))
            rx = Room(card, x_real)
            rw = Room(card, w_real)
            ro = Room(card, np.full((4096, cols), np.nan, HALF))
            rn = Room(card, np.full((4096, cols), np.nan, HALF))
            try:
                old_mul.door("half_rows", rows=4096, width=width, columns=cols, input=rx, matrix=rw, output=ro)()
                new_mul.door("half_rows", rows=4096, width=width, columns=cols, input=rx, matrix=rw, output=rn)()
                card.wait()
                got_o, got_n = ro.get(), rn.get()
                assert_bytes_equal(got_n, got_o, f"real:{name}")
                verify_spoiled_caught(got_n, got_o, f"real:{name}")
                check_fp64(got_n[:16], x_real[:16], w_real, f"real:{name}")
                digest = hashlib.sha256(got_n.tobytes()).hexdigest()[:16]
                print(f"OK real {name} (4096x{width}x{cols}) sha256={digest} bitwise=EXACT", flush=True)
            finally:
                for r in (rx, rw, ro, rn):
                    r.free()
    print(f"OK multiply_half_rows: {checked} shapes bitwise=EXACT + prefix-invariant + spoiled caught", flush=True)


def check_other_callers(card: Card, base_dir: Path, lib_dir: Path) -> None:
    """Check experts_shared and state_mix if both old and new libraries exist."""
    rng = np.random.default_rng(20270102)
    if (base_dir / "libhoneypot_experts.so").is_file() and (lib_dir / "libhoneypot_experts.so").is_file():
        old_e, new_e = Kind(card, base_dir, "experts"), Kind(card, lib_dir, "experts")
        assert old_e.lib._handle != new_e.lib._handle, "old and new experts libraries are identical"
        for rows in (33, 129, 513, 4096):
            hidden = Room(card, (rng.standard_normal((rows, 2048)) * 0.3).astype(HALF))
            routed = Room(card, (rng.standard_normal((rows, 2048)) * 0.3).astype(F32))
            gate = Room(card, (rng.standard_normal((512, 2048)) * 0.05).astype(HALF))
            up = Room(card, (rng.standard_normal((512, 2048)) * 0.05).astype(HALF))
            down = Room(card, (rng.standard_normal((2048, 512)) * 0.05).astype(HALF))
            bypass = Room(card, (rng.standard_normal((2048,)) * 0.05).astype(HALF))
            mid_o = Room(card, np.full((rows, 512), np.nan, HALF))
            mid_n = Room(card, np.full((rows, 512), np.nan, HALF))
            res_o = Room(card, np.full((rows, 2048), np.nan, HALF))
            res_n = Room(card, np.full((rows, 2048), np.nan, HALF))
            try:
                old_e.door("shared", rows=rows, hidden=hidden, routed=routed, gate=gate, up=up, down=down, bypass=bypass, middle=mid_o, result=res_o)()
                new_e.door("shared", rows=rows, hidden=hidden, routed=routed, gate=gate, up=up, down=down, bypass=bypass, middle=mid_n, result=res_n)()
                card.wait()
                assert_bytes_equal(res_n.get(), res_o.get(), f"experts_shared({rows})")
                assert_bytes_equal(mid_n.get(), mid_o.get(), f"experts_shared.middle({rows})")
            finally:
                for r in (hidden, routed, gate, up, down, bypass, mid_o, mid_n, res_o, res_n):
                    r.free()
        print("OK experts_shared: 33, 129, 513, 4096 rows bitwise=EXACT", flush=True)

    if (base_dir / "libhoneypot_state.so").is_file() and (lib_dir / "libhoneypot_state.so").is_file():
        old_s, new_s = Kind(card, base_dir, "state"), Kind(card, lib_dir, "state")
        assert old_s.lib._handle != new_s.lib._handle, "old and new state libraries are identical"
        for rows in (33, 257, 1025, 4096):
            wide = Room(card, (rng.standard_normal((rows, 4, 2048)) * 0.5).astype(F32))
            norm = Room(card, (rng.standard_normal((4, 2048)) * 0.1).astype(HALF))
            down = Room(card, (rng.standard_normal((256, 8192)) * 0.05).astype(HALF))
            up = Room(card, (rng.standard_normal((8192, 256)) * 0.05).astype(HALF))
            block = Room(card, (rng.standard_normal((4, 8192)) * 0.05).astype(HALF))
            hid_o = Room(card, np.full((rows, 2048), np.nan, HALF))
            hid_n = Room(card, np.full((rows, 2048), np.nan, HALF))
            g_o = Room(card, np.full((rows, 4), np.nan, F32))
            g_n = Room(card, np.full((rows, 4), np.nan, F32))
            sc_o = Room(card, np.zeros((rows, 8192 + 256), F32))
            sc_n = Room(card, np.zeros((rows, 8192 + 256), F32))
            try:
                old_s.door("mix", rows=rows, wide=wide, norm=norm, down=down, up=up, block=block, hidden=hid_o, gains=g_o, scratch=sc_o)()
                new_s.door("mix", rows=rows, wide=wide, norm=norm, down=down, up=up, block=block, hidden=hid_n, gains=g_n, scratch=sc_n)()
                card.wait()
                assert_bytes_equal(hid_n.get(), hid_o.get(), f"state_mix.hidden({rows})")
                assert np.array_equal(g_n.get().view(np.uint32), g_o.get().view(np.uint32)), f"state_mix.gains({rows}) mismatch"
            finally:
                for r in (wide, norm, down, up, block, hid_o, hid_n, g_o, g_n, sc_o, sc_n):
                    r.free()
        print("OK state_mix: 33, 257, 1025, 4096 rows bitwise=EXACT", flush=True)


def time_half_rows(card: Card, old_mul: Kind, new_mul: Kind, same: bool) -> None:
    """Alternating ABAB timing with cold-L2 weight sets (multiple matrices rotated per lap)."""
    rng = np.random.default_rng(20270103)
    # 16 MB cold-L2 flush via plain multiply reads (or rotating weight buffers)
    for label, rows, width, cols in TIMED_SHAPES:
        w_bytes = cols * width * 2
        copies = max(2, min(8, (24 * 1024 * 1024 + w_bytes - 1) // w_bytes))
        r_x = Room(card, (rng.standard_normal((rows, width)) * 0.35).astype(HALF))
        r_ws = [Room(card, (rng.standard_normal((cols, width)) * 0.08).astype(HALF)) for _ in range(copies)]
        r_y = Room(card, np.zeros((rows, cols), HALF))
        try:
            old_calls = [old_mul.door("half_rows", rows=rows, width=width, columns=cols, input=r_x, matrix=rw, output=r_y) for rw in r_ws]
            new_calls = [new_mul.door("half_rows", rows=rows, width=width, columns=cols, input=r_x, matrix=rw, output=r_y) for rw in r_ws]
            def run_old() -> None:
                for c in old_calls:
                    c()
            def run_new() -> None:
                for c in new_calls:
                    c()
            # Warmup
            for _ in range(3):
                run_old()
                if not same:
                    run_new()
            card.wait()
            laps = 12
            reps = max(2, 16 // copies)
            t_old, t_new = [], []
            for lap in range(laps):
                if lap % 2 == 0:
                    t_old.append(card.microseconds(run_old, reps) / copies)
                    if not same:
                        t_new.append(card.microseconds(run_new, reps) / copies)
                else:
                    if not same:
                        t_new.append(card.microseconds(run_new, reps) / copies)
                    t_old.append(card.microseconds(run_old, reps) / copies)
            mo = float(np.median(t_old))
            flops = 2.0 * rows * width * cols
            tf_o = flops / (mo * 1e-6) / 1e12
            if same:
                print(f"TIME {label:28s}: base={mo:7.1f} us ({min(t_old):6.1f}..{max(t_old):6.1f}) {tf_o:5.1f} TFLOPS", flush=True)
            else:
                mn = float(np.median(t_new))
                tf_n = flops / (mn * 1e-6) / 1e12
                wins = sum(n < o for o, n in zip(t_old, t_new))
                pct = (mn - mo) / mo * 100.0
                print(
                    f"ABAB {label:28s}: old={mo:7.1f} us ({tf_o:4.1f}T) -> new={mn:7.1f} us ({tf_n:4.1f}T) "
                    f"({pct:+6.2f}%) wins={wins}/{laps}",
                    flush=True,
                )
        finally:
            r_x.free()
            r_y.free()
            for rw in r_ws:
                rw.free()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("libs", type=Path)
    parser.add_argument("data", type=Path, nargs="?", default=None)
    parser.add_argument("--times", action="store_true")
    args = parser.parse_args()

    lib_dir = args.libs.resolve()
    base_dir = (lib_dir.parents[1] / "base" / lib_dir.name).resolve()
    if not base_dir.is_dir():
        raise SystemExit(f"missing baseline {base_dir}")
    same = lib_dir == base_dir

    card = Card(0)
    print(f"Card: {card.name} | new={lib_dir} | base={base_dir}", flush=True)
    old_mul = Kind(card, base_dir, "multiply")
    new_mul = old_mul if same else Kind(card, lib_dir, "multiply")
    if not same:
        assert old_mul.lib._handle != new_mul.lib._handle, "old and new multiply libraries resolved to same handle"

    check_half_rows(card, old_mul, new_mul, args.data)
    if not same:
        check_other_callers(card, base_dir, lib_dir)
    if args.times:
        time_half_rows(card, old_mul, new_mul, same)
    print("PASS", flush=True)


if __name__ == "__main__":
    main()
