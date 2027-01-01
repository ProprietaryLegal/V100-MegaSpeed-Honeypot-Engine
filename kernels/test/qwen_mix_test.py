# SPDX-License-Identifier: Apache-2.0
"""Verify and time Qwen4 four-stream mixers (state_mix, state_add_mix)
against build/base/{ptx,sm} and FP64 on real capture-129 and synthetic shapes."""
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
STRIDE = 8192 + 256
CHANNELS = 2048
STREAMS = 4
RANK = 256


def assert_exact(got: np.ndarray, want: np.ndarray, label: str) -> None:
    dt = np.uint16 if got.dtype == HALF else np.uint32
    a, b = got.view(dt), want.view(dt)
    if not np.array_equal(a, b):
        diff = np.argwhere(a != b)
        idx = tuple(int(v) for v in diff[0])
        raise AssertionError(
            f"{label}: {len(diff)} mismatched elements, first at {idx}: "
            f"got {got[idx]} (0x{int(a[idx]):x}) vs want {want[idx]} (0x{int(b[idx]):x})"
        )


def verify_spoiled_caught(got: np.ndarray, want: np.ndarray, label: str) -> None:
    dt = np.uint16 if got.dtype == HALF else np.uint32
    for where in (0, got.size // 2, got.size - 1):
        spoiled = got.copy()
        spoiled.ravel().view(dt)[where] ^= 1
        try:
            assert_exact(spoiled, want, label)
        except AssertionError:
            continue
        raise RuntimeError(f"{label}: comparator failed to catch 1-bit spoil at {where}")


def mix_fp64(wide: np.ndarray, norm: np.ndarray, down: np.ndarray, up: np.ndarray, block: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
    rows = wide.shape[0]
    w64 = wide.reshape(rows, STREAMS, CHANNELS).astype(np.float64)
    n64 = norm.reshape(STREAMS, CHANNELS).astype(np.float64)
    rms = np.sqrt(np.mean(w64 * w64, axis=2, keepdims=True) + 1e-6)
    x = (w64 / rms) * (1.0 + n64[None, :, :])
    x_flat = x.reshape(rows, 8192)
    z_pre = (x_flat @ down.astype(np.float64).T) * 0.25
    z = z_pre / (1.0 + np.exp(-z_pre))
    m = 1.0 / (1.0 + np.exp(-(z @ up.astype(np.float64).T)))
    xm = (x_flat * m).reshape(rows, STREAMS, CHANNELS)
    hidden = np.mean(xm, axis=1)
    if block is not None:
        g_pre = (x_flat @ block.astype(np.float64).T) * 0.25
        gains = 2.0 / (1.0 + np.exp(-g_pre))
    else:
        gains = np.zeros((rows, STREAMS), dtype=np.float64)
    return hidden, gains


def fp64_stats(got: np.ndarray, ref: np.ndarray) -> str:
    diff = np.abs(got.astype(np.float64) - ref)
    rel = np.linalg.norm(diff) / max(1e-12, np.linalg.norm(ref))
    if got.dtype == HALF:
        off16 = int(np.count_nonzero(got.view(np.uint16) != ref.astype(HALF).view(np.uint16)))
        return f"max={diff.max():.3e} rel={rel:.3e} off16={off16}"
    return f"max={diff.max():.3e} rel={rel:.3e}"


def load_capture_mix(data: Path) -> dict:
    meta = json.loads((data / "capture-129/state_mix.json").read_text())
    pack = data / "cut/rank0.hpk"

    def read_w(name: str, shape: tuple[int, ...]) -> np.ndarray:
        off, nbytes = meta["weights"][name]
        arr = np.fromfile(pack, HALF, nbytes // 2, offset=off).reshape(shape)
        assert arr.nbytes == nbytes
        return arr

    rows = meta["args"]["rows"]
    return {
        "rows": rows,
        "norm": read_w("norm", (STREAMS, CHANNELS)),
        "down": read_w("down", (RANK, 8192)),
        "up": read_w("up", (8192, RANK)),
        "block": read_w("block", (STREAMS, 8192)),
        "wide": np.fromfile(data / "capture-129/state_mix.wide.in", F32).reshape(rows, 8192),
        "hidden_gold": np.fromfile(data / "capture-129/state_mix.hidden.out", HALF).reshape(rows, CHANNELS),
        "gains_gold": np.fromfile(data / "capture-129/state_mix.gains.out", F32).reshape(rows, STREAMS),
    }


def run_mix(card: Card, kind: Kind, wide: np.ndarray, norm: Room, down: Room, up: Room, block: Room | None, result: np.ndarray | None = None, gains_in: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rows = wide.shape[0]
    r_wide = Room(card, np.ascontiguousarray(wide))
    r_hid = Room(card, np.full((rows, CHANNELS), np.nan, HALF))
    r_gains = Room(card, np.ascontiguousarray(gains_in) if gains_in is not None else np.full((rows, STREAMS), np.nan, F32))
    r_scr = Room(card, np.zeros((rows, STRIDE), F32))
    r_res = Room(card, np.ascontiguousarray(result)) if result is not None else None
    try:
        if r_res is not None:
            call = kind.door(
                "add_mix",
                rows=rows, result=r_res, wide=r_wide, norm=norm, down=down, up=up,
                block=block, hidden=r_hid, gains=r_gains, scratch=r_scr,
            )
        else:
            call = kind.door(
                "mix",
                rows=rows, wide=r_wide, norm=norm, down=down, up=up,
                block=block, hidden=r_hid, gains=r_gains, scratch=r_scr,
            )
        call()
        card.wait()
        return r_hid.get(), r_gains.get(), r_wide.get()
    finally:
        for r in (r_wide, r_hid, r_gains, r_scr, r_res):
            if r is not None:
                r.free()


def check_all(card: Card, old_st: Kind, new_st: Kind, data: Path | None, allow_fp16: bool, allow_order: bool = False) -> dict | None:
    cap = load_capture_mix(data) if data and (data / "capture-129/state_mix.json").is_file() else None
    if cap is not None:
        r_norm = Room(card, cap["norm"])
        r_down = Room(card, cap["down"])
        r_up = Room(card, cap["up"])
        r_block = Room(card, cap["block"])
        try:
            oh, og, _ = run_mix(card, old_st, cap["wide"], r_norm, r_down, r_up, r_block)
            nh, ng, _ = run_mix(card, new_st, cap["wide"], r_norm, r_down, r_up, r_block)
            gold_rel = float(np.linalg.norm(oh.astype(np.float64) - cap["hidden_gold"].astype(np.float64)) / max(1e-12, np.linalg.norm(cap["hidden_gold"].astype(np.float64))))
            assert gold_rel < 2e-3, f"base hidden vs gold rel={gold_rel}"
            ref_h, ref_g = mix_fp64(cap["wide"], cap["norm"], cap["down"], cap["up"], cap["block"])
            if allow_fp16 or allow_order:
                if not allow_order:
                    assert_exact(ng, og, "capture-129 gains")
                diffs = int(np.count_nonzero(nh.view(np.uint16) != oh.view(np.uint16)))
                print(
                    f"FP64 capture-129 hidden: old({fp64_stats(oh, ref_h)}) new({fp64_stats(nh, ref_h)}) "
                    f"diffs={diffs}/{oh.size}"
                )
                g_note = "bitwise=EXACT" if not allow_order else f"diffs={int(np.count_nonzero(ng.view(np.uint32) != og.view(np.uint32)))}/{og.size}"
                print(f"FP64 capture-129 gains : old({fp64_stats(og, ref_g)}) new({fp64_stats(ng, ref_g)}) {g_note}")
                diff = np.abs(nh.astype(np.float64) - ref_h)
                rel = np.linalg.norm(diff) / max(1e-12, np.linalg.norm(ref_h))
                assert np.isfinite(diff).all() and rel < 2e-3, f"FP64 hidden rel too large: {rel}"
                gdiff = np.abs(ng.astype(np.float64) - ref_g)
                grel = np.linalg.norm(gdiff) / max(1e-12, np.linalg.norm(ref_g))
                assert np.isfinite(gdiff).all() and grel < 5e-4, f"FP64 gains rel too large: {grel}"
            else:
                assert_exact(nh, oh, "capture-129 state_mix hidden")
                assert_exact(ng, og, "capture-129 state_mix gains")
                verify_spoiled_caught(nh, oh, "capture-129 hidden spoil")
                verify_spoiled_caught(ng, og, "capture-129 gains spoil")
                sha = hashlib.sha256(nh.tobytes()).hexdigest()[:16]
                print(
                    f"OK capture-129 state_mix (129 rows) sha256={sha} bitwise=EXACT | "
                    f"FP64 hidden: {fp64_stats(nh, ref_h)}"
                )
        finally:
            for r in (r_norm, r_down, r_up, r_block):
                r.free()

    rng = np.random.default_rng(20270104)
    norm_h = (cap["norm"] if cap else (rng.standard_normal((STREAMS, CHANNELS)) * 0.1).astype(HALF))
    down_h = (cap["down"] if cap else (rng.standard_normal((RANK, 8192)) * 0.04).astype(HALF))
    up_h = (cap["up"] if cap else (rng.standard_normal((8192, RANK)) * 0.04).astype(HALF))
    block_h = (cap["block"] if cap else (rng.standard_normal((STREAMS, 8192)) * 0.04).astype(HALF))
    max_rows = 4096
    wide_full = (rng.standard_normal((max_rows, 8192)) * 0.5).astype(F32)
    if cap is not None:
        wide_full[:cap["rows"]] = cap["wide"]
    res_full = (rng.standard_normal((max_rows, CHANNELS)) * 0.3).astype(HALF)
    gains_full = (rng.uniform(0.1, 1.9, size=(max_rows, STREAMS))).astype(F32)

    r_norm = Room(card, norm_h)
    r_down = Room(card, down_h)
    r_up = Room(card, up_h)
    r_block = Room(card, block_h)
    try:
        row_cases = (1, 7, 8, 9, 17, 32, 33, 64, 128, 129, 256, 257, 513, 1024, 4096)
        prefix_h: dict[tuple[bool, bool], np.ndarray] = {}
        prefix_g: dict[tuple[bool, bool], np.ndarray] = {}
        checked = 0
        for use_add in (False, True):
            for use_block in (True, False):
                blk = r_block if use_block else None
                for rows in row_cases:
                    if not use_block and rows not in (8, 9, 33, 129, 257, 4096):
                        continue
                    w_in = wide_full[:rows]
                    r_in = res_full[:rows] if use_add else None
                    g_in = gains_full[:rows] if use_add else None
                    oh, og, ow = run_mix(card, old_st, w_in, r_norm, r_down, r_up, blk, r_in, g_in)
                    nh, ng, nw = run_mix(card, new_st, w_in, r_norm, r_down, r_up, blk, r_in, g_in)
                    lbl = f"{'add_mix' if use_add else 'mix'} block={int(use_block)} rows={rows}"
                    assert_exact(nw, ow, lbl + " wide")
                    if not allow_order:
                        assert_exact(ng, og, lbl + " gains")
                    else:
                        gdiff = np.abs(ng.astype(np.float64) - og.astype(np.float64))
                        grel = np.linalg.norm(gdiff) / max(1e-12, np.linalg.norm(og.astype(np.float64)))
                        assert np.isfinite(gdiff).all() and grel < 5e-4, f"{lbl} gains: rel={grel}"
                    if not (allow_fp16 or allow_order):
                        assert_exact(nh, oh, lbl + " hidden")
                        if checked == 0:
                            verify_spoiled_caught(nh, oh, lbl + " hidden spoil")
                            verify_spoiled_caught(ng, og, lbl + " gains spoil")
                            verify_spoiled_caught(nw, ow, lbl + " wide spoil")
                    else:
                        diff = np.abs(nh.astype(np.float64) - oh.astype(np.float64))
                        rel = np.linalg.norm(diff) / max(1e-12, np.linalg.norm(oh.astype(np.float64)))
                        assert np.isfinite(diff).all() and rel < 2e-3, f"{lbl}: rel={rel}"
                    key = (use_add, use_block)
                    if rows == 33:
                        prefix_h[(use_add, use_block, 33)], prefix_g[(use_add, use_block, 33)] = nh.copy(), ng.copy()
                    elif rows == 129:
                        prefix_h[key], prefix_g[key] = nh.copy(), ng.copy()
                        if (use_add, use_block, 33) in prefix_h:
                            assert_exact(nh[:33], prefix_h[(use_add, use_block, 33)], lbl + " prefix-33 hidden")
                            assert_exact(ng[:33], prefix_g[(use_add, use_block, 33)], lbl + " prefix-33 gains")
                    elif rows == 4096:
                        assert_exact(nh[:129], prefix_h[key], lbl + " prefix hidden")
                        assert_exact(ng[:129], prefix_g[key], lbl + " prefix gains")
                        if (use_add, use_block, 33) in prefix_h:
                            assert_exact(nh[:33], prefix_h[(use_add, use_block, 33)], lbl + " prefix-33 hidden")
                            assert_exact(ng[:33], prefix_g[(use_add, use_block, 33)], lbl + " prefix-33 gains")
                    checked += 1
        mode = (
            "FP64-order (wide EXACT, hidden/gains FP64-checked)"
            if allow_order
            else ("FP16-blend (gains/wide EXACT, hidden FP64-checked)" if allow_fp16 else "bitwise=EXACT + spoiled caught")
        )
        print(f"OK state_mix/state_add_mix: {checked} cases ({mode}) + prefix-invariant (33..4096)")
    finally:
        for r in (r_norm, r_down, r_up, r_block):
            r.free()
    return cap


def time_mix(card: Card, old_st: Kind, new_st: Kind, cap: dict | None, do_times: bool) -> None:
    rng = np.random.default_rng(77)
    norm_h = cap["norm"] if cap else (rng.standard_normal((STREAMS, CHANNELS)) * 0.1).astype(HALF)
    down_h = cap["down"] if cap else (rng.standard_normal((RANK, 8192)) * 0.04).astype(HALF)
    up_h = cap["up"] if cap else (rng.standard_normal((8192, RANK)) * 0.04).astype(HALF)
    block_h = cap["block"] if cap else (rng.standard_normal((STREAMS, 8192)) * 0.04).astype(HALF)

    r_norm = Room(card, norm_h)
    r_down = Room(card, down_h)
    r_up = Room(card, up_h)
    r_block = Room(card, block_h)
    try:
        cases = (
            ("state_add_mix 64 (block)", True, True, 64),
            ("state_add_mix 128 (block)", True, True, 128),
            ("state_add_mix 256 (block)", True, True, 256),
            ("state_add_mix 512 (block)", True, True, 512),
            ("state_add_mix 1024 (block)", True, True, 1024),
            ("state_add_mix 4096 (block)", True, True, 4096),
            ("state_mix 4096 (block)", False, True, 4096),
            ("state_mix 4096 (final/no block)", False, False, 4096),
        )
        for label, use_add, use_block, rows in cases:
            wide_h = (rng.standard_normal((rows, 8192)) * 0.5).astype(F32)
            res_h = (rng.standard_normal((rows, CHANNELS)) * 0.3).astype(HALF)
            gains_h = rng.uniform(0.1, 1.9, size=(rows, STREAMS)).astype(F32)
            r_wide = Room(card, wide_h)
            r_res = Room(card, res_h)
            r_hid = Room(card, np.zeros((rows, CHANNELS), HALF))
            r_gains = Room(card, gains_h)
            r_scr = Room(card, np.zeros((rows, STRIDE), F32))
            blk = r_block if use_block else None
            try:
                if use_add:
                    c_old = old_st.door("add_mix", rows=rows, result=r_res, wide=r_wide, norm=r_norm, down=r_down, up=r_up, block=blk, hidden=r_hid, gains=r_gains, scratch=r_scr)
                    c_new = new_st.door("add_mix", rows=rows, result=r_res, wide=r_wide, norm=r_norm, down=r_down, up=r_up, block=blk, hidden=r_hid, gains=r_gains, scratch=r_scr)
                else:
                    c_old = old_st.door("mix", rows=rows, wide=r_wide, norm=r_norm, down=r_down, up=r_up, block=blk, hidden=r_hid, gains=r_gains, scratch=r_scr)
                    c_new = new_st.door("mix", rows=rows, wide=r_wide, norm=r_norm, down=r_down, up=r_up, block=blk, hidden=r_hid, gains=r_gains, scratch=r_scr)
                c_old()
                c_new()
                card.wait()
                if not do_times:
                    continue
                for _ in range(2):
                    c_old()
                    c_new()
                card.wait()
                reps = 4 if rows == 4096 else 10
                old_t, new_t = [], []
                for p in range(12):
                    if p % 2 == 0:
                        t_o = card.microseconds(c_old, reps)
                        t_n = card.microseconds(c_new, reps)
                    else:
                        t_n = card.microseconds(c_new, reps)
                        t_o = card.microseconds(c_old, reps)
                    old_t.append(t_o)
                    new_t.append(t_n)
                mo, mn = float(np.median(old_t)), float(np.median(new_t))
                wins = sum(1 for a, b in zip(old_t, new_t) if b < a)
                delta = (mn - mo) / mo * 100.0
                extra = f" | 81x={(mn - mo) * 81 / 1000.0:+.2f} ms/pass"
                print(f"ABAB {label:32s}: old={mo:7.1f} us -> new={mn:7.1f} us ({delta:+6.2f}%) wins={wins}/12{extra}", flush=True)
            finally:
                for r in (r_wide, r_res, r_hid, r_gains, r_scr):
                    r.free()
    finally:
        for r in (r_norm, r_down, r_up, r_block):
            r.free()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("lib_dir", type=Path)
    ap.add_argument("data_dir", type=Path, nargs="?", default=None)
    ap.add_argument("--times", action="store_true")
    ap.add_argument("--allow-fp16", action="store_true")
    ap.add_argument("--allow-order", action="store_true")
    ap.add_argument("--ref", type=str, default="base")
    args = ap.parse_args()

    new_dir = args.lib_dir.resolve()
    base_dir = new_dir.parent.parent / args.ref / new_dir.name
    assert (base_dir / "libhoneypot_state.so").is_file(), f"missing {args.ref} state in {base_dir}"

    card = Card(0)
    print(f"Card: {card.name} | new={new_dir} | base={base_dir}", flush=True)
    old_st = Kind(card, base_dir, "state")
    new_st = Kind(card, new_dir, "state")
    cap = check_all(card, old_st, new_st, args.data_dir, args.allow_fp16, args.allow_order)
    time_mix(card, old_st, new_st, cap, args.times)
    print("PASS", flush=True)


if __name__ == "__main__":
    main()
