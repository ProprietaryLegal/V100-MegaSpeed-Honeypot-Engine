# SPDX-License-Identifier: Apache-2.0
"""Check FP64 error and ABAB time tiles::multiply vs baseline dense::many at one-card Qwen4 shapes."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from card import Card, Gate, Kind, Room  # noqa: E402

HALF = np.float16

SHAPES = (
    ("Delta proj 4096x2048x12352", 4096, 2048, 12352),
    ("Indexed proj 4096x2048x9856", 4096, 2048, 9856),
    ("Heads out 4096x4096x2048", 4096, 4096, 2048),
    ("Shared gate 4096x2048x1024", 4096, 2048, 1024),
    ("Shared down 4096x512x2048", 4096, 512, 2048),
    ("Delta proj 513x2048x12352", 513, 2048, 12352),
    ("Narrow 256 r=512", 512, 2048, 256),
    ("Narrow 256 r=1024", 1024, 2048, 256),
    ("Narrow 512 r=512", 512, 2048, 512),
    ("Narrow 512 r=1024", 1024, 2048, 512),
    ("Narrow 256 r=4096", 4096, 2048, 256),
)


def load_pack(pack: Path, name: str, shape: tuple[int, int]) -> np.ndarray:
    with pack.open("rb") as f:
        prefix = f.read(24)
        head = json.loads(f.read(int.from_bytes(prefix[12:16], "little")))
    start = pack.stat().st_size - head["data_bytes"]
    t = next(t for t in head["tensors"] if t["name"] == name)
    return np.array(np.memmap(pack, dtype=HALF, mode="r", offset=start + t["offset"], shape=shape))


def report_fp64(label: str, got_old: np.ndarray, got_new: np.ndarray, x: np.ndarray, w: np.ndarray) -> None:
    ref = x.astype(np.float64) @ w.astype(np.float64).T
    ref16 = ref.astype(HALF).view(np.uint16)
    def stats(arr: np.ndarray) -> tuple[float, float, int]:
        d = np.abs(arr.astype(np.float64) - ref)
        rel = float(np.linalg.norm(d) / max(1e-12, np.linalg.norm(ref)))
        off = int(np.sum(arr.view(np.uint16) != ref16))
        return float(d.max()), rel, off
    mo, ro, oo = stats(got_old)
    mn, rn, on = stats(got_new)
    diffs = int(np.sum(got_old.view(np.uint16) != got_new.view(np.uint16)))
    assert np.isfinite(got_new).all() and rn < 1e-3, f"{label}: bad FP64 rel {rn}"
    print(
        f"FP64 {label:28s}: old(max={mo:.2e} rel={ro:.2e} off16={oo:5d}) "
        f"new(max={mn:.2e} rel={rn:.2e} off16={on:5d}) diffs={diffs}/{got_new.size}",
        flush=True,
    )


def check_experts_shared(card: Card, base_dir: Path, lib_dir: Path, times: bool) -> None:
    if not (lib_dir / "libhoneypot_experts.so").is_file() or not (base_dir / "libhoneypot_experts.so").is_file():
        return
    old_e = Kind(card, base_dir, "experts")
    new_e = Kind(card, lib_dir, "experts")
    rng = np.random.default_rng(20270109)
    gate_h = (rng.standard_normal((512, 2048)) * 0.08).astype(HALF)
    up_h = (rng.standard_normal((512, 2048)) * 0.08).astype(HALF)
    down_h = (rng.standard_normal((2048, 512)) * 0.08).astype(HALF)
    byp_h = (rng.standard_normal((2048,)) * 0.08).astype(HALF)
    r_gate, r_up, r_down, r_byp = Room(card, gate_h), Room(card, up_h), Room(card, down_h), Room(card, byp_h)
    try:
        ref129 = None
        for rows in (8, 32, 33, 129, 513, 4096):
            x_h = (rng.standard_normal((rows, 2048)) * 0.35).astype(HALF)
            rt_h = (rng.standard_normal((rows, 2048)) * 0.35).astype(np.float32)
            r_x, r_rt = Room(card, x_h), Room(card, rt_h)
            r_mo, r_ro = Room(card, np.full((rows, 512), np.nan, HALF)), Room(card, np.full((rows, 2048), np.nan, HALF))
            r_mn, r_rn = Room(card, np.full((rows, 512), np.nan, HALF)), Room(card, np.full((rows, 2048), np.nan, HALF))
            try:
                co = old_e.door("shared", rows=rows, hidden=r_x, routed=r_rt, gate=r_gate, up=r_up, down=r_down, bypass=r_byp, middle=r_mo, result=r_ro)
                cn = new_e.door("shared", rows=rows, hidden=r_x, routed=r_rt, gate=r_gate, up=r_up, down=r_down, bypass=r_byp, middle=r_mn, result=r_rn)
                co()
                cn()
                card.wait()
                go, gn = r_ro.get(), r_rn.get()
                if rows <= 32:
                    assert np.array_equal(gn.view(np.uint16), go.view(np.uint16)), f"experts_shared({rows}) changed"
                else:
                    d = np.abs(gn.astype(np.float64) - go.astype(np.float64))
                    rel = float(np.linalg.norm(d) / max(1e-12, np.linalg.norm(go.astype(np.float64))))
                    assert np.isfinite(gn).all() and rel < 1e-3, f"experts_shared({rows}) rel={rel}"
                if rows == 4096 and times:
                    for _ in range(3):
                        co()
                        cn()
                    card.wait()
                    t_o, t_n = [], []
                    for lap in range(12):
                        if lap % 2 == 0:
                            t_o.append(card.microseconds(co, 8))
                            t_n.append(card.microseconds(cn, 8))
                        else:
                            t_n.append(card.microseconds(cn, 8))
                            t_o.append(card.microseconds(co, 8))
                    mo, mn = float(np.median(t_o)), float(np.median(t_n))
                    wins = sum(n < o for o, n in zip(t_o, t_n))
                    print(
                        f"ABAB experts_shared 4096        : old={mo:7.1f} us -> new={mn:7.1f} us "
                        f"({(mn-mo)/mo*100:+6.2f}%) wins={wins}/12 | 40x={(mn-mo)*40/1000:+.2f} ms/pass",
                        flush=True,
                    )
            finally:
                for r in (r_x, r_rt, r_mo, r_ro, r_mn, r_rn):
                    r.free()
        print("OK experts_shared: rows 8..4096 verified (<=32 bitwise=EXACT, >32 rel<1e-3)", flush=True)
    finally:
        for r in (r_gate, r_up, r_down, r_byp):
            r.free()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("libs", type=Path)
    parser.add_argument("data", type=Path, nargs="?", default=None)
    parser.add_argument("--times", action="store_true")
    args = parser.parse_args()

    lib_dir = args.libs.resolve()
    base_dir = (lib_dir.parents[1] / "base" / lib_dir.name).resolve()
    card = Card(0)
    print(f"Card: {card.name} | new={lib_dir} | base={base_dir}", flush=True)
    old_mul = Kind(card, base_dir, "multiply")
    new_mul = Kind(card, lib_dir, "multiply")
    assert old_mul.lib._handle != new_mul.lib._handle
    gate = Gate(card)

    # Confirm Nano shapes stay 100% bitwise exact!
    rng_n = np.random.default_rng(1234)
    for w_n, c_n in ((4096, 3072), (3072, 4632), (3072, 3072)):
        rx = Room(card, (rng_n.standard_normal((129, w_n)) * 0.35).astype(HALF))
        rw = Room(card, (rng_n.standard_normal((c_n, w_n)) * 0.08).astype(HALF))
        ro = Room(card, np.full((129, c_n), np.nan, HALF))
        rn = Room(card, np.full((129, c_n), np.nan, HALF))
        try:
            old_mul.door("half_rows", rows=129, width=w_n, columns=c_n, input=rx, matrix=rw, output=ro)()
            new_mul.door("half_rows", rows=129, width=w_n, columns=c_n, input=rx, matrix=rw, output=rn)()
            card.wait()
            assert np.array_equal(rn.get().view(np.uint16), ro.get().view(np.uint16)), f"Nano shape {w_n}x{c_n} changed!"
        finally:
            for r in (rx, rw, ro, rn):
                r.free()
    print("OK Nano shapes (4096x3072, 3072x4632, 3072x3072): bitwise=EXACT", flush=True)

    # Real captured rows + real pack weights FP64 check (and row-invariance check)
    if args.data and (args.data / "tp1/rank0.hpk").is_file():
        pack = args.data / "tp1/rank0.hpk"
        cap = np.fromfile(args.data / "capture-129/multiply_half_rows.input.in", HALF).reshape(-1, 2048)
        x_513 = np.ascontiguousarray(cap[np.arange(513) % len(cap)])
        x_4096 = np.ascontiguousarray(cap[np.arange(4096) % len(cap)])
        for name, cols in (
            ("layers.0.linear_attn.in_proj_qkv.weight", 12352),
            ("layers.3.self_attn.q_proj.weight", 9856),
        ):
            w = load_pack(pack, name, (cols, 2048))
            rw = Room(card, w)
            rx513, rx4096 = Room(card, x_513), Room(card, x_4096)
            ro, rn, rn513 = Room(card, np.full((4096, cols), np.nan, HALF)), Room(card, np.full((4096, cols), np.nan, HALF)), Room(card, np.full((513, cols), np.nan, HALF))
            try:
                c_new = new_mul.door("half_rows", rows=4096, width=2048, columns=cols, input=rx4096, matrix=rw, output=rn)
                assert gate.lets(c_new), "tiles::multiply waited on queue"
                old_mul.door("half_rows", rows=4096, width=2048, columns=cols, input=rx4096, matrix=rw, output=ro)()
                c_new()
                new_mul.door("half_rows", rows=513, width=2048, columns=cols, input=rx513, matrix=rw, output=rn513)()
                card.wait()
                got_o, got_n, got_513 = ro.get(), rn.get(), rn513.get()
                assert np.array_equal(got_n[:513].view(np.uint16), got_513.view(np.uint16)), f"{name}: 513 != 4096[:513]"
                report_fp64(f"real:{cols}", got_o[:len(cap)], got_n[:len(cap)], cap, w)
            finally:
                for r in (rw, rx513, rx4096, ro, rn, rn513):
                    r.free()

    # Check all timed shapes (FP64 + guards) and optionally ABAB time
    rng = np.random.default_rng(20270104)
    for label, rows, width, cols in SHAPES:
        w_bytes = cols * width * 2
        copies = max(2, min(8, (24 * 1024 * 1024 + w_bytes - 1) // w_bytes)) if args.times else 1
        x_h = (rng.standard_normal((rows, width)) * 0.35).astype(HALF)
        w_hs = [(rng.standard_normal((cols, width)) * 0.08).astype(HALF) for _ in range(copies)]
        r_x = Room(card, x_h)
        r_ws = [Room(card, w) for w in w_hs]
        r_o = Room(card, np.full((rows, cols), np.nan, HALF))
        r_n = Room(card, np.full((rows, cols), np.nan, HALF))
        try:
            old_calls = [old_mul.door("half_rows", rows=rows, width=width, columns=cols, input=r_x, matrix=rw, output=r_o) for rw in r_ws]
            new_calls = [new_mul.door("half_rows", rows=rows, width=width, columns=cols, input=r_x, matrix=rw, output=r_n) for rw in r_ws]
            old_calls[0]()
            new_calls[0]()
            card.wait()
            got_o, got_n = r_o.get(), r_n.get()
            report_fp64(label, got_o[:16], got_n[:16], x_h[:16], w_hs[0])
            if args.times:
                def run_old() -> None:
                    for c in old_calls:
                        c()
                def run_new() -> None:
                    for c in new_calls:
                        c()
                for _ in range(3):
                    run_old()
                    run_new()
                card.wait()
                laps = 12
                reps = max(2, 16 // copies)
                t_o, t_n = [], []
                for lap in range(laps):
                    if lap % 2 == 0:
                        t_o.append(card.microseconds(run_old, reps) / copies)
                        t_n.append(card.microseconds(run_new, reps) / copies)
                    else:
                        t_n.append(card.microseconds(run_new, reps) / copies)
                        t_o.append(card.microseconds(run_old, reps) / copies)
                mo, mn = float(np.median(t_o)), float(np.median(t_n))
                flops = 2.0 * rows * width * cols
                tfo, tfn = flops / (mo * 1e-6) / 1e12, flops / (mn * 1e-6) / 1e12
                wins = sum(n < o for o, n in zip(t_o, t_n))
                pct = (mn - mo) / mo * 100.0
                print(
                    f"ABAB {label:28s}: old={mo:7.1f} us ({tfo:4.1f}T) -> new={mn:7.1f} us ({tfn:4.1f}T) "
                    f"({pct:+6.2f}%) wins={wins}/{laps}",
                    flush=True,
                )
        finally:
            r_x.free()
            r_o.free()
            r_n.free()
            for rw in r_ws:
                rw.free()
    check_experts_shared(card, base_dir, lib_dir, args.times)
    print("PASS", flush=True)


if __name__ == "__main__":
    main()
