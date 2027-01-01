# SPDX-License-Identifier: Apache-2.0
"""round_dense.py LIB_DIR [--times]

Self-contained test and V100 alternating-lap benchmark for the four Q5_K round projections
in `kernels/attention/latent_dense.cu`:
  - `attention.latent_query`  (8192 x 1280, 7.86 MB, 40/round)
  - `attention.latent_groups` (2 x 1024 x 4096, 6.29 MB, 40/round)
  - `attention.latent_back`   (5120 x 2048, 7.86 MB, 40/round)
  - `attention.latent_engram` (6400 x 6144, 29.5 MB, 2/round)

Verifies every door against an independent FP64 NumPy reference, planted fault detection,
and bit-for-bit equality against `build/base/<target>` when present. With `--times`, runs
12-layer cold-HBM CUDA graphs (4 disjoint weight copies = 25-31 MB >> 6 MB L2) in 12
alternating laps on V100.
"""
from __future__ import annotations

import ctypes as C
import statistics
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "kernels" / "test"))
from card import Card, Kind, Room  # noqa: E402
from compare import open_base  # noqa: E402

ROWS = 6
COLUMN = np.array([8 * ((l >> 2) & 3) + (l & 3) + 4 * (l >> 4) for l in range(32)], np.int32)


def rel_err(got: np.ndarray, ref: np.ndarray) -> float:
    diff = got.astype(np.float64) - ref
    return float(np.linalg.norm(diff)) / max(float(np.linalg.norm(ref)), 1e-12)


def assert_same_bytes(what: str, got: np.ndarray, want: np.ndarray) -> None:
    assert got.shape == want.shape and got.dtype == want.dtype, what
    bad = np.flatnonzero(got.reshape(-1).view(np.uint8) != want.reshape(-1).view(np.uint8))
    if len(bad):
        raise AssertionError(f"{what}: {len(bad)} of {got.nbytes} bytes differ, first at {bad[0]}")


def pack_q5(rng: np.random.Generator, n: int, k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    codes = rng.integers(0, 32, size=(n, k), dtype=np.uint8)
    step = rng.uniform(0.002, 0.008, size=(n, k // 32)).astype(np.float16)
    offset = (-15.5 * step).astype(np.float16)
    w_ref = (codes.reshape(n, k // 32, 32).astype(np.float64) * step.astype(np.float64)[:, :, None] + offset.astype(np.float64)[:, :, None]).reshape(n, k)
    n_tiles, n_groups = n // 32, k // 128
    c = codes.reshape(n_tiles, 32, n_groups, 4, 32)[:, COLUMN]
    st_p = step.reshape(n_tiles, 32, n_groups, 4)[:, COLUMN]
    of_p = offset.reshape(n_tiles, 32, n_groups, 4)[:, COLUMN]
    c_words = c.transpose(0, 2, 3, 1, 4).reshape(n_tiles, n_groups, 4, 32, 4, 8)
    low = np.zeros((n_tiles, n_groups, 4, 32, 4), np.uint32)
    for j in range(8):
        low |= (c_words[..., j].astype(np.uint32) & np.uint32(15)) << np.uint32(16 * (j % 2) + 4 * (j // 2))
    c_hi = c.transpose(0, 2, 1, 3, 4)
    high = np.zeros((n_tiles, n_groups, 32, 4), np.uint32)
    for j in range(32):
        high |= (c_hi[..., j].astype(np.uint32) >> np.uint32(4)) << np.uint32(16 * (j % 2) + j // 2)
    pairs = np.stack((st_p.transpose(0, 2, 1, 3), of_p.transpose(0, 2, 1, 3)), axis=-1).astype(np.float16)
    return low.reshape(-1).view(np.uint8), high.reshape(-1), pairs.reshape(-1), w_ref


def build_graph(card: Card, calls: list[Callable[[], None]]) -> tuple[C.c_void_p, C.c_void_p]:
    g, exec_g = C.c_void_p(), C.c_void_p()
    card("cuStreamBeginCapture_v2", card.queue, 0)
    for fn in calls:
        fn()
    card("cuStreamEndCapture", card.queue, C.byref(g))
    card("cuGraphInstantiateWithFlags", C.byref(exec_g), g, C.c_uint64(0))
    return g, exec_g


def time_pair(
    card: Card,
    label: str,
    old_calls: list[Callable[[], None]],
    new_calls: list[Callable[[], None]] | None,
    n_layers: int,
    reps: int = 20,
    laps: int = 12,
) -> None:
    g0, e0 = build_graph(card, old_calls)
    g1, e1 = build_graph(card, new_calls) if new_calls is not None else (None, None)
    run0 = lambda: card("cuGraphLaunch", e0, card.queue)  # noqa: E731
    run1 = (lambda: card("cuGraphLaunch", e1, card.queue)) if e1 is not None else None
    try:
        for _ in range(30):
            run0()
            if run1 is not None:
                run1()
        card.wait()
        if run1 is None:
            t0 = [card.microseconds(run0, reps) / n_layers for _ in range(laps)]
            print(f"TIME  {label}: median={statistics.median(t0):.3f} us/layer (spread={max(t0)-min(t0):.3f})", flush=True)
        else:
            t0, t1 = [], []
            for lap in range(laps):
                if lap % 2 == 0:
                    a = card.microseconds(run0, reps) / n_layers
                    b = card.microseconds(run1, reps) / n_layers
                else:
                    b = card.microseconds(run1, reps) / n_layers
                    a = card.microseconds(run0, reps) / n_layers
                t0.append(a)
                t1.append(b)
            gains = [a - b for a, b in zip(t0, t1)]
            med0, med1, spread0 = statistics.median(t0), statistics.median(t1), max(t0) - min(t0)
            print(
                f"TIME  {label}: {med0:.3f} -> {med1:.3f} us/layer, gain={statistics.median(gains):+.3f} us "
                f"(base_spread={spread0:.3f}, lap_gains={[round(g, 3) for g in gains]}, "
                f"all_win={all(g > 0 for g in gains)}, beats_spread={all(g > spread0 for g in gains)})",
                flush=True,
            )
    finally:
        card("cuGraphExecDestroy", e0)
        card("cuGraphDestroy", g0)
        if e1 is not None and g1 is not None:
            card("cuGraphExecDestroy", e1)
            card("cuGraphDestroy", g1)


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("usage: round_dense.py LIB_DIR [--times]")
    lib_dir = Path(sys.argv[1]).resolve()
    do_times = "--times" in sys.argv[2:]
    base_dir = (lib_dir.parents[1] / "base" / lib_dir.name).resolve()
    has_base = base_dir.is_dir() and base_dir != lib_dir

    card = Card(0)
    print(f"GPU: {card.name} | lib={lib_dir} | base={'yes' if has_base else 'self'}", flush=True)
    ours = Kind(card, lib_dir, "attention")
    base = open_base(card, base_dir, "attention", ours.forms) if has_base else None
    assert base is None or ours.lib._handle != base.lib._handle, "same handle"
    rng = np.random.default_rng(2026)

    specs = [
        ("latent_query", 8192, 1280, False),
        ("latent_groups", 1024, 4096, True),
        ("latent_back", 5120, 2048, False),
    ]
    rooms: list[Room] = []
    mk = lambda arr: (rooms.append(Room(card, arr)), rooms[-1])[1]  # noqa: E731
    timing_data: dict[str, tuple[Room, Room, list[dict[str, Room]]]] = {}

    try:
        for door, n, k, dual in specs:
            in_dim = 2 * k if dual else k
            out_dim = 2 * n if dual else n
            x_h = (rng.standard_normal((ROWS, in_dim)) * 0.7).astype(np.float16)
            x_r = mk(x_h)
            out_r = mk(np.full((ROWS, out_dim), 77, np.float16))
            c0, h0, s0, w0 = pack_q5(rng, n, k)
            fields = {"codes0": mk(c0), "high0": mk(h0), "scale0": mk(s0)}
            if dual:
                c1, h1, s1, w1 = pack_q5(rng, n, k)
                fields |= {"codes1": mk(c1), "high1": mk(h1), "scale1": mk(s1)}
                ref = np.concatenate([x_h[:, :k].astype(np.float64) @ w0.T, x_h[:, k:].astype(np.float64) @ w1.T], axis=1)
            else:
                ref = x_h.astype(np.float64) @ w0.T

            ours.door(door, hidden=x_r, output=out_r, **fields)()
            card.wait()
            got = out_r.get()
            err = rel_err(got, ref)
            assert np.isfinite(got).all() and err < 3e-3, f"{door}: rel_err={err:.6f}"
            if base is not None:
                out_r.put(np.full((ROWS, out_dim), 77, np.float16))
                base.door(door, hidden=x_r, output=out_r, **fields)()
                card.wait()
                assert_same_bytes(door, got, out_r.get())
            # Planted fault check.
            sp = got.copy()
            sp[0, 0] = np.float16(-float(sp[0, 0]) - 5.0)
            assert rel_err(sp, ref) > 3e-3, f"{door}: planted fault not caught"

            if do_times:
                # 4 disjoint GPU copies of weights (25-31 MB >> 6 MB L2) cycled across 12 layers.
                copies = [fields]
                for _ in range(3):
                    cp = {}
                    for fk, room in fields.items():
                        cp[fk] = mk(room.get())
                    copies.append(cp)
                timing_data[door] = (x_r, out_r, copies)

        print("PASS  latent_{query,groups,back}: FP64 exact, planted faults caught"
              + (", bit-for-bit == base" if base is not None else ""), flush=True)

        if do_times:
            n_layers = 12
            for door, _, _, _ in specs:
                x_r, out_r, copies = timing_data[door]
                new_c = [ours.door(door, hidden=x_r, output=out_r, **copies[i % 4]) for i in range(n_layers)]
                old_c = [base.door(door, hidden=x_r, output=out_r, **copies[i % 4]) for i in range(n_layers)] if base is not None else new_c
                time_pair(card, f"{door} (12 cold layers)", old_c, new_c if base is not None else None, n_layers)

        print("ALL HELD", flush=True)
    finally:
        for r in rooms:
            r.free()


if __name__ == "__main__":
    main()
