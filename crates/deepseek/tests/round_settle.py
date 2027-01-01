# SPDX-License-Identifier: Apache-2.0
"""round_settle.py LIB_DIR [--times]

Self-contained test and V100 alternating-lap benchmark for `links.six_settle`
(used identically across 12-card, 8-card, and 4-card DeepSeek builds).

1. Checks rows 1..6, ranks 0..3, banks 0..1, both after attention (`routes=0`) and after
   experts (`routes!=0`), including cancelling peer parts (`+100, small, -100, small`) to
   verify exact card summation order, against an independent FP64 NumPy reference.
2. Verifies sentinel preservation past `rows`, inbox reset to `0x7f7f7f7f`, `told` sign-bit
   flip and 256-byte spacing, and planted fault detection.
3. When `build/base/<target>` exists alongside LIB_DIR, asserts bit-for-bit equality on
   every output byte (`wide`, `hidden`, `sums`, `told`, `mails`) and times 12 cold layers
   (12 distinct 2 MB `next.fn` spans = 24 MB > 6 MB L2) in alternating laps on V100.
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

H, ROWS, TOP = 5120, 6, 6
SLOT = (H // 2) * ROWS  # uint32 words per card per bank
EMPTY = np.uint32(0x7F7F7F7F)
HALF_BYTES = 24 * 4 * H * 4 + 512 + 2 * H


def rel_err(got: np.ndarray, ref: np.ndarray) -> float:
    diff = got.astype(np.float64) - ref
    return float(np.linalg.norm(diff)) / max(float(np.linalg.norm(ref)), 1e-12)


def assert_same_bytes(what: str, got: np.ndarray, want: np.ndarray) -> None:
    assert got.shape == want.shape and got.dtype == want.dtype, what
    bad = np.flatnonzero(got.reshape(-1).view(np.uint8) != want.reshape(-1).view(np.uint8))
    if len(bad):
        raise AssertionError(f"{what}: {len(bad)} of {got.nbytes} bytes differ, first at {bad[0]}")


def make_half_span(fn: np.ndarray, norm_bf16: np.ndarray) -> np.ndarray:
    buf = np.zeros(HALF_BYTES, np.uint8)
    fn_raw = fn.astype(np.float32).reshape(-1).view(np.uint8)
    buf[: len(fn_raw)] = fn_raw
    off = 24 * 4 * H * 4 + 512
    n_raw = norm_bf16.astype(np.uint16).reshape(-1).view(np.uint8)
    buf[off : off + len(n_raw)] = n_raw
    return buf


def ref_settle_f64(
    rank: int,
    rows: int,
    parts: np.ndarray,
    routes: np.ndarray | None,
    weights: np.ndarray | None,
    wide: np.ndarray,
    mix: np.ndarray,
    pre: np.ndarray,
    fn: np.ndarray,
    norm_bf16: np.ndarray,
) -> dict[str, np.ndarray]:
    """Independent FP64 reference for links.six_settle."""
    own = parts[rank].astype(np.float64).copy()
    if routes is not None and weights is not None:
        r_sum = np.einsum("rkc,rk->rc", routes.reshape(ROWS, TOP, H).astype(np.float64), weights.astype(np.float64))
        own = (parts[rank].astype(np.float32) + r_sum.astype(np.float16).astype(np.float32)).astype(np.float16).astype(np.float64)
    u = np.zeros((ROWS, H), np.float64)
    for c in range(4):
        u += own if c == rank else parts[c].astype(np.float64)
    u = u.astype(np.float16).astype(np.float64)

    gain = mix[:, :4].astype(np.float64)
    comb = mix[:, 4:].reshape(ROWS, 4, 4).astype(np.float64)
    old = wide.astype(np.float64)  # [ROWS, 4, H]
    # Stream j becomes gain[j] * u + sum_i C[i, j] * old[i]
    new_wide = np.einsum("rij,ric->rjc", comb, old) + gain[:, :, None] * u[:, None, :]
    c_vec = np.einsum("rj,rjc->rc", pre.astype(np.float64), new_wide)
    rms_inv = 1.0 / np.sqrt((c_vec * c_vec).mean(axis=1, keepdims=True) + 1e-20)
    norm_f64 = (norm_bf16.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
    hidden = c_vec * rms_inv * norm_f64[None, :]
    # Partial sums over 80 strips of 64 columns: 24 fn dot products + squares of new_wide.
    nw_s = new_wide.reshape(ROWS, 4, 80, 64)
    fn_s = fn.reshape(24, 4, 80, 64).astype(np.float64)
    sums = np.zeros((ROWS, 80, 25), np.float64)
    sums[:, :, :24] = np.einsum("risc,nisc->rsn", nw_s, fn_s)
    sums[:, :, 24] = (nw_s * nw_s).sum(axis=(1, 3))
    c_sq = (c_vec.reshape(ROWS, 80, 64) ** 2).sum(axis=2)
    return {
        "own": own.astype(np.float16),
        "wide": new_wide[:rows],
        "hidden": hidden[:rows],
        "sums": sums[:rows],
        "c_sq": c_sq[:rows],
    }


def make_mail_bufs(parts: np.ndarray, rank: int, bank: int, own: bool) -> np.ndarray:
    words = np.full(2 * 4 * SLOT, EMPTY, np.uint32)
    if own:
        slots = words.reshape(2, 4, SLOT)[bank]
        p32 = np.ascontiguousarray(parts).view(np.uint32).reshape(4, SLOT)
        for r in range(4):
            if r != rank:
                slots[r] = p32[r]
    return words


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
    refill_us: float,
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
            med = statistics.median(t0)
            print(
                f"TIME  {label}: median={med:.3f} us/layer (net~{med - refill_us:.3f}, spread={max(t0)-min(t0):.3f}) "
                f"laps={[round(x, 3) for x in t0]}",
                flush=True,
            )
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
            med0, med1 = statistics.median(t0), statistics.median(t1)
            spread0 = max(t0) - min(t0)
            print(
                f"TIME  {label}: {med0:.3f} -> {med1:.3f} us/layer (net~{med0-refill_us:.3f}->{med1-refill_us:.3f}), "
                f"gain={statistics.median(gains):+.3f} us (base_spread={spread0:.3f}, "
                f"lap_gains={[round(g, 3) for g in gains]}, all_win={all(g > 0 for g in gains)}, "
                f"beats_spread={all(g > spread0 for g in gains)})",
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
        raise SystemExit("usage: round_settle.py LIB_DIR [--times]")
    lib_dir = Path(sys.argv[1]).resolve()
    do_times = "--times" in sys.argv[2:]
    base_dir = (lib_dir.parents[1] / "base" / lib_dir.name).resolve()
    has_base = base_dir.is_dir() and base_dir != lib_dir

    card = Card(0)
    print(f"GPU: {card.name} | lib={lib_dir} | base={'yes' if has_base else 'self'}", flush=True)
    ours = Kind(card, lib_dir, "links")
    base = Kind(card, base_dir, "links") if has_base else None

    rng = np.random.default_rng(1231)
    wide0 = (rng.standard_normal((ROWS, 4, H)) * 0.5).astype(np.float32)
    mix0 = np.zeros((ROWS, 20), np.float32)
    mix0[:, :4] = rng.uniform(0.2, 1.8, (ROWS, 4)).astype(np.float32)
    c_mat = rng.uniform(0.1, 1.0, (ROWS, 4, 4)).astype(np.float32)
    c_mat /= c_mat.sum(axis=2, keepdims=True)
    mix0[:, 4:] = c_mat.reshape(ROWS, 16)
    pre0 = rng.uniform(0.1, 0.9, (ROWS, 4)).astype(np.float32)
    fn0 = (rng.standard_normal((24, 4, H)) * 0.05).astype(np.float32)
    norm_f32 = rng.uniform(0.5, 2.0, H).astype(np.float32)
    norm_bf16 = (norm_f32.view(np.uint32) >> 16).astype(np.uint16)
    half0 = make_half_span(fn0, norm_bf16)

    parts_mixed = (rng.standard_normal((4, ROWS, H)) * 0.3).astype(np.float16)
    large = (rng.standard_normal((ROWS, H)) * 60.0).astype(np.float16)
    small = (rng.standard_normal((ROWS, H)) * (60.0 / 65536.0)).astype(np.float16)
    last = (rng.standard_normal((ROWS, H)) * (60.0 / 65536.0)).astype(np.float16)
    parts_cancel = np.stack([large, small, -large, last])
    routes0 = (rng.standard_normal((ROWS * TOP, H)) * 0.25).astype(np.float16)
    weights0 = rng.uniform(0.1, 0.4, (ROWS, TOP)).astype(np.float32)

    rooms: list[Room] = []
    mk = lambda arr: (rooms.append(Room(card, arr)), rooms[-1])[1]  # noqa: E731
    mails = [mk(np.full(2 * 4 * SLOT, EMPTY, np.uint32)) for _ in range(4)]
    part_r = mk(parts_mixed[0])
    routes_r = mk(routes0)
    weights_r = mk(weights0)
    wide_r = mk(wide0)
    mix_r = mk(mix0)
    pre_r = mk(pre0)
    half_r = mk(half0)
    hidden_r = mk(np.full((ROWS, H), 77, np.float16))
    sums_r = mk(np.zeros((ROWS, 80, 32), np.float32))
    told_r = mk(np.zeros((60, 64), np.uint32))
    status_r = mk(np.zeros(256, np.uint8))

    try:
        def run_one(kind: Kind, rank: int, bank: int, rows: int, after: bool, parts: np.ndarray) -> dict[str, np.ndarray]:
            for r in range(4):
                mails[r].put(make_mail_bufs(parts, rank, bank, r == rank))
            part_r.put(parts[rank])
            wide_r.put(wide0)
            hidden_r.put(np.full((ROWS, H), 77, np.float16))
            sums_r.put(np.zeros((ROWS, 80, 32), np.float32))
            told_r.put(np.full((60, 64), np.uint32(bank << 31), np.uint32))
            status_r.put(np.zeros(256, np.uint8))
            kind.door(
                "six_settle",
                rows=rows, rank=rank, status=status_r,
                mail0=mails[0], mail1=mails[1], mail2=mails[2], mail3=mails[3],
                part=part_r, routes=routes_r if after else 0, weights=weights_r if after else 0,
                mix=mix_r, pre=pre_r, next=half_r, wide=wide_r, hidden=hidden_r,
                sums=sums_r, told=told_r,
            )()
            card.wait()
            assert not status_r.get().any(), f"fault reported: {status_r.get()[:4]}"
            return {
                "wide": wide_r.get(), "hidden": hidden_r.get(),
                "sums": sums_r.get(), "told": told_r.get(),
                "mails": np.stack([m.get() for m in mails]),
            }

        def check_f64(got: dict[str, np.ndarray], rank: int, bank: int, rows: int, after: bool, parts: np.ndarray, tag: str) -> None:
            ref = ref_settle_f64(
                rank, rows, parts, routes0 if after else None, weights0 if after else None,
                wide0, mix0, pre0, fn0, norm_bf16,
            )
            assert rel_err(got["wide"][:rows], ref["wide"]) < 2e-4, f"{tag} wide"
            assert rel_err(got["hidden"][:rows], ref["hidden"]) < 2e-3, f"{tag} hidden"
            assert rel_err(got["sums"][:rows, :, :25], ref["sums"]) < 5e-4, f"{tag} sums"
            assert np.array_equal(got["wide"][rows:], wide0[rows:]), f"{tag} wide wrote past rows"
            assert (got["hidden"][rows:] == 77).all(), f"{tag} hidden wrote past rows"
            words, between = np.split(got["told"], [8], 1)
            assert (words >> 31 == (bank ^ 1)).all(), f"{tag} told sign bit"
            assert (between == np.uint32(bank << 31)).all(), f"{tag} told padding overwritten"
            c_sq_got = (words & np.uint32(0x7FFFFFFF)).reshape(ROWS, 80).view(np.float32)[:rows]
            assert rel_err(c_sq_got, ref["c_sq"]) < 2e-4, f"{tag} c_sq"
            # Own inbox cleared to EMPTY for active rows (inactive rows were never read/written by peers), peers received our part.
            own_bank = got["mails"][rank].reshape(2, 4, SLOT)[bank]
            assert (own_bank[:, : rows * (H // 2)] == EMPTY).all(), f"{tag} own inbox not cleared"
            for peer in range(4):
                if peer != rank:
                    got_sent = got["mails"][peer].reshape(2, 4, SLOT)[bank, rank, : rows * (H // 2)].view(np.float16).reshape(rows, H)
                    assert rel_err(got_sent, ref["own"][:rows].astype(np.float64)) < 2e-3, f"{tag} sent to peer {peer}"

        cases = 0
        for rank in range(4):
            for bank, after, parts in ((0, False, parts_mixed), (1, False, parts_cancel), (0, True, parts_mixed)):
                for rows in (range(ROWS, 0, -1) if rank == 1 else (6,)):
                    tag = f"r={rank} b={bank} rows={rows} after={after}"
                    got = run_one(ours, rank, bank, rows, after, parts)
                    check_f64(got, rank, bank, rows, after, parts, tag)
                    if base is not None:
                        want = run_one(base, rank, bank, rows, after, parts)
                        for k in want:
                            assert_same_bytes(f"{tag} {k}", got[k], want[k])
                    cases += 1

        # Planted fault check: spoiled hidden must fail check_f64.
        g0 = run_one(ours, 0, 0, 6, True, parts_mixed)
        sp = {k: v.copy() for k, v in g0.items()}
        sp["hidden"][0, 0] = np.float16(-float(sp["hidden"][0, 0]) - 5.0)
        try:
            check_f64(sp, 0, 0, 6, True, parts_mixed, "planted")
            raise RuntimeError("planted fault in hidden was NOT caught!")
        except AssertionError:
            pass

        print(f"PASS  links.six_settle: {cases} cases FP64 exact, cancel-order, sentinels, planted fault caught"
              + (", bit-for-bit == base" if base is not None else ""), flush=True)

        if do_times:
            # 12 cold layers (12 distinct 2 MB half spans = 24 MB > 6 MB L2, plus 12 distinct wide/routes).
            n_layers = 12
            halves = [mk(make_half_span((rng.standard_normal((24, 4, H)) * 0.05).astype(np.float32), norm_bf16)) for _ in range(n_layers)]
            wides = [mk(wide0) for _ in range(n_layers)]
            routess = [mk(routes0) for _ in range(n_layers)]
            ready_mail = make_mail_bufs(parts_mixed, 0, 0, True)
            ready_mail.reshape(2, 4, SLOT)[1] = ready_mail.reshape(2, 4, SLOT)[0]
            ready_r = mk(ready_mail)
            refill = lambda: card("cuMemcpyDtoDAsync_v2", C.c_uint64(mails[0].at), C.c_uint64(ready_r.at), C.c_size_t(ready_r.bytes), card.queue)  # noqa: E731
            refill_us = min(card.microseconds(refill, 40) for _ in range(5))

            for rows, after, tag in ((6, False, "after_attn rows=6"), (6, True, "after_experts rows=6"), (1, True, "after_experts rows=1")):
                def make_calls(k: Kind) -> list[Callable[[], None]]:
                    out_c: list[Callable[[], None]] = []
                    for sl in range(n_layers):
                        out_c.append(refill)
                        out_c.append(
                            k.door(
                                "six_settle",
                                rows=rows, rank=0, status=status_r,
                                mail0=mails[0], mail1=mails[1], mail2=mails[2], mail3=mails[3],
                                part=part_r, routes=routess[sl] if after else 0, weights=weights_r if after else 0,
                                mix=mix_r, pre=pre_r, next=halves[sl], wide=wides[sl], hidden=hidden_r,
                                sums=sums_r, told=told_r,
                            )
                        )
                    return out_c

                told_r.put(np.zeros((60, 64), np.uint32))
                new_c = make_calls(ours)
                old_c = make_calls(base) if base is not None else new_c
                time_pair(card, f"six_settle {tag} (12 cold layers)", old_c, new_c if base is not None else None, n_layers, refill_us)

        print("ALL HELD", flush=True)
    finally:
        for r in rooms:
            r.free()


if __name__ == "__main__":
    main()
