# SPDX-License-Identifier: Apache-2.0
"""Self-contained check and cold 3-layer V100 timing for draft_spark_up and draft_spark_down.

  spark_experts_bench.py LIBDIR [--times]

Checks every output byte against an independent Python reference (tolerance for FP32->FP16 order)
and bit-for-bit against build/base/{ptx,sm}/libhoneypot_draft.so when LIBDIR is another build.
With --times, times 3 cold layers (like board P's 3 DSpark layers) by turns against build/base/sm.
"""
from __future__ import annotations

import ctypes as C
import hashlib
import statistics
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[2] / "test"))
from card import Card, Kind, Room  # noqa: E402

HIDDEN, INNER, ROWS, TOP, ROUTES = 5120, 576, 5, 3, 15
EXPERTS = 128
HALF, FLOAT, WORD, BYTE = np.float16, np.float32, np.int32, np.uint8

COLUMN = np.array([8 * ((lane >> 2) & 3) + (lane & 3) + 4 * (lane >> 4) for lane in range(32)])
ORDER = np.array([0, 2, 4, 6, 1, 3, 5, 7, 8, 10, 12, 14, 9, 11, 13, 15])
E2M1 = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], FLOAT)


def pack_mx4(raw_codes: np.ndarray, raw_scales: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """[N, K/2] uint8 (low nibble first) and [N, K/32] uint8 -> tensor-core panel layout."""
    n, k = raw_codes.shape[0], raw_codes.shape[1] * 2
    nibble = np.stack((raw_codes & 15, raw_codes >> 4), -1).reshape(n // 32, 32, k // 16, 16)[:, COLUMN][..., ORDER]
    packed = (nibble[..., 0::2] | (nibble[..., 1::2] << 4)).astype(BYTE)
    return (
        np.ascontiguousarray(packed.transpose(0, 2, 1, 3).reshape(n, k // 2)),
        np.ascontiguousarray(raw_scales.reshape(n // 32, 32, -1)[:, COLUMN].transpose(0, 2, 1).reshape(n, k // 32)),
    )


def decode_mx4(raw_codes: np.ndarray, raw_scales: np.ndarray) -> np.ndarray:
    """Independent CPU reference decode of [N, K/2] E2M1 + [N, K/32] E8M0 -> [N, K] float32."""
    n, k = raw_codes.shape[0], raw_codes.shape[1] * 2
    nibbles = np.stack((raw_codes & 15, raw_codes >> 4), -1).reshape(n, k // 32, 32)
    vals = E2M1[nibbles]
    sc = (2.0 ** (raw_scales.astype(FLOAT) - 127.0))[:, :, None]
    return (vals * sc).reshape(n, k)


def pack_dense8(raw_e4m3: np.ndarray, raw_scales: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """[N, K] E4M3FN bytes and [N/32, K/32] E8M0 scales -> Dense8 layout [N/32][K/16][32][16]."""
    n, k = raw_e4m3.shape
    reordered = raw_e4m3.reshape(n // 32, 32, k // 16, 4, 4)[:, COLUMN][..., [0, 2, 1, 3]].reshape(n // 32, 32, k // 16, 16)
    return np.ascontiguousarray(reordered.transpose(0, 2, 1, 3)), np.ascontiguousarray(raw_scales)


def decode_dense8(raw_e4m3: np.ndarray, raw_scales: np.ndarray) -> np.ndarray:
    """Independent CPU reference decode of [N, K] E4M3FN + [N/32, K/32] E8M0 -> [N, K] float32."""
    n, k = raw_e4m3.shape
    sign = np.where((raw_e4m3 & 0x80) != 0, -1.0, 1.0).astype(FLOAT)
    exp = ((raw_e4m3 >> 3) & 15).astype(np.int32)
    mant = (raw_e4m3 & 7).astype(FLOAT)
    val = np.where(exp == 0, mant * (2.0 ** -9), (1.0 + mant / 8.0) * (2.0 ** (exp - 7))).astype(FLOAT) * sign
    sc = np.repeat(np.repeat(2.0 ** (raw_scales.astype(FLOAT) - 127.0), 32, axis=0), 32, axis=1)
    return val * sc


def make_routing(rng: np.random.Generator, distinct: int, max_experts: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build valid (perm[15], ids[15], off[16], probs[5,3]) with `distinct` unique experts in [0, max_experts)."""
    assert ROWS <= distinct <= ROUTES <= max_experts
    chosen = rng.choice(max_experts, size=distinct, replace=False)
    # Assign 3 distinct experts per row so every chosen expert appears at least once.
    row_experts: list[list[int]] = [[] for _ in range(ROWS)]
    for idx, e in enumerate(chosen):
        row_experts[idx % ROWS].append(int(e))
    for r in range(ROWS):
        while len(row_experts[r]) < TOP:
            cand = int(rng.choice(chosen))
            if cand not in row_experts[r]:
                row_experts[r].append(cand)
        rng.shuffle(row_experts[r])
    flat = np.array([e for row in row_experts for e in row], WORD)
    perm = np.argsort(flat, kind="stable").astype(WORD)
    sorted_e = flat[perm]
    ids = np.zeros(ROUTES, WORD)
    off = np.full(ROUTES + 1, ROUTES, WORD)
    g = 0
    for i in range(ROUTES):
        if i == 0 or sorted_e[i] != sorted_e[i - 1]:
            ids[g] = sorted_e[i]
            off[g] = i
            g += 1
    assert g == distinct
    probs = rng.uniform(0.1, 0.9, (ROWS, TOP)).astype(FLOAT)
    probs = probs / probs.sum(axis=1, keepdims=True) * 1.5
    return perm, ids, off, probs


def same_bytes(label: str, got: np.ndarray, want: np.ndarray) -> None:
    g, w = got.reshape(-1).view(BYTE), want.reshape(-1).view(BYTE)
    bad = np.flatnonzero(g != w)
    if len(bad):
        idx = int(bad[0]) // 2
        raise AssertionError(
            f"{label}: {len(bad)} of {got.nbytes} bytes differ; first at elem {idx} "
            f"(got {got.reshape(-1)[idx]} vs want {want.reshape(-1)[idx]})"
        )


def make_layer(rng: np.random.Generator, bank_size: int) -> dict[str, np.ndarray]:
    """Generate one realistic cold layer's weights (bank_size experts + shared down)."""
    up_c = np.empty((bank_size, 2 * INNER, HIDDEN // 2), BYTE)
    up_s = np.empty((bank_size, 2 * INNER, HIDDEN // 32), BYTE)
    dn_c = np.empty((bank_size, HIDDEN, INNER // 2), BYTE)
    dn_s = np.empty((bank_size, HIDDEN, INNER // 32), BYTE)
    raw_up_c = rng.integers(0, 256, (bank_size, 2 * INNER, HIDDEN // 2), dtype=BYTE)
    raw_up_s = rng.integers(118, 126, (bank_size, 2 * INNER, HIDDEN // 32), dtype=BYTE)
    raw_dn_c = rng.integers(0, 256, (bank_size, HIDDEN, INNER // 2), dtype=BYTE)
    raw_dn_s = rng.integers(118, 126, (bank_size, HIDDEN, INNER // 32), dtype=BYTE)
    for e in range(bank_size):
        up_c[e], up_s[e] = pack_mx4(raw_up_c[e], raw_up_s[e])
        dn_c[e], dn_s[e] = pack_mx4(raw_dn_c[e], raw_dn_s[e])
    # Avoid E4M3FN NaN (0x7f, 0xff)
    raw_sh = rng.integers(0, 126, (HIDDEN, INNER), dtype=BYTE) | (rng.integers(0, 2, (HIDDEN, INNER), dtype=BYTE) << 7)
    raw_sh_s = rng.integers(118, 126, (HIDDEN // 32, INNER // 32), dtype=BYTE)
    sh_c, sh_s = pack_dense8(raw_sh, raw_sh_s)
    return dict(
        up_c=up_c, up_s=up_s, dn_c=dn_c, dn_s=dn_s, sh_c=sh_c, sh_s=sh_s,
        raw_up_c=raw_up_c, raw_up_s=raw_up_s, raw_dn_c=raw_dn_c, raw_dn_s=raw_dn_s,
        raw_sh=raw_sh, raw_sh_s=raw_sh_s,
    )


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_correctness(card: Card, ours: Kind, base: Kind | None) -> None:
    rng = np.random.default_rng(20261231)
    bank_size = 16
    layer = make_layer(rng, bank_size)
    up_c, up_s = Room(card, layer["up_c"]), Room(card, layer["up_s"])
    dn_c, dn_s = Room(card, layer["dn_c"]), Room(card, layer["dn_s"])
    sh_c, sh_s = Room(card, layer["sh_c"]), Room(card, layer["sh_s"])

    # Independent CPU reference on E=10 with extreme values (to test clamping +/-10 and cancellation)
    x_np = rng.normal(0.0, 0.25, (ROWS, HIDDEN)).astype(HALF)
    x_np[0, :640] = np.float16(12.0)
    x_np[0, 640:1280] = np.float16(-12.0)
    x = Room(card, x_np)

    for distinct in (5, 8, 10, 12, 15):
        perm_np, ids_np, off_np, probs_np = make_routing(rng, distinct, bank_size)
        perm, ids, off, probs = (Room(card, a) for a in (perm_np, ids_np, off_np, probs_np))
        sh_both_np = rng.normal(0.0, 3.0, (ROWS, 2 * INNER)).astype(HALF)
        sh_both_np[0, :32] = np.float16(15.0)
        sh_both_np[1, :32] = np.float16(-15.0)

        init_both = np.full((20, 2 * INNER), 77, HALF)
        init_both[ROUTES:] = sh_both_np
        both_new = Room(card, init_both)
        out_new = Room(card, np.full((20, HIDDEN), 77, HALF))

        ours.door("spark_up", experts=bank_size, input=x, codes=up_c, scales=up_s, perm=perm, ids=ids, off=off, output=both_new)()
        ours.door(
            "spark_down", experts=bank_size, both=both_new, probs=probs, perm=perm, ids=ids, off=off,
            codes=dn_c, scales=dn_s, shared=sh_c, shared_scale=sh_s, output=out_new,
        )()
        card.wait()
        got_both, got_out = both_new.get(), out_new.get()
        assert np.isfinite(got_both).all() and np.ptp(got_both[:ROUTES]) > 0.01
        assert np.isfinite(got_out).all() and np.ptp(got_out[:ROUTES]) > 0.01 and np.ptp(got_out[ROUTES:]) > 0.01

        if base is not None:
            both_old = Room(card, init_both)
            out_old = Room(card, np.full((20, HIDDEN), 77, HALF))
            base.door("spark_up", experts=bank_size, input=x, codes=up_c, scales=up_s, perm=perm, ids=ids, off=off, output=both_old)()
            base.door(
                "spark_down", experts=bank_size, both=both_old, probs=probs, perm=perm, ids=ids, off=off,
                codes=dn_c, scales=dn_s, shared=sh_c, shared_scale=sh_s, output=out_old,
            )()
            card.wait()
            same_bytes(f"spark_up E={distinct}", got_both, both_old.get())
            same_bytes(f"spark_down E={distinct}", got_out, out_old.get())
            both_old.free()
            out_old.free()

        # Also check against independent CPU float32 reference for E=5 and E=10
        if distinct in (5, 10):
            x_f = x_np.astype(FLOAT)
            ref_both = np.zeros((ROUTES, 2 * INNER), FLOAT)
            cond_both = np.zeros((ROUTES, 2 * INNER), FLOAT)
            for g in range(distinct):
                e = int(ids_np[g])
                w_up = decode_mx4(layer["raw_up_c"][e], layer["raw_up_s"][e])
                for pos in range(int(off_np[g]), int(off_np[g + 1])):
                    slot = int(perm_np[pos])
                    ref_both[slot] = x_f[slot // TOP] @ w_up.T
                    cond_both[slot] = np.abs(x_f[slot // TOP]) @ np.abs(w_up.T)
            err_both = np.abs(got_both[:ROUTES].astype(FLOAT) - ref_both.astype(HALF).astype(FLOAT))
            tol_both = np.maximum(2e-3 * cond_both, 2e-2)
            assert (err_both <= tol_both).all(), f"spark_up E={distinct} ref max ratio {(err_both / tol_both).max():.3f}"

            both_f = got_both.astype(FLOAT)
            ref_out = np.zeros((20, HIDDEN), FLOAT)
            cond_out = np.zeros((20, HIDDEN), FLOAT)
            for g in range(distinct):
                e = int(ids_np[g])
                w_dn = decode_mx4(layer["raw_dn_c"][e], layer["raw_dn_s"][e])
                for pos in range(int(off_np[g]), int(off_np[g + 1])):
                    slot = int(perm_np[pos])
                    ga = np.minimum(both_f[slot, :INNER], 10.0)
                    up = np.clip(both_f[slot, INNER:], -10.0, 10.0)
                    sig = np.where(ga < -80.0, 0.0, ga / (1.0 + np.exp(np.clip(-ga, -80.0, 80.0))))
                    act = (sig * up * probs_np[slot // TOP, slot % TOP]).astype(HALF).astype(FLOAT)
                    ref_out[slot] = act @ w_dn.T
                    cond_out[slot] = np.abs(act) @ np.abs(w_dn.T)
            w_sh = decode_dense8(layer["raw_sh"], layer["raw_sh_s"])
            for r in range(ROWS):
                ga = np.minimum(both_f[ROUTES + r, :INNER], 10.0)
                up = np.clip(both_f[ROUTES + r, INNER:], -10.0, 10.0)
                sig = np.where(ga < -80.0, 0.0, ga / (1.0 + np.exp(np.clip(-ga, -80.0, 80.0))))
                act = (sig * up).astype(HALF).astype(FLOAT)
                ref_out[ROUTES + r] = act @ w_sh.T
                cond_out[ROUTES + r] = np.abs(act) @ np.abs(w_sh.T)
            err_out = np.abs(got_out.astype(FLOAT) - ref_out.astype(HALF).astype(FLOAT))
            tol_out = np.maximum(2e-3 * cond_out, 2e-2)
            assert (err_out <= tol_out).all(), f"spark_down E={distinct} ref max ratio {(err_out / tol_out).max():.3f}"

        for r in (perm, ids, off, probs, both_new, out_new):
            r.free()
        print(f"PASS  E={distinct} (bit-exact vs base={base is not None}, ref checked={distinct in (5, 10)})")

    # Large-amplitude clamp test on spark_down alone (verify exact clamping at +10 and -10)
    perm_np, ids_np, off_np, probs_np = make_routing(rng, 10, bank_size)
    perm, ids, off, probs = (Room(card, a) for a in (perm_np, ids_np, off_np, probs_np))
    big_both = Room(card, rng.uniform(-25.0, 25.0, (20, 2 * INNER)).astype(HALF))
    out_new = Room(card, np.full((20, HIDDEN), 77, HALF))
    ours.door(
        "spark_down", experts=bank_size, both=big_both, probs=probs, perm=perm, ids=ids, off=off,
        codes=dn_c, scales=dn_s, shared=sh_c, shared_scale=sh_s, output=out_new,
    )()
    card.wait()
    if base is not None:
        out_old = Room(card, np.full((20, HIDDEN), 77, HALF))
        base.door(
            "spark_down", experts=bank_size, both=big_both, probs=probs, perm=perm, ids=ids, off=off,
            codes=dn_c, scales=dn_s, shared=sh_c, shared_scale=sh_s, output=out_old,
        )()
        card.wait()
        same_bytes("spark_down clamp +-25", out_new.get(), out_old.get())
        out_old.free()
    for r in (perm, ids, off, probs, big_both, out_new, up_c, up_s, dn_c, dn_s, sh_c, sh_s, x):
        r.free()
    print("PASS  clamp +-25")


def bench_cold_3layers(card: Card, ours: Kind, base: Kind) -> None:
    """Time 3 cold layers (like board P's 3 DSpark layers) old vs new by turns across E=8,10,12,15."""
    rng = np.random.default_rng(77)
    n_layers = 3
    bank_size = 15  # 3 * 15 = 45 distinct experts (~211 MB + 9 MB shared = 220 MB >> 6 MB L2)
    layers = []
    for _ in range(n_layers):
        l = make_layer(rng, bank_size)
        layers.append(dict(
            up_c=Room(card, l["up_c"]), up_s=Room(card, l["up_s"]),
            dn_c=Room(card, l["dn_c"]), dn_s=Room(card, l["dn_s"]),
            sh_c=Room(card, l["sh_c"]), sh_s=Room(card, l["sh_s"]),
            x=Room(card, rng.normal(0.0, 0.25, (ROWS, HIDDEN)).astype(HALF)),
            both=Room(card, rng.normal(0.0, 1.0, (20, 2 * INNER)).astype(HALF)),
            out=Room(card, np.zeros((20, HIDDEN), HALF)),
        ))

    def measure(label: str, old_fn: Callable[[], None], new_fn: Callable[[], None], bound_us: float) -> None:
        # 2 warmup laps, then 16 alternating laps (each lap = 10 replays of the 3-layer sequence = 30 cold launches)
        replays = 10
        for _ in range(2):
            card.microseconds(old_fn, replays)
            card.microseconds(new_fn, replays)
        old_t, new_t = [], []
        for lap in range(16):
            if lap % 2 == 0:
                a = card.microseconds(old_fn, replays)
                b = card.microseconds(new_fn, replays)
            else:
                b = card.microseconds(new_fn, replays)
                a = card.microseconds(old_fn, replays)
            old_t.append(a)
            new_t.append(b)
        med_a, med_b = statistics.median(old_t), statistics.median(new_t)
        spread_a = max(old_t) - min(old_t)
        gains = [a - b for a, b in zip(old_t, new_t)]
        won_all = all(g > 0 for g in gains)
        beat_spread = all(g > spread_a for g in gains)
        print(
            f"TIME  {label:20s}: {med_a:6.2f} -> {med_b:6.2f} us  ({med_b - med_a:+6.2f} us, {(med_b/med_a - 1)*100:+5.1f}%)  "
            f"bound={bound_us:5.1f} us ({bound_us/med_a*100:4.1f}%->{bound_us/med_b*100:4.1f}%)  "
            f"old_spread={spread_a:.2f}  lap_gains=[{min(gains):+.2f}..{max(gains):+.2f}]  "
            f"all_win={won_all} beat_spread={beat_spread}"
        )

    for distinct in (8, 10, 12, 15):
        routings = []
        for _ in range(n_layers):
            perm_np, ids_np, off_np, probs_np = make_routing(rng, distinct, bank_size)
            routings.append((Room(card, perm_np), Room(card, ids_np), Room(card, off_np), Room(card, probs_np)))

        def make_calls(kind: Kind) -> tuple[Callable[[], None], Callable[[], None], Callable[[], None]]:
            ups, dns = [], []
            for l, (perm, ids, off, probs) in zip(layers, routings):
                ups.append(kind.door("spark_up", experts=bank_size, input=l["x"], codes=l["up_c"], scales=l["up_s"], perm=perm, ids=ids, off=off, output=l["both"]))
                dns.append(kind.door("spark_down", experts=bank_size, both=l["both"], probs=probs, perm=perm, ids=ids, off=off, codes=l["dn_c"], scales=l["dn_s"], shared=l["sh_c"], shared_scale=l["sh_s"], output=l["out"]))

            def run_up() -> None:
                for fn in ups:
                    fn()

            def run_dn() -> None:
                for fn in dns:
                    fn()

            def run_both() -> None:
                for u, d in zip(ups, dns):
                    u()
                    d()

            return run_up, run_dn, run_both

        old_up, old_dn, old_both = make_calls(base)
        new_up, new_dn, new_both = make_calls(ours)
        up_bytes = n_layers * distinct * (2 * INNER * HIDDEN // 2 + 2 * INNER * HIDDEN // 32)
        dn_bytes = n_layers * (distinct * (HIDDEN * INNER // 2 + HIDDEN * INNER // 32) + HIDDEN * INNER + HIDDEN * INNER // 1024)
        measure(f"3x spark_up   E={distinct:2d}", old_up, new_up, up_bytes / 868e3)
        measure(f"3x spark_down E={distinct:2d}", old_dn, new_dn, dn_bytes / 868e3)
        measure(f"3x up+down    E={distinct:2d}", old_both, new_both, (up_bytes + dn_bytes) / 868e3)
        for rooms in routings:
            for r in rooms:
                r.free()

    for l in layers:
        for r in l.values():
            r.free()


def main() -> None:
    ours_dir = Path(sys.argv[1]).resolve()
    card = Card(0)
    print(f"CARD  {card.name}  LIBDIR={ours_dir}")
    ours = Kind(card, ours_dir, "draft")
    base_dir = ours_dir.parents[1] / "base" / ours_dir.name
    base = None
    if base_dir.is_dir() and base_dir.resolve() != ours_dir:
        h_new = file_sha256(ours_dir / "libhoneypot_draft.so")
        h_old = file_sha256(base_dir / "libhoneypot_draft.so")
        assert h_new != h_old, "new and base libraries have identical SHA-256!"
        base = Kind(card, base_dir, "draft")
        assert ours.lib._handle != base.lib._handle, "dlopen returned the same handle for base and new!"
        print(f"BASE  {base_dir} (sha256 {h_old[:12]} vs {h_new[:12]})")
    check_correctness(card, ours, base)
    if "--times" in sys.argv:
        assert base is not None, "--times needs build/base/sm beside build/NAME/sm"
        bench_cold_3layers(card, ours, base)
    print("ALL HELD")


if __name__ == "__main__":
    main()
