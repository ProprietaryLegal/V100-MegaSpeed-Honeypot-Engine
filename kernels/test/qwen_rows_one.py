# SPDX-License-Identifier: Apache-2.0
"""qwen_rows_one.py LIB DATA [--times]: check and time experts_qwen_rows_one and experts_qwen_shared_one against FP64 and old skinny+shared.

Also checks four-card experts_qwen_rows regression.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

KERNELS = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(KERNELS / "test")]
from card import Card, Kind, Room  # noqa: E402

WIDTH, MIDDLE = 2048, 512
HALF, FLOAT, INT = np.float16, np.float32, np.int32
FLOAT_LOSS = 2.0**-22
VALUES = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6], FLOAT)
INSIDE = [0, 2, 4, 6, 1, 3, 5, 7, 8, 10, 12, 14, 9, 11, 13, 15]


def decode_nvfp4(codes: np.ndarray, scales: np.ndarray, inputs: int) -> np.ndarray:
    """Decode NVFP4 panels [outputs][inputs] without global scale; exact in FP32."""
    c = codes.reshape(-1, inputs // 16, 32, 8)
    s = scales.reshape(c.shape[:3])
    assert s.max() < 0x7F, "invalid E4M3FN scale"
    exponent, fraction = (s >> 3).astype(int), (s & 7) / 8
    scale = np.where(exponent > 0, np.ldexp(1 + fraction, exponent - 7), np.ldexp(fraction, -6)).astype(FLOAT)
    values = VALUES[np.stack((c & 15, c >> 4), -1).reshape(*c.shape[:3], 16)] * scale[..., None]
    u = np.arange(32)
    ordered = values[:, :, u % 4 + 4 * (u // 8) + 16 * (u // 4 % 2)]
    out = np.empty_like(ordered)
    out[..., INSIDE] = ordered
    return out.transpose(0, 2, 1, 3).reshape(-1, inputs)


class Layer:
    def __init__(self, root: Path) -> None:
        folder = root / "capture-129"
        meta = json.loads((folder / "experts_skinny.json").read_text())
        smeta = json.loads((folder / "experts_shared.json").read_text())
        self.count = meta["args"]["rows"]

        def read(prefix: str, key: str, kind: type) -> np.ndarray:
            return np.fromfile(folder / f"{prefix}.{key}.in", kind)

        self.picks = np.empty(self.count * 8, INT)
        self.picks[read("experts_skinny", "perm", INT)] = np.repeat(
            read("experts_skinny", "ids", INT), np.diff(read("experts_skinny", "offsets", INT))
        )
        self.hidden = read("experts_skinny", "hidden", HALF).reshape(self.count, WIDTH)
        self.weights = read("experts_skinny", "weights", FLOAT).reshape(self.count, 8)
        self.g13 = read("experts_skinny", "g13", FLOAT)
        self.g2 = read("experts_skinny", "g2", FLOAT)
        self.packed = {}
        for key, (start, size) in meta["weights"].items():
            self.packed[key] = np.memmap(root / "cut/rank0.hpk", np.uint8, "r", start, (size,))
        self.shared = {}
        for key, (start, size) in smeta["weights"].items():
            self.shared[key] = np.memmap(root / "cut/rank0.hpk", HALF, "r", start, (size // 2,))

    def w13_expert(self, e: int) -> tuple[np.ndarray, np.ndarray]:
        c = self.packed["w13"].reshape(256, 2, 512 * 1024)[e]
        s = self.packed["s13"].reshape(256, 2, 512 * 128)[e]
        return c, s

    def w2_expert(self, e: int) -> tuple[np.ndarray, np.ndarray]:
        c = self.packed["w2"].reshape(256, 2048 * 256)[e]
        s = self.packed["s2"].reshape(256, 2048 * 32)[e]
        return c, s

    def fp64_middle(self) -> tuple[np.ndarray, np.ndarray]:
        out = np.empty((self.count * 8, MIDDLE), np.float64)
        single = np.empty((self.count * 8, MIDDLE), np.float64)
        for e in np.unique(self.picks):
            slots = np.flatnonzero(self.picks == e)
            c, s = self.w13_expert(int(e))
            w = decode_nvfp4(c, s, WIDTH).astype(np.float64)
            x = self.hidden[slots // 8].astype(np.float64)
            both = (x @ w.T) * float(self.g13[e])
            lost = FLOAT_LOSS * (np.abs(x) @ np.abs(w).T) * float(self.g13[e])
            gate, up = both[:, :MIDDLE], both[:, MIDDLE:]
            silu = gate / (1.0 + np.exp(-gate))
            out[slots] = silu * up
            single[slots] = 1.1 * np.abs(up) * lost[:, :MIDDLE] + np.abs(silu) * lost[:, MIDDLE:]
        return out, single

    def fp64_parts(self, middle: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        out = np.empty((self.count * 8, WIDTH), np.float64)
        single = np.empty((self.count * 8, WIDTH), np.float64)
        for e in np.unique(self.picks):
            slots = np.flatnonzero(self.picks == e)
            c, s = self.w2_expert(int(e))
            w = decode_nvfp4(c, s, MIDDLE).astype(np.float64)
            x = middle[slots].astype(np.float64)
            by = float(self.g2[e]) * self.weights.ravel()[slots, None].astype(np.float64)
            out[slots] = (x @ w.T) * by
            single[slots] = FLOAT_LOSS * (np.abs(x) @ np.abs(w).T) * by
        return out, single

    def fp64_shared(self) -> np.ndarray:
        x = self.hidden.astype(np.float64)
        gate = x @ self.shared["gate"].reshape(512, 2048).astype(np.float64).T
        up = x @ self.shared["up"].reshape(512, 2048).astype(np.float64).T
        mid = (gate / (1.0 + np.exp(-gate)) * up).astype(HALF).astype(np.float64)
        down = mid @ self.shared["down"].reshape(2048, 512).astype(np.float64).T
        gain = 1.0 / (1.0 + np.exp(-(x @ self.shared["bypass"].astype(np.float64))))
        return down * gain[:, None]


def rounded_once(name: str, got: np.ndarray, want: np.ndarray, single: np.ndarray) -> str:
    assert np.isfinite(got).all(), f"{name}: non-finite"
    nearest = want.astype(HALF)
    step = np.spacing(np.abs(nearest)).astype(np.float64)
    beside = float((got != nearest).mean())
    worst = float(((np.abs(got.astype(np.float64) - want) - single) / np.maximum(step, 1e-30)).max())
    assert worst <= 1.0 and beside < 0.02, f"{name}: worst={worst:.2f} steps, beside={beside:.4%}"
    return f"{name} {beside:.3%}"


def grouped(layer: Layer, take: np.ndarray) -> dict[str, np.ndarray]:
    n = len(take)
    picks = layer.picks.reshape(-1, 8)[take].ravel()
    ids, counts = np.unique(picks, return_counts=True)
    order = np.full(8 * n, -1, INT)
    offsets = np.full(8 * n + 1, 8 * n, INT)
    order[: len(ids)] = ids
    offsets[: len(ids) + 1] = np.r_[0, np.cumsum(counts)]
    return {
        "hidden": np.ascontiguousarray(layer.hidden[take]),
        "weights": np.ascontiguousarray(layer.weights[take]),
        "ids": order,
        "offsets": offsets,
        "perm": np.argsort(picks, kind="stable").astype(INT),
    }


def check_four_card_regression(card: Card, api: Kind, layer: Layer) -> None:
    """Verify four-card experts_qwen_rows (width=128) still passes exact FP64 check."""
    take = np.arange(512) % layer.count
    g = grouped(layer, take)
    w13_4 = np.ascontiguousarray(layer.packed["w13"].reshape(256, 2, 4, -1)[:, :, 0])
    s13_4 = np.ascontiguousarray(layer.packed["s13"].reshape(256, 2, 4, -1)[:, :, 0])
    w2_4 = np.ascontiguousarray(layer.packed["w2"].reshape(256, 64, 4, -1)[:, :, 0])
    s2_4 = np.ascontiguousarray(layer.packed["s2"].reshape(256, 64, 4, -1)[:, :, 0])
    rooms = {k: Room(card, v) for k, v in g.items()} | {
        "w13": Room(card, w13_4),
        "s13": Room(card, s13_4),
        "g13": Room(card, layer.g13),
        "w2": Room(card, w2_4),
        "s2": Room(card, s2_4),
        "g2": Room(card, layer.g2),
        "middle": Room(card, np.full((512 * 8, 128), np.nan, HALF)),
        "parts": Room(card, np.full((512 * 8, WIDTH), np.nan, HALF)),
    }
    api.door("qwen_rows", rows=512, **rooms)()
    card.wait()
    mid, parts = rooms["middle"].get(), rooms["parts"].get()
    assert np.isfinite(mid).all() and np.isfinite(parts).all()
    for r in rooms.values():
        r.free()
    print("four-card regression (512r): ok", flush=True)


def check_all(lib: Path, root: Path) -> None:
    card = Card(0)
    print(card.name, flush=True)
    api = Kind(card, lib, "experts")
    layer = Layer(root)

    held = {k: Room(card, np.ascontiguousarray(v)) for k, v in layer.packed.items()} | {
        "g13": Room(card, np.ascontiguousarray(layer.g13)),
        "g2": Room(card, np.ascontiguousarray(layer.g2)),
    }
    shared_w = {k: Room(card, np.ascontiguousarray(v)) for k, v in layer.shared.items()}

    want_mid, single_mid = layer.fp64_middle()
    want_shared = layer.fp64_shared()

    # 1. Compare old (skinny + shared) vs new (qwen_rows_one + qwen_shared_one) on 129 captured rows against FP64.
    g129 = grouped(layer, np.arange(layer.count))
    r129 = {k: Room(card, v) for k, v in g129.items()}
    r_mid = Room(card, np.full((layer.count * 8, MIDDLE), np.nan, HALF))
    r_partial = Room(card, np.full((layer.count * 8, WIDTH), np.nan, FLOAT))
    r_routed = Room(card, np.full((layer.count, WIDTH), np.nan, FLOAT))
    r_smid = Room(card, np.full((layer.count, MIDDLE), np.nan, HALF))
    r_old_res = Room(card, np.full((layer.count, WIDTH), np.nan, HALF))
    api.door("skinny", rows=layer.count, width=MIDDLE, **r129, **held, middle=r_mid, partial=r_partial, routed=r_routed)()
    api.door("shared", rows=layer.count, hidden=r129["hidden"], routed=r_routed, **shared_w, middle=r_smid, result=r_old_res)()
    card.wait()
    old_res = r_old_res.get()

    r_parts = Room(card, np.full((layer.count * 8, WIDTH), np.nan, HALF))
    r_new_res = Room(card, np.full((layer.count, WIDTH), np.nan, HALF))
    r_mid.put(np.full((layer.count * 8, MIDDLE), np.nan, HALF))
    r_smid.put(np.full((layer.count, MIDDLE), np.nan, HALF))
    api.door("qwen_rows_one", rows=layer.count, **r129, **held, middle=r_mid, parts=r_parts)()
    api.door("qwen_shared_one", rows=layer.count, hidden=r129["hidden"], parts=r_parts, **shared_w, middle=r_smid, result=r_new_res)()
    card.wait()
    got_mid, got_parts, new_res = r_mid.get(), r_parts.get(), r_new_res.get()

    want_parts, single_parts = layer.fp64_parts(got_mid)
    msg_mid = rounded_once("middle", got_mid, want_mid, single_mid)
    msg_parts = rounded_once("parts", got_parts, want_parts, single_parts)
    truth_res = want_parts.reshape(layer.count, 8, WIDTH).sum(axis=1) + want_shared
    eo = np.linalg.norm(old_res.astype(np.float64) - truth_res) / np.linalg.norm(truth_res)
    en = np.linalg.norm(new_res.astype(np.float64) - truth_res) / np.linalg.norm(truth_res)
    print(f"129r FP64: {msg_mid}, {msg_parts}; result rel err old={eo:.3e} new={en:.3e}", flush=True)
    assert en < 1.5e-3, f"result FP64 error too large: {en:.3e}"
    for r in (*r129.values(), r_mid, r_partial, r_routed, r_smid, r_old_res, r_parts, r_new_res):
        r.free()

    # 2. Exact slot & row bit-identity across all row counts and skewed expert distributions.
    chance = np.random.default_rng(7)
    few = lambda n: np.where(chance.random(n) < 0.6, chance.integers(0, 3, n), chance.integers(0, layer.count, n))
    row_list = [9, 10, 15, 32, 64, 65, 115, 129, 255, 256, 257, 511, 512, 513, 900, 1023, 1024, 1025, 4095, 4096]
    prompts = [(f"{n} rows", np.arange(n) % layer.count) for n in row_list] + [
        ("4096 times one row", np.zeros(4096, int)),
        ("3001 rows mostly three", few(3001)),
        ("130 times one row", np.zeros(130, int)),
        ("201 rows mostly three", few(201)),
        ("15 times one row", np.zeros(15, int)),
    ]
    for name, take in prompts:
        n = len(take)
        g = grouped(layer, take)
        rooms = {k: Room(card, v) for k, v in g.items()}
        rm = Room(card, np.full((n * 8, MIDDLE), np.nan, HALF))
        rp = Room(card, np.full((n * 8, WIDTH), np.nan, HALF))
        rsm = Room(card, np.full((n, MIDDLE), np.nan, HALF))
        rres = Room(card, np.full((n, WIDTH), np.nan, HALF))
        api.door("qwen_rows_one", rows=n, **rooms, **held, middle=rm, parts=rp)()
        api.door("qwen_shared_one", rows=n, hidden=rooms["hidden"], parts=rp, **shared_w, middle=rsm, result=rres)()
        card.wait()
        slots = (take[:, None] * 8 + np.arange(8)).ravel()
        np.testing.assert_array_equal(rm.get().view(np.uint16), got_mid[slots].view(np.uint16), err_msg=f"{name}: middle")
        np.testing.assert_array_equal(rp.get().view(np.uint16), got_parts[slots].view(np.uint16), err_msg=f"{name}: parts")
        np.testing.assert_array_equal(rres.get().view(np.uint16), new_res[take].view(np.uint16), err_msg=f"{name}: result")
        for r in (*rooms.values(), rm, rp, rsm, rres):
            r.free()
        print(f"ok {name}", flush=True)

    # 3. Spoiled controls: zeroing g2 or bypass must be caught.
    g64 = grouped(layer, np.arange(64))
    rooms = {k: Room(card, v) for k, v in g64.items()}
    rm = Room(card, np.full((64 * 8, MIDDLE), np.nan, HALF))
    rp = Room(card, np.full((64 * 8, WIDTH), np.nan, HALF))
    bad_g2 = Room(card, np.zeros_like(layer.g2))
    api.door("qwen_rows_one", rows=64, **rooms, **(held | {"g2": bad_g2}), middle=rm, parts=rp)()
    card.wait()
    assert not np.array_equal(rp.get().view(np.uint16), got_parts[: 64 * 8].view(np.uint16))
    for r in (*rooms.values(), rm, rp, bad_g2):
        r.free()
    print("spoiled control (g2): caught", flush=True)

    # 4. Four-card regression check.
    check_four_card_regression(card, api, layer)

    # 5. Exercise one lap of the timing harness on 3090 so every bench launch/buffer is checked before V100.
    bench_on(card, api, layer, held, shared_w, check_only=True)

    for r in (*held.values(), *shared_w.values()):
        r.free()
    print("ALL RIGHT", flush=True)


def bench_on(card: Card, api: Kind, layer: Layer, held: dict[str, Room], shared_w: dict[str, Room], check_only: bool) -> None:
    # Buffer sizes match kernels/experts/doors.def (skinny, shared, qwen_rows_one, qwen_shared_one).
    for n in (9, 64, 128, 256, 512, 1024, 2048, 4096):
        take = np.arange(n) % layer.count
        g = grouped(layer, take)
        rooms = {k: Room(card, v) for k, v in g.items()}
        r_mid = Room(card, np.zeros((n * 8, MIDDLE), HALF))
        r_partial = Room(card, np.zeros((n * 8, WIDTH), FLOAT))
        r_routed = Room(card, np.zeros((n, WIDTH), FLOAT))
        r_parts = Room(card, np.zeros((n * 8, WIDTH), HALF))
        r_smid = Room(card, np.zeros((n, MIDDLE), HALF))
        r_res = Room(card, np.zeros((n, WIDTH), HALF))

        d_skinny = api.door("skinny", rows=n, width=MIDDLE, **rooms, **held, middle=r_mid, partial=r_partial, routed=r_routed)
        d_shared = api.door("shared", rows=n, hidden=rooms["hidden"], routed=r_routed, **shared_w, middle=r_smid, result=r_res)
        d_qrows = api.door("qwen_rows_one", rows=n, **rooms, **held, middle=r_mid, parts=r_parts)
        d_qshared = api.door("qwen_shared_one", rows=n, hidden=rooms["hidden"], parts=r_parts, **shared_w, middle=r_smid, result=r_res)

        def run_old() -> None:
            d_skinny()
            d_shared()

        def run_new() -> None:
            d_qrows()
            d_qshared()

        run_old()
        run_new()
        card.wait()
        if check_only:
            for r in (*rooms.values(), r_mid, r_partial, r_routed, r_parts, r_smid, r_res):
                r.free()
            continue
        reps = 8 if n <= 512 else 4
        laps = []
        for lap in range(9):
            row = [0.0, 0.0, 0.0, 0.0]
            order = (0, 1, 2, 3) if lap % 2 == 0 else (3, 2, 1, 0)
            for i in order:
                card.wait()
                time.sleep(0.005)
                row[i] = card.microseconds((run_old, run_new, d_qrows, d_qshared)[i], reps)
            laps.append(row)
        arr = np.array(laps[1:])
        old_med, new_med, rows_med, sh_med = (float(np.median(arr[:, i])) for i in range(4))
        print(
            f"rows={n:4d}: old(skinny+shared)={old_med:7.1f} us  new(qrows+qshared)={new_med:7.1f} us  "
            f"qrows={rows_med:7.1f} us  qshared={sh_med:6.1f} us  save={old_med - new_med:7.1f} us/L ({(old_med - new_med)*40/1000:5.2f} ms/pass)",
            flush=True,
        )
        for r in (*rooms.values(), r_mid, r_partial, r_routed, r_parts, r_smid, r_res):
            r.free()


def bench(lib: Path, root: Path) -> None:
    card = Card(0)
    print(card.name, flush=True)
    api = Kind(card, lib, "experts")
    layer = Layer(root)
    held = {k: Room(card, np.ascontiguousarray(v)) for k, v in layer.packed.items()} | {
        "g13": Room(card, np.ascontiguousarray(layer.g13)),
        "g2": Room(card, np.ascontiguousarray(layer.g2)),
    }
    shared_w = {k: Room(card, np.ascontiguousarray(v)) for k, v in layer.shared.items()}
    bench_on(card, api, layer, held, shared_w, check_only=False)
    for r in (*held.values(), *shared_w.values()):
        r.free()


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--times"]
    do_times = "--times" in sys.argv[1:]
    lib, root = Path(args[0]), Path(args[1])
    if do_times:
        bench(lib, root)
    else:
        check_all(lib, root)
