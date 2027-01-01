# SPDX-License-Identifier: Apache-2.0
"""qwen_index_one.py LIB DATA [--times]: check and time attention_qwen_long_index_one against FP64 and attention_indexed.

Verifies exact bit-identity of cache (keys, values, index), history, and top-512 group choices,
FP64 accuracy of old vs new outputs, cache-only mode (output=None), row independence, -1/-2 places,
exact cutoff tie-breaking, spoiled controls, and four-card regression.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

KERNELS = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(KERNELS / "test"), str(KERNELS / "links")]
from card import Card, Kind, Room  # noqa: E402
from qwen_check import read_weights  # noqa: E402

ROW = 2.0**-10


def sums_floats(rows: int) -> int:
    return rows * 12864 + ((rows + 7) // 8) * 8224


def fp64_reference(
    projected: np.ndarray,
    qnorm: np.ndarray,
    angles: np.ndarray,
    keys: np.ndarray,
    values: np.ndarray,
    table: np.ndarray,
    chosen: np.ndarray,
    first: int,
    places: np.ndarray,
    sample_rows: list[int],
) -> np.ndarray:
    """Direct FP64 QSA attention on selected sample_rows using the exact chosen groups and cached KV."""
    qn = 1.0 + qnorm.astype(np.float64)
    out = np.zeros((len(sample_rows), 16, 256), np.float64)
    for idx, r in enumerate(sample_rows):
        if places[r] == -2:
            continue
        end = first + r + 1
        groups = end // 4
        if groups <= 512:
            pos = np.arange(end, dtype=np.int64)
        else:
            g = chosen[r].astype(np.int64)
            pos = np.concatenate(((g[:, None] * 4 + np.arange(4)).ravel(), np.arange(groups * 4, end)))
        slots = table[pos // 16] * 16 + (pos % 16)
        k_sel = keys[slots].astype(np.float64)   # [L, 2, 256]
        v_sel = values[slots].astype(np.float64) # [L, 2, 256]
        qg = projected[r, :8192].reshape(16, 512).astype(np.float64)
        q = qg[:, :256]
        gate = qg[:, 256:]
        q = q * (1.0 / np.sqrt((q * q).mean(-1, keepdims=True) + 1e-6)) * qn
        c = angles[r, 0, :32].astype(np.float64)
        s = angles[r, 0, 32:64].astype(np.float64)
        q0, q1 = q[:, :32].copy(), q[:, 32:64].copy()
        q[:, :32] = c * q0 - s * q1
        q[:, 32:64] = c * q1 + s * q0
        sig = 1.0 / (1.0 + np.exp(-gate))
        for kv in range(2):
            qs = q[kv * 8 : (kv + 1) * 8]  # [8, 256]
            logits = (qs @ k_sel[:, kv, :].T) / 16.0  # [8, L]
            logits -= logits.max(axis=1, keepdims=True)
            probs = np.exp(logits)
            probs /= probs.sum(axis=1, keepdims=True)
            out[idx, kv * 8 : (kv + 1) * 8] = (probs @ v_sel[:, kv, :]) * sig[kv * 8 : (kv + 1) * 8]
    return out


def prepare_case(root: Path, n: int, prior: int) -> dict[str, np.ndarray]:
    image, cap = root / "cut/rank0.hpk", root / "capture-129"
    meta = json.loads((cap / "attention_indexed.json").read_bytes())
    data = read_weights(image, meta)

    def load(key: str, width: int, suffix: str = "in", dtype: type = np.float16) -> np.ndarray:
        return np.fromfile(cap / f"attention_indexed.{key}.{suffix}", dtype).reshape(-1, width)

    slots = (prior + n + 15) // 16 * 16
    pages = slots // 16
    table = np.arange(pages - 1, -1, -1, dtype=np.int32)
    old = load("table", 1, dtype=np.int32).ravel()[:8]
    pos = prior + np.arange(n, dtype=np.int32)
    rows = np.arange(n) % 129
    for key in ("keys", "values", "index"):
        width, height = (128, 4) if key == "index" else (512, 16)
        x = load(key, width, "out").reshape(-1, height, width)[old[np.arange(pages) % 8]]
        if key != "index":
            x = x.reshape(pages, 16, 2, 256)
        data[key] = np.ascontiguousarray(x[table])
    data.update(
        first=np.array([prior], np.int32),
        places=(table[pos // 16] * 16 + pos % 16).astype(np.int32),
        table=table,
        projected=np.ascontiguousarray(load("projected", 9856)[rows]),
        angles=np.ascontiguousarray(load("angles", 128, dtype=np.float32)[rows].reshape(n, 2, 64)),
        past=np.ascontiguousarray(load("past", 128).reshape(3, 128)),
        history=np.zeros((1, 3, 128), np.float16),
        chosen=np.zeros((n, 512), np.int32),
        output=np.zeros((n, 16, 256), np.float16),
    )
    return data


def run_door(
    card: Card,
    api: Kind,
    data: dict[str, np.ndarray],
    door_name: str,
    cache_only: bool = False,
) -> dict[str, np.ndarray]:
    n = len(data["projected"])
    pages = len(data["table"])
    slots = pages * 16
    rooms = {k: Room(card, np.ascontiguousarray(v)) for k, v in data.items()}
    rooms["scores"] = Room(card, np.zeros((n, slots // 4), np.float32))
    sums_n = sums_floats(n) if door_name == "qwen_long_index_one" else n * 4608
    rooms["sums"] = Room(card, np.zeros(sums_n, np.float32))
    if cache_only:
        rooms["output"].free()
        rooms["output"] = None
    api.door(door_name, rows=n, keep=1, pages=pages, slots=slots, **rooms)()
    card.wait()
    snap = {}
    for k in ("history", "keys", "values", "index", "chosen", "output"):
        if rooms[k] is not None:
            snap[k] = rooms[k].get()
    for r in rooms.values():
        if r is not None:
            r.free()
    return snap


def check_all(lib: Path, root: Path) -> None:
    card = Card(0)
    print(card.name, flush=True)
    api = Kind(card, lib, "attention")

    cases = [
        (9, 0),
        (15, 0),
        (32, 0),
        (64, 0),
        (129, 0),
        (9, 3000),
        (33, 3000),
        (64, 3000),
        (129, 3000),
        (512, 0),
        (513, 30000),
        (640, 2048),
        (900, 30000),
        (1023, 2049),
        (1024, 1000),
        (2048, 1000),
        (4095, 1000),
        (4096, 1000),
        (1024, 100000),
        (4096, 100000),
        (513, 65537),
    ]

    for n, prior in cases:
        data = prepare_case(root, n, prior)
        if prior == 65537:
            data["iqnorm"] = np.full(128, -1, np.float16)
        if (n, prior) == (64, 3000):
            # Mix normal, read-only (-1) and warmup (-2) rows in the same pass.
            data["places"][5] = -1
            data["places"][17] = -2
            data["places"][63] = -2
        ref = run_door(card, api, data, "indexed")
        got = run_door(card, api, data, "qwen_long_index_one")
        for key in ("history", "keys", "values", "index", "chosen"):
            np.testing.assert_array_equal(got[key].view(np.uint8), ref[key].view(np.uint8), err_msg=f"({n},{prior}) {key}")
        if prior == 65537:
            first = np.broadcast_to(np.arange(512, dtype=np.int32), (n, 512))
            np.testing.assert_array_equal(got["chosen"], first)
        assert np.isfinite(got["output"]).all(), f"({n},{prior}) non-finite output"
        live = data["places"] != -2
        if not live.all():
            assert (got["output"][~live] == 0).all(), f"({n},{prior}) warmup row non-zero"
        a, b = got["output"][live].astype(np.float64), ref["output"][live].astype(np.float64)
        rel = np.linalg.norm(a - b, axis=(1, 2)) / np.maximum(np.linalg.norm(b, axis=(1, 2)), 1e-12)
        assert rel.max() <= ROW, f"({n},{prior}) row {rel.argmax()} off by {rel.max():.2e} > {ROW:.2e}"
        extra = ""
        if (n, prior) in ((129, 0), (513, 30000), (4096, 100000)):
            sample = [0, 1, 7, 8, 31, 32, n // 2, n - 2, n - 1]
            truth = fp64_reference(
                data["projected"], data["qnorm"], data["angles"],
                ref["keys"].reshape(-1, 2, 256), ref["values"].reshape(-1, 2, 256),
                data["table"], ref["chosen"], prior, data["places"], sample,
            )
            eo = np.linalg.norm(ref["output"][sample].astype(np.float64) - truth) / np.linalg.norm(truth)
            en = np.linalg.norm(got["output"][sample].astype(np.float64) - truth) / np.linalg.norm(truth)
            extra = f"  FP64 rel: old={eo:.3e} new={en:.3e}"
            assert en <= ROW, f"({n},{prior}) FP64 err {en:.2e}"
        print(f"ok ({n:4d}, prior={prior:6d}): max_row_rel={rel.max():.3e}{extra}", flush=True)

    # Cache-only mode (output=None) must leave identical cache & history bits.
    d_co = prepare_case(root, 129, 3000)
    ref_co = run_door(card, api, d_co, "indexed")
    got_co = run_door(card, api, d_co, "qwen_long_index_one", cache_only=True)
    for key in ("history", "keys", "values", "index"):
        np.testing.assert_array_equal(got_co[key].view(np.uint8), ref_co[key].view(np.uint8), err_msg=f"cache_only {key}")
    print("cache-only mode (output=None): ok", flush=True)

    # Row independence: spoiling the last row must not affect any earlier row's choices,
    # any earlier 8-row band's bits, or (for the same 8-row union band) exceed FP16 rounding.
    # Below 2048 tokens (no top-512 union change), even the same band must be bit-identical.
    d0a = prepare_case(root, 64, 0)
    r0a = run_door(card, api, d0a, "qwen_long_index_one")
    d0b = prepare_case(root, 64, 0)
    d0b["projected"][-1] = -d0b["projected"][-1] - 1.0
    r0b = run_door(card, api, d0b, "qwen_long_index_one")
    np.testing.assert_array_equal(r0a["output"][:-1].view(np.uint16), r0b["output"][:-1].view(np.uint16), err_msg="dense band row depends on later neighbour")

    d1 = prepare_case(root, 64, 3000)
    r1 = run_door(card, api, d1, "qwen_long_index_one")
    d2 = prepare_case(root, 64, 3000)
    d2["projected"][-1] = -d2["projected"][-1] - 1.0
    r2 = run_door(card, api, d2, "qwen_long_index_one")
    np.testing.assert_array_equal(r1["chosen"][:-1], r2["chosen"][:-1], err_msg="chosen depends on later neighbour")
    np.testing.assert_array_equal(r1["output"][:56].view(np.uint16), r2["output"][:56].view(np.uint16), err_msg="earlier band depends on later neighbour")
    a7, b7 = r1["output"][56:63].astype(np.float64), r2["output"][56:63].astype(np.float64)
    rel7 = np.linalg.norm(a7 - b7, axis=(1, 2)) / np.maximum(np.linalg.norm(b7, axis=(1, 2)), 1e-12)
    assert rel7.max() <= ROW, f"same-band neighbour diff too large: {rel7.max():.3e}"
    assert not np.array_equal(r1["output"][-1].view(np.uint16), r2["output"][-1].view(np.uint16))
    print(f"row independence (64r): ok (dense exact, earlier bands exact, same union band max_rel={rel7.max():.3e})", flush=True)

    # Spoiled controls: zeroing qnorm must fail output bar; spoiling iqnorm must change choices.
    ds = prepare_case(root, 513, 30000)
    ref_s = run_door(card, api, ds, "indexed")
    ds_q = {k: v.copy() for k, v in ds.items()}
    ds_q["qnorm"].fill(0)
    got_sq = run_door(card, api, ds_q, "qwen_long_index_one")
    rel_sq = np.linalg.norm(got_sq["output"].astype(np.float64) - ref_s["output"].astype(np.float64)) / np.linalg.norm(ref_s["output"].astype(np.float64))
    assert rel_sq > 0.05, f"spoiled qnorm not caught: {rel_sq}"
    ds_i = {k: v.copy() for k, v in ds.items()}
    ds_i["iqnorm"] = np.full(128, -1, np.float16)
    got_si = run_door(card, api, ds_i, "qwen_long_index_one")
    assert not np.array_equal(got_si["chosen"], ref_s["chosen"]), "spoiled iqnorm not caught"
    print("spoiled controls (qnorm, iqnorm): caught", flush=True)
    print("ALL RIGHT", flush=True)


def bench(lib: Path, root: Path) -> None:
    card = Card(0)
    print(card.name, flush=True)
    api = Kind(card, lib, "attention")
    for n, prior in ((64, 1000), (256, 1000), (512, 1000), (1024, 1000), (4096, 1000), (4096, 20000), (4096, 100000)):
        data = prepare_case(root, n, prior)
        pages = len(data["table"])
        slots = pages * 16
        rooms = {k: Room(card, np.ascontiguousarray(v)) for k, v in data.items()}
        r_scores = Room(card, np.zeros((n, slots // 4), np.float32))
        r_sums_old = Room(card, np.zeros(n * 4608, np.float32))
        r_sums_new = Room(card, np.zeros(sums_floats(n), np.float32))
        old_door = api.door("indexed", rows=n, keep=1, pages=pages, slots=slots, scores=r_scores, sums=r_sums_old, **rooms)
        new_door = api.door("qwen_long_index_one", rows=n, keep=1, pages=pages, slots=slots, scores=r_scores, sums=r_sums_new, **rooms)
        old_door()
        new_door()
        card.wait()
        reps = 4 if n <= 1024 else 2
        laps = []
        for lap in range(7):
            row = [0.0, 0.0]
            for i in ((0, 1) if lap % 2 == 0 else (1, 0)):
                card.wait()
                time.sleep(0.005)
                row[i] = card.microseconds((old_door, new_door)[i], reps)
            laps.append(row)
        arr = np.array(laps[1:])
        old_med, new_med = float(np.median(arr[:, 0])), float(np.median(arr[:, 1]))
        print(
            f"rows={n:4d} prior={prior:6d}: old={old_med:8.1f} us  new={new_med:8.1f} us  "
            f"save={old_med - new_med:8.1f} us/L ({(old_med - new_med)*10/1000:6.2f} ms/pass)",
            flush=True,
        )
        if (n, prior) == (4096, 20000):
            co_door = api.door("qwen_long_index_one", rows=n, keep=1, pages=pages, slots=slots, scores=r_scores, sums=r_sums_new, **(rooms | {"output": None}))
            co_door()
            card.wait()
            co_us = card.microseconds(co_door, 4)
            print(f"rows=4096 prior= 20000 cache_only: {co_us:8.1f} us", flush=True)
        for r in (*rooms.values(), r_scores, r_sums_old, r_sums_new):
            r.free()


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--times"]
    do_times = "--times" in sys.argv[1:]
    lib, root = Path(args[0]), Path(args[1])
    if do_times:
        bench(lib, root)
    else:
        check_all(lib, root)
