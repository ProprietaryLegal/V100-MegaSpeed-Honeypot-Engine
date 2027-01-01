# SPDX-License-Identifier: Apache-2.0
"""Self-contained check and cold 4-layer V100 timing for attention_latent_split and attention_latent_solo.

  latent_split_bench.py LIBDIR [--times]

Checks every output byte (low, raw, and all 4 mailboxes) for ranks 0..3 and rows 1..6 bit-for-bit
against build/base/{ptx,sm}/libhoneypot_attention.so, plus an independent CPU Q8_0 + RMS reference.
With --times, times 4 cold layers by turns against build/base/sm on one V100.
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
from compare import open_base  # noqa: E402

ROWS, WIDE, SHARE, LOW, DEEP = 6, 1792, 448, 1280, 5120
HALF, FLOAT, BYTE = np.float16, np.float32, np.uint8
EMPTY = 0x7F7F
COLUMN = np.array([8 * ((lane >> 2) & 3) + (lane & 3) + 4 * (lane >> 4) for lane in range(32)])


def make_q8(rng: np.random.Generator, n: int, k: int) -> tuple[np.ndarray, np.ndarray]:
    codes = rng.integers(0, 256, n * k, dtype=BYTE)
    scales = np.repeat(rng.uniform(2e-4, 6e-4, n * k // 32).astype(HALF), 2)
    return codes, np.ascontiguousarray(scales.view(BYTE).reshape(-1))


def decode_q8(codes: np.ndarray, scales: np.ndarray, n: int, k: int) -> np.ndarray:
    """Independent CPU decode of Q8_0 plane [n, k] -> float32."""
    tiles, groups = n // 32, k // 128
    # codes layout: [tile][groups*4 steps][2 uint4][32 lanes][16 bytes]
    c = codes.view(np.int8).reshape(tiles, groups, 4, 2, 32, 16)
    # scales layout: [tile][groups][32 lanes][4 steps][2 halves (duplicated)]
    s = scales.view(HALF).reshape(tiles, groups, 32, 4, 2)[..., 0].transpose(0, 1, 3, 2).astype(FLOAT)
    # merge 2*16 = 32 inputs per step
    c32 = c.transpose(0, 1, 2, 4, 3, 5).reshape(tiles, groups, 4, 32, 32).astype(FLOAT)
    vals = (c32 * s[..., None]).astype(HALF).astype(FLOAT)  # [tiles, groups, 4, 32 lanes, 32 k]
    w = np.empty((tiles, 32, groups, 4, 32), FLOAT)
    w[:, COLUMN] = vals.transpose(0, 3, 1, 2, 4)
    return w.reshape(n, k)


def same_bytes(label: str, got: np.ndarray, want: np.ndarray) -> None:
    g, w = got.reshape(-1).view(BYTE), want.reshape(-1).view(BYTE)
    bad = np.flatnonzero(g != w)
    if len(bad):
        idx = int(bad[0]) // 2
        raise AssertionError(f"{label}: {len(bad)} of {got.nbytes} bytes differ; first at {idx}")


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_correctness(card: Card, ours: Kind, base: Kind | None) -> None:
    rng = np.random.default_rng(20261231)
    qa_np, qas_np = make_q8(rng, LOW, DEEP)
    kv_np, kvs_np = make_q8(rng, WIDE - LOW, DEEP)
    norm_np = rng.uniform(0.5, 2.0, LOW).astype(FLOAT)
    w = dict(qa=Room(card, qa_np), qa_scale=Room(card, qas_np), kv=Room(card, kv_np), kv_scale=Room(card, kvs_np), norm=Room(card, norm_np))
    hidden = (rng.normal(0, 0.3, (ROWS, DEEP)) * rng.lognormal(0, 0.4, DEEP)).astype(HALF)
    x = Room(card, hidden)
    fault = Room(card, np.zeros(1, np.uint32))
    empty = np.full(ROWS * WIDE + 8, EMPTY, np.uint16)
    boxes = [Room(card, empty) for _ in range(4)]
    out_new = [Room(card, np.full((ROWS, n), 77, HALF)) for n in (LOW, WIDE - LOW)]
    out_old = [Room(card, np.full((ROWS, n), 77, HALF)) for n in (LOW, WIDE - LOW)]

    def fill(rank: int, parts: np.ndarray) -> None:
        for r, box in enumerate(boxes):
            words = empty.copy()
            if r == rank:
                words[: ROWS * WIDE] = parts.ravel()
                words[: ROWS * WIDE].reshape(ROWS, WIDE)[:, rank * SHARE : (rank + 1) * SHARE] = EMPTY
            box.put(words)

    def gather_parts(kind: Kind, rows: int) -> np.ndarray:
        whole = np.empty((ROWS, WIDE), np.uint16)
        for rank in range(4):
            fill(rank, np.zeros((ROWS, WIDE), np.uint16))
            kind.door("latent_split", status=fault, rows=rows, rank=rank, hidden=x, **w,
                      **{f"box{i}": b for i, b in enumerate(boxes)}, low=out_old[0], raw=out_old[1])()
            card.wait()
            own = slice(rank * SHARE, (rank + 1) * SHARE)
            whole[:, own] = boxes[(rank + 1) % 4].get()[: ROWS * WIDE].reshape(ROWS, WIDE)[:, own]
        assert not (whole == EMPTY).any()
        return whole

    w_qa = decode_q8(qa_np, qas_np, LOW, DEEP)
    w_kv = decode_q8(kv_np, kvs_np, WIDE - LOW, DEEP)

    for rows in range(ROWS, 0, -1):
        x_pad = np.concatenate([hidden[:rows], np.full((ROWS - rows, DEEP), 77, HALF)])
        x.put(x_pad)
        parts = gather_parts(base or ours, rows)
        for rank in range(4) if rows in (6, 1) else (rows % 4,):
            if base is not None:
                for r in out_old:
                    r.put(np.full(r.shape, 77, HALF))
                fill(rank, parts)
                base.door("latent_split", status=fault, rows=rows, rank=rank, hidden=x, **w,
                          **{f"box{i}": b for i, b in enumerate(boxes)}, low=out_old[0], raw=out_old[1])()
                card.wait()
                want = [r.get() for r in (*out_old, *boxes)]
            for r in out_new:
                r.put(np.full(r.shape, 77, HALF))
            fill(rank, parts)
            ours.door("latent_split", status=fault, rows=rows, rank=rank, hidden=x, **w,
                      **{f"box{i}": b for i, b in enumerate(boxes)}, low=out_new[0], raw=out_new[1])()
            card.wait()
            got = [r.get() for r in (*out_new, *boxes)]
            assert not fault.get().any(), f"rows={rows} rank={rank} reported fault"
            if base is not None:
                for name, g, wn in zip(("low", "raw", *(f"box{i}" for i in range(4))), got, want):
                    same_bytes(f"split rows={rows} rank={rank} {name}", g, wn)
        # Check solo and CPU reference
        for r in out_new:
            r.put(np.full(r.shape, 77, HALF))
        boxes[0].put(empty)
        ours.door("latent_solo", status=fault, rows=rows, hidden=x, **w, work=boxes[0], low=out_new[0], raw=out_new[1])()
        card.wait()
        low_s, raw_s = out_new[0].get(), out_new[1].get()
        if base is not None:
            same_bytes(f"solo rows={rows} low", low_s, want[0])
            same_bytes(f"solo rows={rows} raw", raw_s, want[1])
        same_bytes(f"solo rows={rows} box cleared", boxes[0].get(), empty)
        if rows == ROWS:
            xf = hidden.astype(FLOAT)
            raw_ref = (xf @ w_kv.T).astype(HALF).astype(FLOAT)
            q_pre = (xf @ w_qa.T).astype(HALF).astype(FLOAT)
            rms = np.sqrt(np.mean(q_pre * q_pre, axis=1, keepdims=True) + 1e-20)
            low_ref = (q_pre / rms * norm_np).astype(HALF).astype(FLOAT)
            np.testing.assert_allclose(raw_s.astype(FLOAT), raw_ref, rtol=2e-3, atol=2e-2)
            np.testing.assert_allclose(low_s.astype(FLOAT), low_ref, rtol=2e-3, atol=2e-2)
        print(f"PASS  rows={rows} (split + solo, bit-exact vs base={base is not None})")

    for r in (*w.values(), x, fault, *boxes, *out_new, *out_old):
        r.free()


def build_graph(card: Card, calls: list[Callable[[], None]]) -> tuple[C.c_void_p, C.c_void_p]:
    g, exec_g = C.c_void_p(), C.c_void_p()
    card("cuStreamBeginCapture_v2", card.queue, 0)
    for fn in calls:
        fn()
    card("cuStreamEndCapture", card.queue, C.byref(g))
    card("cuGraphInstantiateWithFlags", C.byref(exec_g), g, C.c_uint64(0))
    return g, exec_g


def bench_cold_layers(card: Card, ours: Kind, base: Kind) -> None:
    rng = np.random.default_rng(101)
    n_copies, n_layers = 6, 12  # 6 * 2.58 MB = 15.5 MB >> 6 MB L2, cycled over 12 layers in a CUDA graph
    empty = np.full(ROWS * WIDE + 8, EMPTY, np.uint16)
    filled = np.zeros(ROWS * WIDE + 8, np.uint16)
    filled[: ROWS * WIDE].reshape(ROWS, WIDE)[:, :SHARE] = EMPTY
    ready_box = Room(card, filled)
    fault = Room(card, np.zeros(1, np.uint32))
    boxes = [Room(card, empty) for _ in range(4)]

    layers = []
    for _ in range(n_copies):
        qa_np, qas_np = make_q8(rng, LOW, DEEP)
        kv_np, kvs_np = make_q8(rng, WIDE - LOW, DEEP)
        norm_np = rng.uniform(0.5, 2.0, LOW).astype(FLOAT)
        layers.append(dict(
            x=Room(card, rng.normal(0, 0.3, (ROWS, DEEP)).astype(HALF)),
            qa=Room(card, qa_np), qa_scale=Room(card, qas_np),
            kv=Room(card, kv_np), kv_scale=Room(card, kvs_np),
            norm=Room(card, norm_np),
            low=Room(card, np.zeros((ROWS, LOW), HALF)),
            raw=Room(card, np.zeros((ROWS, WIDE - LOW), HALF)),
        ))

    def refill() -> None:
        card("cuMemcpyDtoDAsync_v2", C.c_uint64(boxes[0].at), C.c_uint64(ready_box.at), C.c_size_t(ready_box.bytes), card.queue)

    def make_calls(kind: Kind) -> list[Callable[[], None]]:
        out: list[Callable[[], None]] = []
        for i in range(n_layers):
            l = layers[i % n_copies]
            out.append(refill)
            out.append(kind.door(
                "latent_split", status=fault, rows=ROWS, rank=0, hidden=l["x"],
                qa=l["qa"], qa_scale=l["qa_scale"], kv=l["kv"], kv_scale=l["kv_scale"], norm=l["norm"],
                box0=boxes[0], box1=boxes[1], box2=boxes[2], box3=boxes[3], low=l["low"], raw=l["raw"],
            ))
        return out

    gr, er = build_graph(card, [refill] * n_layers)
    g0, e0 = build_graph(card, make_calls(base))
    g1, e1 = build_graph(card, make_calls(ours))
    run_r = lambda: card("cuGraphLaunch", er, card.queue)  # noqa: E731
    run0 = lambda: card("cuGraphLaunch", e0, card.queue)  # noqa: E731
    run1 = lambda: card("cuGraphLaunch", e1, card.queue)  # noqa: E731
    try:
        for _ in range(20):
            run_r()
            run0()
            run1()
        card.wait()
        reps = 20
        refill_us = statistics.median(card.microseconds(run_r, reps) / n_layers for _ in range(8))
        old_t, new_t = [], []
        for lap in range(12):
            if lap % 2 == 0:
                a = card.microseconds(run0, reps) / n_layers - refill_us
                b = card.microseconds(run1, reps) / n_layers - refill_us
            else:
                b = card.microseconds(run1, reps) / n_layers - refill_us
                a = card.microseconds(run0, reps) / n_layers - refill_us
            old_t.append(a)
            new_t.append(b)
        med_a, med_b = statistics.median(old_t), statistics.median(new_t)
        spread_a = max(old_t) - min(old_t)
        gains = [a - b for a, b in zip(old_t, new_t)]
        bound = (SHARE * DEEP * 9 / 8) / 868e3
        print(
            f"TIME  latent_split (12L graph, -{refill_us:.2f}us mail): {med_a:6.3f} -> {med_b:6.3f} us  ({med_b - med_a:+6.3f} us, {(med_b/med_a - 1)*100:+5.1f}%)  "
            f"HBM_bound={bound:.2f} us  old_spread={spread_a:.3f}  lap_gains={[round(g, 3) for g in gains]}  "
            f"all_win={all(g > 0 for g in gains)} beat_spread={all(g > spread_a for g in gains)}"
        )
    finally:
        for e, g in ((er, gr), (e0, g0), (e1, g1)):
            card("cuGraphExecDestroy", e)
            card("cuGraphDestroy", g)
        for l in layers:
            for r in l.values():
                r.free()
        for r in (ready_box, fault, *boxes):
            r.free()


def main() -> None:
    ours_dir = Path(sys.argv[1]).resolve()
    card = Card(0)
    print(f"CARD  {card.name}  LIBDIR={ours_dir}")
    ours = Kind(card, ours_dir, "attention")
    base_dir = ours_dir.parents[1] / "base" / ours_dir.name
    base = None
    if base_dir.is_dir() and base_dir.resolve() != ours_dir:
        h_new = file_sha256(ours_dir / "libhoneypot_attention.so")
        h_old = file_sha256(base_dir / "libhoneypot_attention.so")
        assert h_new != h_old, "new and base libraries have identical SHA-256!"
        base = open_base(card, base_dir, "attention", ours.forms)
        assert ours.lib._handle != base.lib._handle, "dlopen returned the same handle!"
        print(f"BASE  {base_dir} (sha256 {h_old[:12]} vs {h_new[:12]})")
    check_correctness(card, ours, base)
    if "--times" in sys.argv:
        assert base is not None, "--times needs build/base/sm beside build/NAME/sm"
        bench_cold_layers(card, ours, base)
    print("ALL HELD")


if __name__ == "__main__":
    main()
