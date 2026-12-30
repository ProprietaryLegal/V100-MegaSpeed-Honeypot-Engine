# SPDX-License-Identifier: Apache-2.0
"""V-12 decode attention. Same golden-near directory as multiply/ink_test.py.

Run ink_attend_test.py CAPTURES [LIBRARY_DIR]. Without CUDA, check the
independent FP64 judge, row layout and rejection of spoiled output.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root / "test"), str(root / "multiply")]
from card import Card, Kind, Room
from ink_test import field


# V-12 engine/kv8.py. Build bytes in logical order before interleaving the
# keys. The scale and offset are halves, including at the point of encoding.
def encode(x: np.ndarray) -> np.ndarray:
    group = x.astype("f4").reshape(*x.shape[:-1], 4, 32)
    low = group.min(axis=-1, keepdims=True)
    scale = ((group.max(axis=-1, keepdims=True) - low) * (1024 / 253.5)).astype("f2")
    offset = (low - scale.astype("f4") * (1 + .75 / 1024)).astype("f2")
    factor = np.divide(1024., scale.astype("f4"), out=np.zeros_like(low), where=scale > 0)
    code = np.rint((group - offset.astype("f4")) * factor - 1024).clip(0, 255)
    pairs = np.concatenate([scale, offset], axis=-1).view("u1")
    return np.concatenate([code.reshape(x.shape).astype("u1"), pairs.reshape(*x.shape[:-1], 16)], axis=-1)


def decode(x: np.ndarray) -> np.ndarray:
    code = x[..., :128].astype("f8").reshape(*x.shape[:-1], 4, 32)
    parts = np.ascontiguousarray(x[..., 128:]).view("<f2").astype("f8").reshape(*x.shape[:-1], 4, 2)
    y = parts[..., :1] * (1 + code / 1024) + parts[..., 1:]
    return y.reshape(*x.shape[:-1], 128).astype("f2")


def slabs(x: np.ndarray) -> np.ndarray:
    row = x.reshape(2, 2, -1, 8, 144)
    codes = row[..., :128].copy()
    keys = codes[0].reshape(2, -1, 8, 8, 16)
    keys[:] = keys.swapaxes(-2, -3).copy()
    return np.concatenate([codes.reshape(2, 2, -1, 1024), row[..., 128:].reshape(2, 2, -1, 128)], axis=-1)


def unslab(x: np.ndarray) -> np.ndarray:
    slab = x.reshape(2, 2, -1, 1152)
    codes = slab[..., :1024].copy().reshape(2, 2, -1, 8, 8, 16)
    codes[0] = codes[0].swapaxes(-2, -3).copy()
    return np.concatenate([codes.reshape(2, 2, -1, 128), slab[..., 1024:].reshape(2, 2, -1, 16)], axis=-1)


def clip(x: np.ndarray, length: float) -> np.ndarray:
    return x * (length / np.maximum(length, np.linalg.norm(x, axis=-1, keepdims=True)))


class Layer:
    def __init__(self, directory: Path, layer: int):
        self.far = layer % 6 == 5
        self.layer = layer
        archive = directory / f"L{layer:02}.w00038.safetensors"
        dense = directory / f"L{layer:02}r0.dense"
        self.weights = {name: field(dense, name, "F32") for name in
                        ("q_scale", "r_scale", "rel_proj", "k_taps", "v_taps")}
        self.taps = np.stack([self.weights["k_taps"], self.weights["v_taps"]])
        self.taps[:, 0] += 1
        self.table = np.concatenate([self.weights["rel_proj"].T.copy().astype("f2").view("u1").ravel(),
                                     self.weights["q_scale"].view("u1").ravel(),
                                     self.weights["r_scale"].view("u1").ravel(), self.taps.view("u1").ravel()])
        self.wide = np.zeros((8, 3872), "f2")
        for name, start, heads in [("q_raw", 0, 12), ("gate_raw", 1536, 12), ("r_raw", 3072, 12),
                                   ("sink", 3264, 12), ("k_raw", 3296, 2), ("k_dyn", 3552, 2),
                                   ("v_raw", 3584, 2), ("v_dyn", 3840, 2)]:
            if name.endswith("_dyn") and not self.far:
                continue
            rows = field(archive, name, "F32")[8:, :heads].reshape(8, -1)
            self.wide[:, start:start + rows.shape[1]] = rows
        self.previous = np.stack([field(archive, key, "F32")[:, :2] for key in ("k", "v")]).astype("f2")
        self.raw = np.concatenate([field(archive, key, "F32")[:, :2].reshape(16, 256)
                                   for key in ("k_raw", "v_raw")], axis=1).astype("f2")

    def prepare(self, pos: int):
        places = (pos + 8 + 4095) // 4096 * 4096 if self.far else 1088
        past = np.arange(max(0, pos - places), pos)
        history = np.zeros((32, 512), "f2")
        history[past[-32:] % 32] = self.raw[(past[-32:] - pos + 8) % 16]
        kv = np.zeros((2, 2, places, 128), "f2")
        kv[:, :, past % places] = self.previous[:, (past - pos + 8) % 16].transpose(0, 2, 1, 3)
        return history, encode(kv) if self.far else kv

    def reference(self, pos: int, history: np.ndarray, kv: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        w = self.wide.astype("f8")
        h = history.astype("f8").copy()
        next_kv = []
        for j, row in enumerate(w):
            h[(pos + j) % 32] = np.r_[row[3296:3552], row[3584:3840]]
            lines = h[(pos + j - np.arange(4)) % 32].reshape(4, 2, 2, 128)
            taps = self.taps.astype("f8").reshape(2, 4, 2, 128).transpose(1, 0, 2, 3)
            if self.far:
                dynamic = np.stack([row[3552:3560], row[3840:3848]]).reshape(2, 2, 4).transpose(2, 0, 1)
                taps += dynamic[..., None]
            k, v = (lines * taps).sum(axis=0) / np.sqrt(9 if self.far else 5)
            next_kv.append([clip(k, np.sqrt(512)), v / np.sqrt((v * v).mean(axis=-1, keepdims=True) + 1e-6)])
        new = np.array(next_kv).transpose(1, 2, 0, 3)
        updated = kv.copy()
        updated[:, :, (pos + np.arange(8)) % kv.shape[2]] = encode(new) if self.far else new
        keys, values = (decode(updated) if self.far else updated).astype("f8")
        q = clip(w[:, :1536].reshape(8, 12, 128) * self.weights["q_scale"], np.sqrt(512)) / np.sqrt(128)
        r = clip(w[:, 3072:3264].reshape(8, 12, 16) * self.weights["r_scale"], 8)
        rel = self.weights["rel_proj"].astype("f2").astype("f8")
        result = np.empty_like(q)
        for j in range(8):
            end = pos + j + 1
            at = np.arange(0 if self.far else max(0, end - 1024), end)
            slots = at % kv.shape[2]
            score = np.einsum("hgc,hkc->hgk", q[j].reshape(2, 6, 128), keys[:, slots]).reshape(12, -1)
            recent = min(1024, end)
            score[:, -recent:] += r[j] @ rel[:, :recent][:, ::-1]
            if self.far:
                score *= 1 + .1 * np.log(max(end / 8192, 1))
            sink = w[j, 3264:3276, None]
            shift = np.maximum(sink, score.max(axis=-1, keepdims=True))
            p = np.exp(score - shift)
            p /= np.exp(sink - shift) + p.sum(axis=-1, keepdims=True)
            result[j] = np.einsum("hgk,hkc->hgc", p.reshape(2, 6, -1), values[:, slots]).reshape(12, 128)
        return result.reshape(8, 1536) / (1 + np.exp(-w[:, 1536:3072])), new


def judge(got: np.ndarray, expected: np.ndarray, live: int):
    if not np.isnan(got[live:]).all():
        raise ValueError("an inactive output changed")
    delta = np.abs(got[:live] - expected[:live])
    if not np.isfinite(delta).all() or (delta > .006 + .008 * np.abs(expected[:live])).any():
        raise ValueError(f"attention element, largest error {delta.max()}")
    ratio = np.linalg.norm(delta, axis=1) / np.linalg.norm(expected[:live], axis=1)
    if not np.isfinite(ratio).all() or (ratio > .005).any():
        raise ValueError(f"attention row relative error {ratio.max()}")
    return ratio.max(initial=0.)


def test(layer: Layer, pos: int, lib: Kind | None):
    history, kv = layer.prepare(pos)
    expected, new = layer.reference(pos, history, kv)
    packed = slabs(kv) if layer.far else kv
    if layer.far:
        np.testing.assert_array_equal(unslab(packed), kv)
    if not np.isfinite(expected).all() or np.count_nonzero(expected) < 12000:
        raise ValueError("short or nonfinite reference")
    judge(expected.astype("f2"), expected, 8)
    try:
        judge(-expected.astype("f2"), expected, 8)
    except ValueError:
        pass
    else:
        raise ValueError("missed a reversed sign")
    print(f"L{layer.layer:02} at {pos}, {expected.size} FP64, {new.size} new keys and values")
    if lib is None:
        return
    card = lib.card
    buffers = []

    def room(array: np.ndarray) -> Room:
        r = Room(card, array)
        buffers.append(r)
        return r

    weights = {name: room(x) for name, x in layer.weights.items()}
    table = room(np.zeros_like(layer.table))
    lib.door("ink_table", **weights, table=table)()
    card.wait()
    if not np.array_equal(table.get(), layer.table):
        raise ValueError("incorrect attention table")
    h = np.zeros(16, "i4")
    h[:4] = [1, 1, pos, 8]
    histories = np.stack([np.zeros_like(history), history])
    caches = np.stack([np.zeros_like(packed), packed])
    poison = np.full((8, 1536), np.nan, "f2")
    head, past, cache = room(h), room(histories), room(caches)
    wide, out = room(layer.wide), room(poison)
    status = room(np.zeros(1, "u4"))
    blank = np.full(1228800, 0x7f, "u1")
    scratch = room(blank)
    fields = {"pages": kv.shape[2] // 4096} if layer.far else {}
    call = lib.door("ink_global" if layer.far else "ink_local",
                    slots=2, kv_step=packed.nbytes, history_step=history.nbytes,
                    limit=5500000000, head=head, wide=wide, kv=cache, history=past,
                    table=table, gated=out, room=scratch, status=status, **fields)
    worst = 0.
    full = None
    for live in [*range(8, -1, -1), *([8] * 19 if pos in (1087, 8193) else [])]:
        h[3] = live
        head.put(h)
        past.put(histories)
        cache.put(caches)
        changed = layer.wide.copy()
        changed[live:] = np.nan
        wide.put(changed)
        out.put(poison)
        call()
        card.wait()
        if status.get()[0] or not np.array_equal(head.get(), h):
            raise ValueError(f"device status {status.get()[0]:#x} or header changed")
        got = out.get()
        worst = max(worst, judge(got, expected, live))
        if full is None:
            full = got.copy()
        np.testing.assert_array_equal(got[:live].view("u2"), full[:live].view("u2"))
        updated = histories.copy()
        updated[1, (pos + np.arange(live)) % 32] = layer.raw[8:8 + live]
        if not np.array_equal(past.get().view("u2"), updated.view("u2")):
            raise ValueError("convolution history")
        now = cache.get()
        if not np.array_equal(now[0], caches[0]):
            raise ValueError("another slot changed")
        rows = unslab(now[1]) if layer.far else now[1]
        indices = (pos + np.arange(live)) % kv.shape[2]
        written = rows[:, :, indices]
        if layer.far:
            # Independent RMS and clipping differ by a rounding step. Bound
            # the opened values by the group's actual quantization interval.
            step = np.ptp(new[:, :, :live].reshape(2, 2, live, 4, 32), axis=-1) / 253.5
            error = np.abs(decode(written) - new[:, :, :live]).reshape(2, 2, live, 4, 32)
            if not np.isfinite(error).all() or (error > .003 + 1.1 * step[..., None]).any():
                raise ValueError("new KV8 row")
        else:
            np.testing.assert_allclose(written, new[:, :, :live], atol=.0001, rtol=.001)
        rows[:, :, indices] = kv[:, :, indices]
        if not np.array_equal(rows, kv):
            raise ValueError("changed a key or value outside the live rows")
        if not np.array_equal(scratch.get(), blank):
            raise ValueError("split workspace failed to clear")
    np.testing.assert_array_equal(table.get(), layer.table)
    for buf in buffers:
        buf.free()
    print(f"all live counts 0..8, largest row relative error {worst:.6g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("captures", type=Path)
    parser.add_argument("library", nargs="?", type=Path)
    args = parser.parse_args()
    library = Kind(Card(0), args.library, "attention") if args.library else None
    for index, positions in [(0, [0, 1023, 1087]), (17, [0, 1024, 4094]), (47, [8193])]:
        case = Layer(args.captures, index)
        for position in positions:
            test(case, position, library)
    print("PASS", "device" if library else "host judges only")
