# SPDX-License-Identifier: Apache-2.0
"""Replay Nano mixer and FFN projections from real HPK stripes on four ranks."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import ctypes as C
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "crates/nano/tests"))
from cut import Device, Image, Kind, Room
from older import Older
from proof import activate
from nano_read_nemo import Gemm, I, P, compare, verify
from nano_read_wide_test import identical


def product(library: Path, device: Device, x: np.ndarray, w: np.ndarray) -> np.ndarray:
    device.select()
    older = Older(library)
    compute_stream = older.fn("session_compute_stream")
    compute_stream.restype = P

    def call(symbol: str, *args: object) -> None:
        if older.fn(symbol)(*args):
            raise RuntimeError((symbol, older.why()))

    with ExitStack() as stack:
        sess = P()
        call("session_create", device.index, C.byref(sess))
        stack.callback(older.fn("session_destroy"), sess)
        queue = P(compute_stream(sess))
        assert queue.value
        a, b, y = (Room(device.card, t) for t in (x, w, np.full((len(x), len(w)), np.nan, np.float16)))
        for mem in (a, b, y):
            stack.callback(mem.free)
        desc = Gemm((P * 4)(a.at, b.at, None, y.at), (I * 3)(len(x), len(w), x.shape[1]), 1, 0, False, True)
        device.card("cuCtxSynchronize")
        call("gemm_fp16", sess, C.byref(desc), queue)
        call("stream_sync", queue)
        return y.get()


def replay(devices: list[Device], library: Path, kernels: Path, pack: Path, data: Path,
           n: int, kind: str, spoil: bool, bench: bool) -> None:
    with np.load(data / "cuts.npz") as archive:
        d = dict(archive)
    hp = [Image(pack, rank) for rank in range(4)]

    def whole(name: str) -> np.ndarray:
        if name.endswith("w1.weight"):
            return np.concatenate([r.get(name).reshape(-1, 3072) for r in hp])
        return np.concatenate([r.get(name).reshape(3072, -1) for r in hp], axis=1)

    repeat = np.arange(n) % len(d["wide"])
    initial = d["wide"][repeat]
    mixer = kind in ("gdp", "dsa")
    if kind == "gdp":
        key = "layers.0.attention.wo"
        sample = np.concatenate(d["states"], axis=1)
    elif kind == "dsa":
        key = "layers.5.attention.wo"
        with np.load(data / "vectors/attention_sparse_mqa.npz") as attn:
            sample = np.tile(attn["output"].reshape(len(d["wide"]), -1), (1, 4))
    else:
        prefix, layer = ("layers.1.ffn.ffn", 1) if kind == "dense" else ("layers.5.shared_experts", 6)
        key = prefix + ".w2"
        with np.load(data / "hf" / f"layer{layer}.npz") as hf:
            sample = activate(hf["x"].astype(np.float32) @ whole(prefix + ".w1.weight").astype(np.float32).T)
    w = whole(key + ".weight")
    assert sample.shape == (len(d["wide"]), w.shape[1]) and sample.dtype == w.dtype == np.float16
    x = sample[repeat]
    expected = (sample.astype(np.float64) @ w.astype(np.float64).T)[repeat]
    reference = np.concatenate([product(library, dev, quarter, w)
                                for dev, quarter in zip(devices, np.split(x, 4), strict=True)])
    stride = n * 3072 * 2
    boxes, memory, calls = [], [], []
    quarters = np.split(initial, 4)
    if kind == "shared":
        with np.load(data / "vectors/state_write_three.npz") as sample:
            routed = sample["routed"][repeat]
    for dev in devices:
        dev.select()
        boxes.append(Room(dev.card, np.zeros(256 + 6 * stride, np.uint8)))
    for dev in devices:
        dev.select()
        i = dev.index
        stripe = np.split(x, 4, axis=1)[i]
        local = np.split(x, 4)[i]
        fields = dict(input=stripe, matrix=np.split(w, 4, axis=1)[i], local=local, whole=w,
                      heads=np.full_like(local, np.nan), partial=np.full((n, 3072), np.nan, np.float16),
                      wide=initial, output=np.full_like(reference, np.nan), read=d["read"], norm=d["norm"],
                      owned=quarters[i], next_read=np.full_like(reference[:n // 4], np.nan),
                      write=d["write"], retention=d["keep"])
        if kind == "shared":
            fields["routed"] = routed
            fields["own_routed"] = np.split(routed, 4)[i]
        mem = {k: Room(dev.card, v) for k, v in fields.items()}
        memory.append(mem)
        both = dict(rank=i, cards=4, rows=n, stride=stride, width=stripe.shape[1], routed=None,
                    box0=boxes[0], box1=boxes[1], box2=boxes[2], box3=boxes[3],
                    **{k: mem[k] for k in ("wide", "partial", "read", "norm", "write", "retention", "output")})
        state = Kind(dev.card, kernels, "state")
        old = state.door("nano_read_wide", **both, streams=3, input=mem["input"], matrix=mem["matrix"])
        new = state.door("nano_read_rows", **both, heads=mem["heads"] if mixer else None,
                         input=mem["input" if mixer else "local"], matrix=mem["whole"])
        own = state.door("nano_read_own", **(both | dict(wide=mem["owned"], output=mem["next_read"])),
                         heads=mem["heads"] if mixer else None,
                         input=mem["input" if mixer else "local"], matrix=mem["whole"])
        share = state.door("nano_read_share", rank=i, cards=4, rows=n, stride=stride,
                           box0=boxes[0], box1=boxes[1], box2=boxes[2], box3=boxes[3],
                           input=mem["next_read"], output=mem["output"])
        programs = {"stripes": (old,), "rows": (new,), "local": (own, share)}
        if kind == "shared":
            # Only the owner needs the routed contribution. Compare that
            # slice with the old whole-row update on the full routed plane.
            add = both | dict(heads=None, input=mem["local"], matrix=mem["whole"], routed=mem["routed"])
            programs["routed"] = (state.door("nano_read_rows", **add),)
            add.update(wide=mem["owned"], output=mem["next_read"], routed=mem["own_routed"])
            programs["local_routed"] = (state.door("nano_read_own", **add), share)
        calls.append(programs)

    def run(side: str, laps: int, delay: int | None = None) -> tuple[float, dict[str, np.ndarray]]:
        local_only = side in ("local", "local_routed")
        for dev, mem, pair in zip(devices, memory, calls, strict=True):
            dev.select()
            mem["wide"].put(initial)
            mem["owned"].put(quarters[dev.index])
            mem["next_read"].put(np.full_like(reference[:n // 4], np.nan))
            mem["output"].put(np.full_like(reference, np.nan))
            mem["partial"].put(np.full_like(reference, np.nan))
            dev.card("cuCtxSynchronize")
            dev.gate.close()
            dev.card("cuEventRecord", dev.card.start, dev.card.queue)
            for _ in range(laps):
                for launch in pair[side]:
                    launch()
            dev.card("cuEventRecord", dev.card.stop, dev.card.queue)
        for dev in sorted(devices, key=lambda v: v.index == delay):
            if dev.index == delay:
                time.sleep(.020)
            dev.gate.open()
        times, partials, owned = [], [], []
        result = {}
        for dev, mem, box in zip(devices, memory, boxes, strict=True):
            dev.select()
            dev.card.wait()
            ms = C.c_float()
            dev.card("cuEventElapsedTime", C.byref(ms), dev.card.start, dev.card.stop)
            times.append(ms.value * 1000 / laps)
            assert not box.get()[:4].any()
            if laps > 1:
                continue
            if side != "stripes" and mixer:
                identical(mem["heads"].get(), np.split(x, 4)[dev.index], "heads")
            partial = mem["partial"].get()
            assert np.isnan(partial[n // 4:]).all()
            partials.append(partial[:n // 4])
            if local_only:
                owned.append(mem["owned"].get())
                identical(mem["next_read"].get(), np.split(mem["output"].get(), 4)[dev.index], "local read")
            for k in (("output",) if local_only else ("wide", "output")):
                value = mem[k].get()
                if spoil and side != "stripes" and dev.index == 3 and k == "wide":
                    value.view(np.uint16).flat[-1] ^= 1
                identical(value, result.setdefault(k, value), f"{kind} {k} rank {dev.index}")
        if laps == 1:
            if local_only:
                result["wide"] = np.concatenate(owned)
            update = np.concatenate(partials)
            if side != "stripes":
                compare(f"{kind} {n} product", update, reference, expected)
            result["update"] = update
        return max(times), result

    _, correct = run("rows", 1)
    for late in (0, 3):
        _, delayed = run("rows", 1, late)
        for field in correct:
            identical(delayed[field], correct[field], field)
    src = dict(initial=initial, wide=np.full_like(initial, np.nan), update=correct["update"],
               output=np.full_like(reference, np.nan), norm=d["norm"],
               **{k: d[k].astype(np.float32) for k in ("read", "write", "keep")})
    verify(library, devices, "wide", correct, [src] * 4)
    for late in (None, 0, 3):
        _, local_result = run("local", 1, late)
        for field in correct:
            identical(local_result[field], correct[field], f"owned {kind} {field} delay {late}")
    if kind == "shared":
        _, full = run("routed", 1)
        assert not np.array_equal(full["wide"], correct["wide"])
        for late in (None, 0, 3):
            _, split = run("local_routed", 1, late)
            for field in full:
                identical(split[field], full[field], f"routed {field} delay {late}")
        print(f"{n} shared plus routed exact on all ranks", flush=True)
    print(f"{kind} {n} local streams and gathered reads exact on all ranks", flush=True)
    if bench:
        run("stripes", 1)
        times = [[], []]
        for lap in range(4):
            for side in (lap % 2, 1 - lap % 2):
                times[side].append(run(("stripes", "rows")[side], 8)[0])
        print(f"{kind} {n} us x8 old {times[0]} rows {times[1]}", flush=True)
    for dev, mem, box in zip(devices, memory, boxes, strict=True):
        dev.select()
        for item in [*mem.values(), box]:
            item.get()
            item.free()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for path in ("kernels", "data", "pack"):
        parser.add_argument(path, type=Path)
    parser.add_argument("library", type=Path, help="folder with the older build's library")
    parser.add_argument("--sizes", nargs="+", type=int, default=[4096, 1024])
    parser.add_argument("--kinds", nargs="+", default=["gdp", "dsa", "shared", "dense"])
    parser.add_argument("--spoil", action="store_true")
    parser.add_argument("--bench", action="store_true")
    args = parser.parse_args()
    assert all(512 <= n <= 4096 and n % 512 == 0 for n in args.sizes)
    team = [Device(i, 4, args.kernels, max(args.sizes)) for i in range(4)]
    for a in team:
        a.select()
        for b in team:
            if a is not b:
                a.card("cuCtxEnablePeerAccess", b.ctx, 0)
    for size in args.sizes:
        for form in args.kinds:
            replay(team, args.library, args.kernels, args.pack, args.data, size, form, args.spoil, args.bench)
