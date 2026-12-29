# SPDX-License-Identifier: Apache-2.0
"""Four real HPK stripes. Delay either outer rank, then time identical stream updates."""
from __future__ import annotations

import argparse
import ctypes as C
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "crates/nano/tests"))
from compare import rows
from cut import Device, Kind, Room
from proof import read, rms, write


def identical(actual: np.ndarray, expected: np.ndarray, name: str) -> None:
    assert np.isfinite(actual).all() and actual.size, name
    np.testing.assert_array_equal(actual.view(np.uint16), expected.view(np.uint16), err_msg=name)


def exercise(devices: list[Device], kernels: Path, data: dict[str, np.ndarray], n: int,
             maximum: int, latent: bool, baseline: bool, spoil: bool, bench: bool,
             library: Path | None, previous: Path | None) -> None:
    repeat = np.arange(n) % len(data["wide"])
    if latent:
        assert not n % 512
        normed = rms(data["experts"].sum(0, dtype=np.float32).astype(np.float16), data["latent_norm"])
        projected = (normed.astype(np.float32) @ data["up"].astype(np.float32).T).astype(np.float16)
        expect = dict(mid=normed[repeat], output=projected[repeat])
    else:
        initial = data["wide"][repeat]
        update = sum(x.astype(np.float32) @ w.astype(np.float32).T
                     for x, w in zip(data["states"], data["matrix"], strict=True)).astype(np.float16)
        routed = data.get("routed")
        if routed is not None and library is not None:
            raise ValueError("the installed residual comparison takes a pre-summed update")
        wide = write(data["wide"], data["write"], data["keep"], update, routed)
        expect = dict(wide=wide[repeat], output=read(wide, data["read"], data["norm"])[repeat])
    boxes, scratch, runs = [], [], []
    stride = maximum * 3072 * 2
    for a in devices:
        a.select()
        boxes.append(Room(a.card, np.zeros(256 + 6 * stride, np.uint8)))
        scratch.append(Room(a.card, np.zeros((n, 3072), np.float16)))
    states = []
    for a in devices:
        a.select()
        if latent:
            fields = dict(input=data["experts"][a.index][repeat].astype(np.float16),
                          matrix=data["up"], norm=data["latent_norm"],
                          mid=np.zeros_like(expect["mid"]), output=np.zeros_like(expect["output"]))
            a.setup(devices, fields, "nano_latent", 768, n, maximum)
        else:
            fields = dict(input=data["states"][a.index][repeat], matrix=data["matrix"][a.index],
                          width=data["states"].shape[-1], streams=3, wide=initial, write=data["write"],
                          retention=data["keep"], routed=None if routed is None else routed[repeat],
                          read=data["read"], norm=data["norm"], output=np.zeros((n, 3072), np.float16))
            a.setup(devices, fields, "nano_wide", 3072, n, maximum)
        programs = [a.launch]
        if baseline:
            programs.append(a.launch)
        else:
            values = {k: a.fields[k] for k in fields}
            if not latent:
                values["partial"] = scratch[a.index]
            for folder in [kernels] if previous is None else [kernels, previous]:
                state = Kind(a.card, folder, "state")
                if folder == kernels:
                    up_state = state
                states.append(state)
                programs.append(state.door("nano_read_latent" if latent else "nano_read_wide",
                                           rank=a.index, cards=4, rows=n, stride=stride,
                                           box0=boxes[0], box1=boxes[1], box2=boxes[2], box3=boxes[3],
                                           **values))
            if latent:
                programs.append(up_state.door(
                    "nano_read_up", rank=a.index, cards=4, rows=n, stride=stride,
                    box0=boxes[0], box1=boxes[1], box2=boxes[2], box3=boxes[3], **values))
        runs.append(programs)

    def batch(side: int, hold: int | None, laps: int, reference: dict[str, np.ndarray]) -> float:
        for a in devices:
            a.select()
            if latent:
                a.temp["mid"].put(np.full_like(expect["mid"], np.nan))
            else:
                a.temp["wide"].put(initial)
            a.temp["output"].put(np.full((n, 3072), np.nan, np.float16))
            a.card("cuCtxSynchronize")
            a.gate.close()
            card = a.card
            card("cuEventRecord", card.start, card.queue)
            for _ in range(laps):
                runs[a.index][side]()
            card("cuEventRecord", card.stop, card.queue)
        for a in sorted(devices, key=lambda d: d.index == hold):
            if hold == a.index:
                time.sleep(.020)
            a.gate.open()
        times = []
        for a in devices:
            a.select()
            card = a.card
            card.wait()
            ms = C.c_float()
            card("cuEventElapsedTime", C.byref(ms), card.start, card.stop)
            times.append(ms.value * 1000 / laps)
            assert not a.state.get().view(np.uint32)[0]
            assert not boxes[a.index].get()[:4].any(), (a.index, hold)
            for key, want in expect.items():
                result = a.temp[key].get()
                if key not in reference:
                    if laps == 1:
                        rows(key, result, want)
                    reference[key] = result
                if spoil and side == 1 and a.index == 3 and key == ("mid" if latent else "wide"):
                    result.view(np.uint16).flat[-1] ^= 1
                # Mid is workspace. With the split, only the owner's quarter is produced.
                local = slice(a.index * n // 4, (a.index + 1) * n // 4)
                part = local if side and key == "mid" and not baseline else slice(None)
                if latent and side == len(runs[a.index]) - 1 and not baseline and key == "output":
                    assert np.isnan(result[n // 4:]).all()
                    identical(result[:n // 4], reference[key][local], f"owned up rank {a.index} delay {hold}")
                else:
                    identical(result[part], reference[key][part], f"{n} rows {key} rank {a.index} delay {hold}")
        return max(times)

    sample: dict[str, np.ndarray] = {}
    batch(0, None, 1, sample)
    if previous is not None:
        batch(2, None, 1, sample)
    reference = sample
    if latent and library is not None:
        # The long exchange has generation barriers. Match the original
        # sixteen-bit values against the reference before testing the expansion.
        from nano_read_nemo import latent as installed
        sources = []
        for a in devices:
            a.select()
            sources.append(dict(input=a.temp["input"].get(), norm=data["latent_norm"],
                                up=data["up"], output=np.zeros_like(expect["output"])))
        reference = installed(library, devices, sources)
        rows("reference mid", reference["mid"], expect["mid"])
        rows("reference up", reference["output"], expect["output"])
    for hold in (None, 0, 3):
        batch(1, hold, 1, reference)
        if latent and not baseline:
            batch(len(runs[0]) - 1, hold, 1, reference)
    label = "reference" if latent and library is not None else "local"
    print(f"{n} rows 4 ranks exact with {label} before and after 20 ms delay on 0 and 3", flush=True)
    if library is not None and not latent:
        from nano_read_nemo import verify
        # A rank owns one tile of every four. The partial room now holds
        # the complete, rounded sums which were sent to all other ranks.
        update = np.empty_like(sample["output"])
        for a in devices:
            a.select()
            at = np.arange(n) // 128 % 4 == a.index
            update[at] = scratch[a.index].get()[:n // 4]
        source = dict(initial=initial, wide=np.full_like(initial, np.nan), update=update,
                      output=np.full_like(update, np.nan), norm=data["norm"],
                      **{k: data[k].astype(np.float32) for k in ("read", "write", "keep")})
        verify(library, devices, "wide", sample, [source] * 4)
    if bench:
        times: list[list[float]] = [[], []]
        for lap in range(4):
            # Wide writes back its previous streams. Compare matching
            # sequences of eight updates each time the order is reversed.
            repeated: dict[str, np.ndarray] = {}
            for side in (lap % 2, 1 - lap % 2):
                which = 2 if previous is not None and side == 0 else side
                want = (reference if side else sample) if latent else repeated
                times[side].append(batch(which, None, 8, want))
        print(f"{n} rows x8 us prior {times[0]} split {times[1]}", flush=True)
        if max(times[1]) >= min(times[0]) - np.ptp(times[0]):
            raise ValueError("INCONCLUSIVE: gain within prior spread")
    for a in devices:
        a.finish(expect)
        for room in (boxes[a.index], scratch[a.index]):
            room.get()
            room.free()


def replay(kernels: Path, cuts: Path, sizes: list[int], **options: bool | Path | None) -> None:
    assert all(65 <= n <= 4096 for n in sizes)
    with np.load(cuts) as inputs:
        data = dict(inputs)
    devices = [Device(i, 4, kernels, max(sizes)) for i in range(4)]
    for a in devices:
        a.select()
        for b in devices:
            if a is not b:
                a.card("cuCtxEnablePeerAccess", b.ctx, 0)
    for n in sizes:
        exercise(devices, kernels, data, n, max(sizes), **options)
    for a in devices:
        a.select()
        for room in [*a.mail.values(), a.state]:
            room.get()
            room.free()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kernels", type=Path)
    parser.add_argument("cuts", type=Path)
    parser.add_argument("--previous", type=Path, help="compare with the earlier prompt library which matches short mail")
    parser.add_argument("--library", type=Path, help="the reference library on TP4, full 512-row tiles")
    parser.add_argument("--sizes", type=int, nargs="+", default=[4096, 1024, 129, 65])
    for option in ("bench", "spoil", "baseline", "latent"):
        parser.add_argument("--" + option, action="store_true")
    args = parser.parse_args()
    if args.previous is not None and (args.baseline or not args.bench):
        parser.error("--previous requires --bench and the prompt kernel")
    if args.latent and any(n % 512 for n in args.sizes):
        parser.error("--latent requires whole 512-row tiles, e.g. --sizes 4096 1024")
    if args.latent and not args.baseline and args.library is None:
        parser.error("--latent needs --library for the full-precision installed sum and up projection")
    if args.library is not None and (args.baseline or any(n % 512 for n in args.sizes)):
        parser.error("--library requires whole 512-row tiles and the prompt kernel")
    replay(**vars(args))
