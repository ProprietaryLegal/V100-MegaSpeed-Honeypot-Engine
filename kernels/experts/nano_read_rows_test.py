# SPDX-License-Identifier: Apache-2.0
"""Full logits and down projection on four cards versus one quarter and an exchange."""
from __future__ import annotations

import argparse
import ctypes as C
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "crates/nano/tests"))
from cut import Device, Image, Kind, Room


def trial(devices: list[Device], folder: Path, source: dict[str, np.ndarray],
          n: int, baseline: bool, spoil: bool, bench: bool, library: Path | None) -> None:
    sections = np.array_split(np.arange(n), 4)
    size = len(sections[0])
    indices = np.arange(n) % len(source["shortcut"])
    stride = 1616 * size
    boxes, runs, libraries = [], [], []
    for dev in devices:
        dev.select()
        boxes.append(Room(dev.card, np.zeros(256 + 6 * stride, np.uint8)))
    blank = dict(ids=np.full((n, 10), -1, np.int32), gains=np.full((n, 10), np.nan, np.float32),
                 latent=np.full((n, 768), np.nan, np.float16))
    for dev in devices:
        dev.select()
        hp = Kind(dev.card, folder, "experts")
        mul = Kind(dev.card, folder, "multiply")
        libraries.append((hp, mul))
        initial = dict(shortcut=source["shortcut"][indices], bias=source["bias"], gate=source["gate"],
                       matrix=source["matrix"], logits=np.zeros((n, 512), np.float32), **blank)
        initial.update({"local_" + k: v[:size] for k, v in blank.items()})
        mem = dev.temp
        for key, array in initial.items():
            mem[key] = Room(dev.card, array)
        pair = []
        for local in (False, True):
            first = int(sections[dev.index][0]) if local and not baseline else 0
            length = len(sections[dev.index]) if local and not baseline else n
            def address(key: str) -> int:
                if key == "shortcut":
                    return mem[key].at + first * initial[key].strides[0]
                return mem["local_" + key if local and not baseline else key].at
            programs = [hp.door("nano_read_router", rows=length, shortcut=address("shortcut"),
                                gate=mem["gate"], bias=mem["bias"], ids=address("ids"),
                                gains=address("gains"), logits=mem["logits"]),
                        mul.door("half_rows", rows=length, input=address("shortcut"), width=3072,
                                 matrix=mem["matrix"], columns=768, output=address("latent"))]
            if local and not baseline:
                join = "nano_read_join" if n % 512 == 0 else "nano_read_tail"
                programs.append(hp.door(join, rows=n, rank=dev.index, cards=4, stride=stride,
                                        box0=boxes[0], box1=boxes[1], box2=boxes[2], box3=boxes[3],
                                        local_ids=mem["local_ids"], local_gains=mem["local_gains"],
                                        local_latent=mem["local_latent"], ids=mem["ids"],
                                        gains=mem["gains"], latent=mem["latent"]))
            pair.append(programs)
        runs.append(pair)
    reference: dict[str, np.ndarray] = {}

    def batch(side: int, late: int | None, laps: int) -> float:
        for dev in devices:
            dev.select()
            for key, empty in blank.items():
                dev.temp[key].put(empty)
            card = dev.card
            card("cuCtxSynchronize")
            dev.gate.close()
            card("cuEventRecord", card.start, card.queue)
            for _ in range(laps):
                for step in runs[dev.index][side]:
                    step()
            card("cuEventRecord", card.stop, card.queue)
        for dev in sorted(devices, key=lambda d: d.index == late):
            if dev.index == late:
                time.sleep(.020)
            dev.gate.open()
        times = []
        for dev in devices:
            dev.select()
            card = dev.card
            card.wait()
            assert not boxes[dev.index].get()[:4].any()
            ms = C.c_float()
            card("cuEventElapsedTime", C.byref(ms), card.start, card.stop)
            times.append(ms.value*1000/laps)
            for key in blank:
                actual = dev.temp[key].get()
                if key == "ids":
                    np.testing.assert_array_equal(actual, source["ids"][indices])
                assert np.isfinite(actual).all()
                if side and spoil and dev.index == 1 and key == "gains":
                    actual.view(np.uint32)[-1, -1] ^= 0x80000000
                if key not in reference:
                    reference[key] = actual
                np.testing.assert_array_equal(actual.view(np.uint8), reference[key].view(np.uint8),
                                              err_msg=f"{key} rank {dev.index} delay {late}")
        return max(times)

    batch(0, None, 1)
    for late in (None, 0, 3):
        batch(1, late, 1)
    print(f"{n} rows all ranks, IDs, gains and latent projection exact", flush=True)
    if library is not None:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "state"))
        from nano_read_nemo import verify
        assert not baseline
        inputs = []
        for dev in devices:
            dev.select()
            part = slice(dev.index * size, (dev.index + 1) * size)
            owned = {k: v.copy() for k, v in blank.items()}
            for key in blank:
                owned[key][part] = dev.temp["local_" + key].get()
            inputs.append(owned)
        verify(library, devices, "routes", reference, inputs)
    if bench:
        times: list[list[float]] = [[], []]
        for lap in range(4):
            for side in (lap % 2, 1 - lap % 2):
                times[side].append(batch(side, None, 16))
        print(f"{n} rows x16 us full {times[0]} split {times[1]}", flush=True)
        if max(times[1]) >= min(times[0]) - np.ptp(times[0]):
            raise ValueError("INCONCLUSIVE: gain within full spread")
    for dev in devices:
        dev.finish(blank)
        boxes[dev.index].free()


def replay(kernels: Path, pack: Path, vectors: Path, sizes: list[int], **options: bool | Path | None) -> None:
    assert all(512 <= n <= 4096 for n in sizes)
    if options["library"] is not None and any(n % 4 for n in sizes):
        raise ValueError("the reference's equal-quarter exchange needs a multiple of four")
    with np.load(vectors / "experts_choose_ten.npz") as data:
        source = dict(data)
    source["matrix"] = Image(pack, 0).get("layers.5.routed_expert_down_proj.weight").reshape(768, 3072)
    devices = [Device(i, 4, kernels, 1) for i in range(4)]
    for dev in devices:
        dev.select()
        for peer in devices:
            if peer is not dev:
                dev.card("cuCtxEnablePeerAccess", peer.ctx, 0)
    for n in sizes:
        trial(devices, kernels, source, n, **options)
    for dev in devices:
        dev.select()
        for room in [*dev.mail.values(), dev.state]:
            room.get()
            room.free()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("kernels", "pack", "vectors"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--library", type=Path, help="also gather identical quarters with the reference")
    parser.add_argument("--sizes", type=int, nargs="+", default=[4096, 1024, 512])
    for option in ("baseline", "spoil", "bench"):
        parser.add_argument("--" + option, action="store_true")
    replay(**vars(parser.parse_args()))
