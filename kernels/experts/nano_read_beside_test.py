# SPDX-License-Identifier: Apache-2.0
"""One GDP span and one expert block, separately and together on a V100."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "crates/nano/tests"))
from cut import Card, Image, Kind, Room


def replay(kernels: Path, pack: Path, vectors: Path, recorded: Path,
           n: int, rank: int, spoil: bool, bench: bool) -> None:
    card = Card(0)
    gdp, experts, multiply = (Kind(card, kernels, kind) for kind in ("state", "experts", "multiply"))
    with ExitStack() as stack, np.load(vectors / "state_gdp.npz") as sample:
        def store(a: np.ndarray) -> Room:
            room = Room(card, a)
            stack.callback(room.free)
            return room

        def reserve(*shape: int, dtype: type = np.float16) -> Room:
            return store(np.full(shape, np.nan, dtype))

        hist = {k: np.zeros_like(sample[k]) for k in ("tail", "state")}
        fields = {k: store(sample[k]) for k in ("taps", "decay", "bias", "norm")}
        raw = sample["projected"]
        fields.update(spans=store(np.array([0, n, 0, 1], np.int32)),
                      projected=store(raw[np.arange(n) % len(raw)]),
                      conv=reserve(n, 4224), gated=reserve(n, 384, dtype=np.float32),
                      wy=reserve(n // 16, 6, 18178))
        image = Image(pack, rank)
        planes: dict[str, Room] = {}
        for i in (1, 2):
            for key, suffix, size in (("w", "", 768 * 1024 // 2), ("s", "_scale", 768 * 1024 // 32)):
                names = [f"layers.14.experts.{e}.w{i}.weight{suffix}" for e in range(512)]
                first = image.planes[names[0]]["start"]
                for e, name in enumerate(names):
                    assert image.planes[name] == dict(start=first + e * size, bytes=size)
                planes[f"{key}{i}"] = store(np.memmap(image.file, mode="r", offset=first,
                                                       dtype=np.uint8, shape=(512, size)))
        root = recorded / f"n4096-c0-r{rank}"
        for key, name, dtype, width in (("x", "latent_in", np.float16, 768),
                                         ("ids", "top_ids", np.int32, 10),
                                         ("gains", "top_weights", np.float32, 10)):
            data = np.fromfile(root / f"08-{name}.bin", dtype).reshape(4096, width)[:n]
            assert np.isfinite(data).all()
            if key == "ids":
                assert data.min() >= 0 and data.max() < 512
            planes[key] = store(data)
        planes["mid"] = reserve(n, 10, 1024)

        def outputs() -> dict[str, Room]:
            return dict(state=store(hist["state"]), tail=store(hist["tail"]),
                        mixed=reserve(n, 384), output=reserve(n, 768))

        old, new = outputs(), outputs()
        one = gdp.door("nano_read", rows=n, slots=1, **fields, state=old["state"],
                       tail=old["tail"], output=old["mixed"])
        two = experts.door("nano_read", rows=n, **planes, output=old["output"])

        def serial() -> None:
            one()
            two()

        serial()
        card.wait()
        expected = {k: v.get() for k, v in old.items()}
        assert all(np.isfinite(v).all() and v.any() for v in expected.values())

        def compare(mem: dict[str, Room]) -> None:
            for k, v in mem.items():
                np.testing.assert_array_equal(v.get().view(np.uint8), expected[k].view(np.uint8), err_msg=k)

        # Reusing the old scratch without clearing it could hide a missing write.
        for room in (fields["conv"], fields["gated"], fields["wy"], planes["mid"]):
            room.put(np.full(room.shape, np.nan, room.kind))
        together = experts.door("nano_read_beside", rows=n, slots=1, **fields, **planes, **new)
        together()
        card.wait()
        if spoil:
            wrong = new["output"].get()
            wrong.view(np.uint16).flat[-1] ^= 1
            new["output"].put(wrong)
            compare(new)
            raise AssertionError("missed a damaged expert result")
        compare(new)
        print(n, "exact expert, GDP, history and state", flush=True)
        for room in (*fields.values(), *planes.values()):
            room.get()
        if not bench:
            return
        mix = np.fromfile(root / "08-mix_in.bin", np.float16).reshape(4096, 3072)[:2048]
        assert mix.nbytes == 12 << 20
        cold = multiply.door("half_rows", rows=2048, width=3072, columns=132,
                             input=store(mix), matrix=store(mix[:132]), output=reserve(2048, 132))
        times: list[list[float]] = [[], []]
        calls = 16384 // n
        for lap in range(4):
            for side in (lap % 2, 1 - lap % 2):
                elapsed = 0.
                for _ in range(calls):
                    cold()
                    elapsed += card.microseconds((serial, together)[side], 1)
                times[side].append(elapsed / calls)
                compare((old, new)[side])
        for room in (*fields.values(), *planes.values()):
            room.get()
        print(n, "us serial", times[0], "beside", times[1], flush=True)
        if max(times[1]) >= min(times[0]) - np.ptp(times[0]):
            raise ValueError("INCONCLUSIVE: gain within prior spread")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for path in ("kernels", "pack", "vectors", "recorded"):
        parser.add_argument(path, type=Path)
    parser.add_argument("--rows", dest="n", type=int, choices=(1024, 4096), required=True)
    parser.add_argument("--rank", type=int, choices=range(4), default=0)
    parser.add_argument("--spoil", action="store_true")
    parser.add_argument("--bench", action="store_true")
    replay(**vars(parser.parse_args()))
