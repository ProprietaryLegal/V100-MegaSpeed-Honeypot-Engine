# SPDX-License-Identifier: Apache-2.0
"""Run the 27 blocks in four slices on a single card. Compare every row with
the maker's FP32 output and the maker's own BF16 distance to that output.
Arguments are KERNELS PICTURES.HPK REFERENCES followed by picture names.
"""
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).parents[2] / "test"))
from card import Card, Kind, Room
from flash_tower import Weights


def errors(rows: np.ndarray, reference: np.ndarray) -> np.ndarray:
    assert rows.shape == reference.shape and np.isfinite(rows).all()
    err = np.linalg.norm(rows - reference, axis=1) / np.linalg.norm(reference, axis=1)
    return np.array([err.mean(), err.max()])


def compare(card: Card, lib: Kind, weights: Weights, path: Path) -> None:
    h, w = map(int, (path / "grid").read_text().split())
    cells = h * w
    raw = np.fromfile(path / "patches", np.uint8).reshape(4 * cells, 768)
    reference, bf16 = [np.fromfile(path / file, "<f4").reshape(cells, 2048) for file in ("float", "half16")]
    bound = errors(bf16, reference)
    assert (errors(np.roll(reference, 1, axis=0), reference) > bound).any(), "the test missed exchanged rows"
    rooms = []

    def room(array: np.ndarray) -> Room:
        rooms.append(Room(card, array))
        return rooms[-1]

    def empty(rows: int, width: int, dtype=np.float16) -> Room:
        return room(np.full((rows, width), np.nan, dtype))

    def call(door: str, **args: object) -> None:
        lib.door("qwen_" + door, **args)()

    def pair(name: str) -> dict[str, Room]:
        return {k: weights["model.visual." + name + "." + k] for k in ("weight", "bias")}

    turns = np.arange(2 * max(w, h), dtype=np.float64)[:, None] * 10000. ** (-np.arange(18) / 18.)
    angles = room(np.stack([np.cos(turns), np.sin(turns)], 1).astype("<f4"))
    kv = empty(4 * cells, 2304)
    output = empty(cells, 2048)
    shares = []
    for rank in range(4):
        a, b = cells * rank // 4, cells * (rank + 1) // 4
        n = (b - a) * 4
        past = empty(n, 1152, np.float32)
        call("patch", rows=n, first=a * 4, lines=2*h, across=2*w, input=room(raw[4*a:4*b]),
             table=weights["model.visual.pos_embed.weight"], past=past, **pair("patch_embed.proj"))
        shares.append((a * 4, n, past, empty(n, 1152), empty(n, 3456), empty(n, 1152), empty(n, 4304)))
    for i in range(27):
        block = f"blocks.{i}."
        for first, n, past, row, qkv, q, _ in shares:
            call("center", rows=n, past=past, output=row, **pair(block + "norm1"))
            call("dense", rows=n, width=1152, columns=3456, input=row, output=qkv, **pair(block + "attn.qkv"))
            call("turn", rows=n, first=first, across=2*w, places=2*max(w, h), angles=angles, input=qkv,
                 q=q, kv=kv.at + first * 4608)
        for _, n, past, row, _, q, mid in shares:
            call("attend", rows=n, total=4*cells, q=q, kv=kv, output=row)
            call("add", rows=n, width=1152, input=row, past=past, **pair(block + "attn.proj"))
            call("center", rows=n, past=past, output=row, **pair(block + "norm2"))
            call("dense", rows=n, width=1152, columns=4304, input=row, output=mid, **pair(block + "mlp.linear_fc1"))
            call("add", rows=n, width=4304, input=mid, past=past, **pair(block + "mlp.linear_fc2"))
    for first, n, past, row, _, q, _ in shares:
        call("center", rows=n, past=past, output=row, **pair("merger.norm"))
        call("dense", rows=n//4, width=4608, columns=4608, input=row, output=q, **pair("merger.linear_fc1"))
        call("dense", rows=n//4, width=4608, columns=2048, input=q, output=output.at + first * 1024,
             **pair("merger.linear_fc2"))
    which = room(np.array([-1, cells - 1, 0, -1], np.int32))
    wide = room(np.zeros((4, 4, 2048), "<f4"))
    call("over", rows=4, taken=cells, source=which, kept=output, wide=wide)
    card.wait()
    got = output.get().astype(np.float32)
    overlay = wide.get()
    assert not overlay[[0, 3]].any() and (overlay[[1, 2]] == got[[-1, 0], None]).all()
    actual = errors(got, reference)
    print(path.name, cells, "relative error mean, worst", actual, "maker BF16", bound, flush=True)
    assert (actual <= bound).all(), path.name
    for allocation in rooms:
        allocation.get()
        allocation.free()


if __name__ == "__main__":
    libs, pack, refs, *names = sys.argv[1:]
    assert names
    device = Card(0)
    vision = Kind(device, Path(libs), "vision")
    tensors = Weights(device, Path(pack))
    for name in names:
        compare(device, vision, tensors, Path(refs) / name)
