# SPDX-License-Identifier: Apache-2.0
"""shared_inputs.py CAPTURES GGUF BINDS OUT LAYER...: what rounds of the serving twelve-card build gave its shared expert, as OUT/shared<N>.npz.

Needs torch and no card. CAPTURES/dense-<N>-4.pt: a round's six rows with card 0's planes of gate and up, and what came out. GGUF: the file
that build serves its dense matrices from. BINDS: the folder with its v41downq_bind.py, whose `pack` lays the third matrix."""
import struct
import sys
from pathlib import Path

import numpy as np
import torch


def tensor(path: Path, name: str) -> tuple[list[int], int, int]:
    """Shape (the last number runs slowest), type and place of a tensor in a GGUF file."""
    with path.open("rb") as f:
        number = lambda form: struct.unpack("<" + form, f.read(struct.calcsize(form)))[0]  # noqa: E731
        text = lambda: f.read(number("Q")).decode()  # noqa: E731
        plain = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}

        def value(kind: int) -> object:
            if kind == 8:
                return text()
            if kind == 9:
                inner, many = number("I"), number("Q")
                return [value(inner) for _ in range(many)]
            return number(plain[kind])

        assert f.read(4) == b"GGUF" and number("I") == 3
        tensors, keys = number("Q"), number("Q")
        step = 32
        for _ in range(keys):
            key = text()
            said = value(number("I"))
            step = said if key == "general.alignment" else step
        infos = {}
        for _ in range(tensors):
            own = text()
            infos[own] = [number("Q") for _ in range(number("I"))], number("I"), number("Q")
        shape, kind, at = infos[name]
        return shape, kind, (f.tell() + step - 1) // step * step + at


def main() -> None:
    captures, gguf, binds, out = map(Path, sys.argv[1:5])
    sys.path.insert(0, str(binds))
    from v41downq_bind import pack

    for layer in map(int, sys.argv[5:]):
        said = torch.load(captures / f"dense-{layer}-4.pt", weights_only=True, map_location="cpu")
        assert said["role"] == "shared" and said["split"] == 2 and said["warps"] == 8
        shape, kind, at = tensor(gguf, f"blk.{layer}.ffn_down_shexp.weight")
        assert shape == [2304, 5120] and kind == 13, "the third matrix is no Q5_K"
        planes = pack(np.fromfile(gguf, np.uint8, 5120 * 1584, offset=at).reshape(5120, 1584), 0)
        np.savez(out / f"shared{layer}.npz", hidden=said["x"].numpy(), served=torch.cat(said["views"], 1).numpy(),
                 **{f"{n}{i}": said[n][i].numpy() for n in ("codes", "high", "scale") for i in (0, 1)},
                 low=planes.low.numpy(), step=planes.scale.numpy(), top=planes.top.numpy())
        print(layer, "the shared expert's three matrices")


if __name__ == "__main__":
    main()
