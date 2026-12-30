# SPDX-License-Identifier: Apache-2.0
"""Read Rust-prepared device slabs through the independent V-12 inverse.

Run after public_experts, with the same INKLING_PREPARED and INKLING_BASE
and the V-12 checkout on INKLING_PUBLIC. This test uses only CPU tensors.
"""
import os
from pathlib import Path
import sys

import torch

sys.path.insert(0, os.environ["INKLING_PUBLIC"])
from models.inkling2.engine.packs import some_as_kernels_read, some_experts
from models.inkling2.shape import ExpertPack


def check(name: str, expert: int) -> int:
    path = Path(os.environ["INKLING_BASE"]) / f"{name}.experts"
    packed = torch.from_file(str(path), size=ExpertPack().bytes, dtype=torch.uint8)
    expected = some_experts(packed, torch.tensor([expert]))
    saved = Path(os.environ["INKLING_PREPARED"]) / f"{name}.{expert}"
    data = torch.from_file(str(saved), size=saved.stat().st_size, dtype=torch.uint8).clone()
    if data.numel() != 4_478_976:
        raise ValueError(f"wrong slab length in {saved}")

    def matches() -> bool:
        result = some_as_kernels_read(data, torch.tensor([0]))
        fields = vars(expected)
        return len(fields) == 4 and fields.keys() == vars(result).keys() and all(
            torch.equal(got, fields[key]) for key, got in vars(result).items())

    for at in [0, 1024, 2_985_984, data.numel() - 1]:
        data[at] ^= 1
        if matches():
            raise ValueError(f"missed changed byte {at} in {saved}")
        data[at] ^= 1
    if not matches():
        raise ValueError(f"wrong device layout in {saved}")
    return data.numel()


if __name__ == "__main__":
    torch.set_num_threads(2)
    cases = [("L00r0", 0), ("L05r1", 97), ("L17r2", 191), ("L47r3", 383)]
    total = sum(check(name, expert) for name, expert in cases)
    print(f"{total} bytes in four experts matched, caught 16 changed values")
