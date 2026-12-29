# SPDX-License-Identifier: Apache-2.0
"""Check every local plane against the published checkpoint, including the split direction."""
import json
from pathlib import Path
import sys
import numpy as np


def check(folder, model):
    source = model / "model.safetensors"
    with source.open("rb") as f:
        length = int.from_bytes(f.read(8), "little")
        weights = json.loads(f.read(length))
    ranks = sorted(folder.glob("rank*.hpk"))
    assert len(ranks) in (1, 2, 4), folder
    for rank, path in enumerate(ranks):
        with path.open("rb") as f:
            f.seek(12)
            size = int.from_bytes(f.read(4), "little")
            f.seek(24)
            head = json.loads(f.read(size))
        assert head["rank"] == rank and head["cards"] == len(ranks)
        assert head["drafter"] == json.loads((model / "config.json").read_bytes())
        start = path.stat().st_size - head["data_bytes"]
        planes = {w["name"][8:]: w for w in head["tensors"] if w["name"].startswith("dflash2.")}
        assert planes.keys() == weights.keys()
        for name, meta in weights.items():
            assert meta["dtype"] == "BF16"
            split = name.endswith(("_codebook", "attn.q_proj.weight", "attn.o_proj.weight",
                                   "mlp.up_proj.weight", "mlp.gate_proj.weight", "mlp.down_proj.weight"))
            src = np.memmap(source, "<u2", "r", 8 + length + meta["data_offsets"][0], tuple(meta["shape"]))
            if split:
                src = np.split(src, len(ranks))[rank]
            plane = planes[name]
            assert tuple(plane["shape"]) == src.shape, name
            packed = np.memmap(path, "<f2", "r", start + plane["offset"], src.shape)
            for first in range(0, len(src), 512):
                rows = slice(first, first + 512)
                original = (src[rows].astype("<u4") << 16).view("<f4")
                np.testing.assert_array_equal(packed[rows], original.astype("<f2"), err_msg=name)
        print(path, len(planes), "planes", sum(w["bytes"] for w in planes.values()), "bytes", flush=True)


if __name__ == "__main__":
    for pack in sys.argv[2:]:
        check(Path(pack), Path(sys.argv[1]))
