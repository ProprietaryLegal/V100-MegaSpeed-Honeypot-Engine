# SPDX-License-Identifier: Apache-2.0
"""Compare rank bytes with independent slices of the Mistral shards."""
from pathlib import Path
import argparse
import json
import numpy as np


def metadata(path: Path) -> tuple[int, dict]:
    with path.open("rb") as f:
        n = int.from_bytes(f.read(8), "little")
        return 8 + n, json.loads(f.read(n))


def main() -> None:
    cli = argparse.ArgumentParser()
    cli.add_argument("source", type=Path)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--spoil", action="store_true")
    a = cli.parse_args()
    index = json.loads((a.source / "consolidated.safetensors.index.json").read_bytes())["weight_map"]
    files = {s: metadata(a.source / s) for s in set(index.values())}
    count = 0
    seen = set()
    for rank in range(4):
        data = a.folder / f"rank{rank}.bin"
        planes = json.loads(data.with_suffix(".json").read_bytes())
        for plane in planes:
            key = plane["name"]
            seen.add((rank, key))
            shard = index[key]
            base, tensors = files[shard]
            t = tensors[key]
            dt = {"U8": "u1", "F32": "<f4", "BF16": "<u2"}[t["dtype"]]
            w = np.memmap(a.source / shard, dtype=dt, mode="r",
                          offset=base + t["data_offsets"][0], shape=tuple(t["shape"]))
            if ".experts." in key or ".shared_experts." in key or ".ffn.ffn." in key:
                w = np.split(w, 4, axis=int(".w2." in key))[rank]
            elif ".attention.wo.weight" in key:
                w = np.split(w, 4, axis=1)[rank]
            elif (key.startswith(("layers.0.attention.", "layers.2.attention.", "layers.4.attention.", "layers.7.attention.")) or
                  key.endswith(".attention.wq.weight")):
                w = np.split(w, 4, axis=0)[rank]
            if dt == "<u2":
                w = (w.astype("<u4") << 16).view("<f4").astype("<f2")
            actual = np.memmap(data, dtype=w.dtype, mode="c", shape=w.shape, offset=plane["start"])
            assert w.nbytes == plane["bytes"], key
            if a.spoil and rank == 1 and key == "layers.5.experts.0.w2.weight_scale":
                actual.flat[0] ^= 1
            np.testing.assert_array_equal(actual.view("u1"), np.ascontiguousarray(w).view("u1"), err_msg=key)
            count += w.size
        for key in ("layers.0.attention.wk.weight", "layers.2.attention.v_conv1d.weight",
                    "layers.1.ffn.ffn.w2.weight", "layers.5.attention.wo.weight",
                    "layers.5.experts.0.w2.weight_scale", "layers.7.experts.511.w1.weight",
                    "mtp_layers.0.experts.9.w2.weight", "mtp_linear.weight", "layers.5.router_biases"):
            assert (rank, key) in seen, (rank, key)
    print(f"TP4 {len(seen)} rank tensors, {count} source elements, all bytes equal")


if __name__ == "__main__":
    main()
