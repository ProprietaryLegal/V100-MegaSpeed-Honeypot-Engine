# SPDX-License-Identifier: Apache-2.0
"""A checkpoint of DeepSeek V4.1 Flash 1214 for a machine that already has its experts, cut for the cards (crates/pack/src/planes.rs).

  thin.py copy CHECKPOINT OUT    model-thin.safetensors: all but the experts, the Engram tables, the drafter and the picture tower, 10 GB
  thin.py index FOLDER           the index of the shards that lie in FOLDER

Bytes are copied, never changed. The folder of a pack then holds model-thin, the drafter's shards 44 to 46, the tables' 47 and 48, the small
files, token-map.bin and experts576."""
import json
import struct
import sys
from pathlib import Path


def header(path: Path) -> tuple[dict, int]:
    with path.open("rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n)), 8 + n


def copy(root: Path, out: Path) -> None:
    where = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    names = [n for n in where if n.split(".")[0] in ("layers", "embed", "head", "norm") and ".ffn.experts." not in n and ".engram." not in n]
    heads = {s: header(root / s) for s in sorted({where[n] for n in names})}
    names.sort(key=lambda n: (where[n], heads[where[n]][0][n]["data_offsets"][0]))
    entries, at = {}, 0
    for n in names:
        t = heads[where[n]][0][n]
        size = t["data_offsets"][1] - t["data_offsets"][0]
        entries[n] = {"dtype": t["dtype"], "shape": t["shape"], "data_offsets": [at, at + size]}
        at += size
    text = json.dumps(entries).encode()
    out.mkdir(parents=True, exist_ok=True)
    with (out / "model-thin.safetensors").open("xb") as to:
        to.write(struct.pack("<Q", len(text)) + text)
        for i, n in enumerate(names):
            first, last = heads[where[n]][0][n]["data_offsets"]
            with (root / where[n]).open("rb") as f:
                f.seek(heads[where[n]][1] + first)
                left = last - first
                while left:
                    part = f.read(min(left, 64 << 20))
                    assert part, f"{n} ends early"
                    to.write(part)
                    left -= len(part)
            if i % 200 == 0:
                print(i, len(names), n, flush=True)
    print("DONE", len(names), "tensors,", at, "bytes")


def index(folder: Path) -> None:
    shards = sorted(folder.glob("*.safetensors"))
    where = {n: s.name for s in shards for n in header(s)[0] if n != "__metadata__"}
    (folder / "model.safetensors.index.json").write_text(json.dumps({"weight_map": where}))
    print(len(where), "tensors in", len(shards), "shards")


if __name__ == "__main__":
    copy(*map(Path, sys.argv[2:4])) if sys.argv[1] == "copy" else index(Path(sys.argv[2]))
