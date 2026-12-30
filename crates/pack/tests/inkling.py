# SPDX-License-Identifier: Apache-2.0
"""Build twelve HPKs and reconstruct the public files' SHA-256 from their payloads.

python3 inkling.py PACK CHECKPOINT NEW_DIR THREADS BASE CALIBRATED weights.sha256
BASE contains the published .experts, embed, head and draft files. CALIBRATED
contains only the 192 dense files and rank.r0 through rank.r3 that we need.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from typing import BinaryIO, NamedTuple


class Field(NamedTuple):
    name: str
    layout: str
    shape: list[int]
    size: int


def reference(path: Path) -> tuple[bytes, list[Field]]:
    if path.suffix == ".experts":
        return b"", [Field(name, "native", [size], size) for name, size in (
            ("code13", 1019215872), ("scale13", 127401984),
            ("code2", 509607936), ("scale2", 63700992))]
    with path.open("rb") as f:
        count = f.read(8)
        header = count + f.read(int.from_bytes(count, "little"))
    items = json.loads(header[8:])
    items.pop("__metadata__", None)
    fields = []
    for name, tensor in sorted(items.items(), key=lambda x: x[1]["data_offsets"][0]):
        start, end = tensor["data_offsets"]
        kind = {"F16": "fp16", "F32": "fp32", "U8": "native"}[tensor["dtype"]]
        fields.append(Field(name, kind, tensor["shape"], end - start))
    return header, fields


def files(k: int, base: Path, calibrated: Path):
    stage, r = divmod(k, 4)
    for layer in (range(17), range(17, 33), range(33, 48))[stage]:
        prefix = f"layers.{layer}."
        yield base / f"L{layer:02}r{r}.experts", prefix + "experts.", "pack"
        yield calibrated / f"L{layer:02}r{r}.dense", prefix, "pack-89"
    if stage != 1:
        yield base / f"embed.r{r}", "embed.", "pack"
    if stage == 2:
        yield base / f"head.r{r}", "head.", "pack"
        yield base / f"draft.r{r}", "draft.", "pack"
        yield calibrated / f"rank.r{r}", "rank.", "pack-89"


def check_payload(f: BinaryIO, start: int, tensors: dict, path: Path, prefix: str, expected: str) -> int:
    header, fields = reference(path)
    digest = hashlib.sha256(header)
    size = 0
    for field in fields:
        name = prefix + field.name
        got = tensors.pop(name)
        if (got["layout"], got["shape"], got["bytes"]) != field[1:]:
            raise ValueError(f"{name} expected {field}, got {got}")
        f.seek(start + got["offset"])
        remaining = field.size
        while remaining:
            block = f.read(min(remaining, 4 << 20))
            if not block:
                raise EOFError(f"{name} short by {remaining}")
            digest.update(block)
            remaining -= len(block)
        size += field.size
    if digest.hexdigest() != expected:
        raise ValueError(f"{path.name} expected {expected}, got {digest.hexdigest()}")
    return size


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("pack", "checkpoint", "output", "threads", "base", "calibrated", "manifest"):
        p.add_argument(key, type=str if key == "threads" else Path)
    args = p.parse_args()
    sums = {name: digest for digest, name in (line.split() for line in args.manifest.read_text().splitlines())}
    subprocess.run([args.pack, "build", args.checkpoint, args.output, "12", args.threads, "--inkling", args.calibrated], check=True)
    ranks = [args.output / f"rank{k}.hpk" for k in range(12)]
    if set(args.output.glob("*.hpk")) != set(ranks) or list(args.output.glob("*.partial")):
        raise ValueError("expected all twelve complete ranks")
    sources, seen = set(), set()
    total = 0
    for k, path in enumerate(ranks):
        h = json.loads(subprocess.check_output([args.pack, "head", path]))
        if (h["family"], h["rank"], h["cards"], h["pictures"]) != ("inkling2", k, 12, False) or not h["drafter"]:
            raise ValueError(f"wrong identity on rank {k}")
        sources.add(h["fingerprint"])
        tensors = {t["name"]: t for t in h["tensors"]}
        with path.open("rb") as f:
            for file, prefix, directory in files(k, args.base, args.calibrated):
                key = f"{directory}/{file.name}"
                total += check_payload(f, path.stat().st_size - h["data_bytes"], tensors, file, prefix, sums[key])
                seen.add(key)
        if tensors:
            raise ValueError(f"unexpected weights {list(tensors)}")
        subprocess.run([args.pack, "check", path, args.threads], check=True)
    if len(sources) != 1 or len(seen) != 400:
        raise ValueError(f"{len(sources)} sources and {len(seen)} distinct files")
    for name in ("tokenizer.json", "chat_template.jinja", "tokenizer_config.json"):
        if (args.output / name).read_bytes() != (args.checkpoint / name).read_bytes():
            raise ValueError(name)
    print(f"12 ranks, {len(seen)} public files and four repeated tables, {total} payload bytes match")


if __name__ == "__main__":
    main()
