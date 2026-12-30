# SPDX-License-Identifier: Apache-2.0
"""muse_groups.py PACKER ORIGINAL NVFP4 TEMP. Spoil one fused group at a time, with the real first layer."""
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import save_file
from torch import Tensor


def get(folder: Path, names: set[str]) -> dict[str, Tensor]:
    shards = json.loads((folder / "model.safetensors.index.json").read_text())["weight_map"]
    values = {}
    for name in names:
        with safe_open(folder / shards[name], "pt") as file:
            values[name] = file.get_tensor(name)
    return values


def check(packer: Path, original: Path, release: Path, temp: Path) -> None:
    language = "model.language_model."
    layer = language + "layers.0."
    index = json.loads((release / "model.safetensors.index.json").read_text())["weight_map"]
    names = {n for n in index if n.startswith((layer, language + "embed_tokens."))}
    for part, peer in [("self_attn.v_proj", "self_attn.q_proj"), ("mlp.up_proj", "mlp.gate_proj")]:
        name = layer + part + ".weight"
        with tempfile.TemporaryDirectory(dir=temp) as scratch:
            root = Path(scratch)
            shutil.copyfile(release / "config.json", root / "config.json")
            entries = get(release, {n for n in names if not n.startswith(name)})
            save_file(entries | get(original, {name}), root / "model.safetensors")
            result = subprocess.run([packer, "build", root, root / "pack", "2", "1"], text=True, capture_output=True)
            if result.returncode != 1 or not all(s in result.stderr for s in (name, layer + peer, "BF16", "NVFP4")):
                raise AssertionError(result)
            if (root / "pack").exists():
                raise AssertionError("a refused group wrote a pack")
            print(result.stderr.strip())


if __name__ == "__main__":
    check(*(Path(a).resolve() for a in sys.argv[1:]))
