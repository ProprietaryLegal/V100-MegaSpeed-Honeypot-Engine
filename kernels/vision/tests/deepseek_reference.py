# SPDX-License-Identifier: Apache-2.0
"""deepseek_reference.py MAKER OUT PICTURE...: the maker's tower and aligner for each picture, on processors, in FP32 and in the BF16 the maker runs.

MAKER is the folder of the published model with its `inference`. OUT/<name>/ gets grid (lines and columns of patches), patches (bytes), float and half16 (the cells' rows in FP32 as the
FP32 and as the BF16 run have them) and steps.npz: what goes into and comes out of the parts of the first and the last block in FP32, for the tests of single kernels. In FP32 the pixels are
(byte / 255 - 0.5) / 0.5 as they are; the BF16 run rounds them first, as the maker's image_processor.py does."""
import importlib
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np
from safetensors import safe_open
import torch


def load(maker: Path, module: torch.nn.Module, prefix: str) -> torch.nn.Module:
    index = json.loads((maker / "model.safetensors.index.json").read_text())["weight_map"]
    found = {}
    for file in {f for name, f in index.items() if name.startswith(prefix)}:
        with safe_open(maker / file, framework="pt", device="cpu") as shard:
            found |= {name.removeprefix(prefix): shard.get_tensor(name) for name, where in index.items() if where == file and name.startswith(prefix)}
    module.load_state_dict(found, strict=True)
    return module


@torch.inference_mode()
def main() -> None:
    maker, out = Path(sys.argv[1]), Path(sys.argv[2])
    sys.path[:0] = [str(maker / "inference")]
    vision, images = importlib.import_module("vision"), importlib.import_module("image_processor")
    args = SimpleNamespace(**json.loads((maker / "inference/config.json").read_text()))
    towers = {}
    for kind in (torch.float32, torch.bfloat16):
        torch.set_default_dtype(kind)
        towers[kind] = load(maker, vision.ViT(args), "vision.").to(kind), load(maker, vision.Aligner(args), "aligner.").to(kind)
    torch.set_default_dtype(torch.float32)
    print("weights read:", sum(p.numel() for m in towers[torch.float32] for p in m.parameters()), flush=True)
    for path in map(Path, sys.argv[3:]):
        folder = out / path.stem
        folder.mkdir(parents=True, exist_ok=True)
        rounded, lines, columns, down, across = images.load_image({"data": path.read_bytes()}, args)
        steps = ((torch.arange(256) / 255 - 0.5) / 0.5)
        # back from the BF16 values to the bytes: each byte has one of its own
        order = torch.searchsorted(steps.to(torch.bfloat16).float(), rounded.float())
        assert torch.equal(steps.to(torch.bfloat16)[order], rounded)
        order.numpy().astype(np.uint8).tofile(folder / "patches")
        (folder / "grid").write_text(f"{lines} {columns}\n")
        for kind, name in ((torch.float32, "float"), (torch.bfloat16, "half16")):
            tower, aligner = towers[kind]
            begin, kept, hooks = time.monotonic(), {}, []
            if kind == torch.float32:
                for i in (0, 31):
                    block = tower.blocks[i]
                    parts = {"norm1": block.norm1, "qkv": block.attn.wqkv, "wo": block.attn.wo, "norm2": block.norm2, "w1": block.mlp.w1, "w2": block.mlp.w2, "all": block}
                    for part, module in parts.items():
                        def keep(_, given, came, at=f"{i}.{part}"):
                            kept[at + ".in"], kept[at] = given[0].numpy().copy(), came.numpy().copy()
                        hooks.append(module.register_forward_hook(keep))
                hooks.append(tower.patch_embed.register_forward_hook(lambda _, __, came: kept.update(patch=came.numpy().copy())))
                hooks.append(tower.norm.register_forward_hook(lambda _, __, came: kept.update(end=came.numpy().copy())))
                hooks.append(aligner.w1.register_forward_hook(lambda _, given, came: kept.update({"cells": given[0].numpy().copy(), "wide": came.numpy().copy()})))
            pixels = steps[order] if kind == torch.float32 else rounded
            rows = aligner(tower(pixels, lines, columns), lines, columns)
            for hook in hooks:
                hook.remove()
            assert rows.shape == (down * across, 5120) and torch.isfinite(rows).all()
            rows.float().numpy().tofile(folder / name)
            if kept and lines * columns <= 2200:
                np.savez(folder / "steps.npz", **kept)
            if kept:
                peaks = {part: float(np.abs(values).max()) for part, values in kept.items()}
                print("   largest:", ", ".join(f"{part} {peak:.3g}" for part, peak in peaks.items() if not part.endswith(".in")), flush=True)
            print(f"{path.stem}: {lines} by {columns} patches, {down} by {across} cells, {name} in {time.monotonic() - begin:.1f} s", flush=True)
        exact, theirs = (np.fromfile(folder / name, "<f4").reshape(-1, 5120).astype(np.float64) for name in ("float", "half16"))
        off = np.linalg.norm(theirs - exact, axis=1) / np.linalg.norm(exact, axis=1)
        print(f"{path.stem}: the maker's BF16 is off by {off.mean():.5f} in the mean, {off.max():.5f} in the worst row", flush=True)


if __name__ == "__main__":
    main()
