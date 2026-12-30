# SPDX-License-Identifier: Apache-2.0
"""The public service's size limit, the maker's processor, 27 blocks and merger.
Run with CHECKPOINT ASKED OUT. Add --probe PROBE for the byte comparison and
--pack PACK for every packed weight. ASKED comes from deepseek/tests/pictures.py.
"""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image
from safetensors import safe_open
import torch
from transformers.models.qwen2_vl.image_processing_qwen2_vl import Qwen2VLImageProcessor
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeVisionConfig, Qwen4MoeVisionModel

from weights import image


def build(root: Path) -> Qwen4MoeVisionModel:
    config = Qwen4MoeVisionConfig(**json.loads((root / "config.json").read_text())["vision_config"])
    config._attn_implementation = "sdpa"
    with torch.device("meta"):
        model = Qwen4MoeVisionModel(config)
    table = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    names = {k: v for k, v in table.items() if k.startswith("model.visual.")}
    assert len(names) == 333 and len(model.blocks) == 27
    state = {}
    for filename in sorted(set(names.values())):
        with safe_open(root / filename, framework="pt", device="cpu") as f:
            for key, shard in names.items():
                if shard == filename:
                    state[key.removeprefix("model.visual.")] = f.get_tensor(key)
    model.load_state_dict(state, strict=True, assign=True)
    model.rotary_emb = type(model.rotary_emb)(config)
    print("maker", config.rope_parameters, len(state), "tensors", flush=True)
    return model.eval()


def weights(model: Qwen4MoeVisionModel, folder: Path) -> None:
    head, data = image(folder / "pictures.hpk")
    state = model.state_dict()
    for item in head["tensors"]:
        expected = state.pop(item["name"].removeprefix("model.visual.")).half().numpy()
        start = item["offset"]
        got = data[start:start + item["bytes"]].view("<f2").reshape(item["shape"])
        assert np.isfinite(got).all() and np.array_equal(got, expected), item["name"]
    assert not state
    print("all 333 weights agree with the checkpoint")


@torch.inference_mode()
def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("checkpoint", "asked", "out"):
        p.add_argument(field, type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--probe", type=Path)
    mode.add_argument("--pictures", nargs="+", help="run both towers on these files from ASKED")
    p.add_argument("--pack", type=Path)
    args = p.parse_args()
    root = args.checkpoint
    model = build(root)
    if args.pack:
        weights(model, args.pack)
    processor = Qwen2VLImageProcessor.from_pretrained(root, local_files_only=True,
                                                       size={"shortest_edge": 65536, "longest_edge": 4194304})
    if args.probe:
        paths = sorted({name for line in (args.asked / "questions.jsonl").read_text().splitlines()
                        for name in json.loads(line)["pictures"]})
    else:
        paths = args.pictures or ["bars-plain.png", "carrots.jpeg", "small-12.png", "scan-wright.jpg", "states.png", "terminal.png"]
        # Converting the same tower back from BF16 rounds 17 of 18 rotary
        # frequencies even in the next FP32 run. Keep both originals.
        towers = [(model.float(), torch.float32, "float"), (build(root).bfloat16(), torch.bfloat16, "half16")]
    total = 0
    for name in paths:
        src = args.asked / name
        # Use PNG for the pixel comparison to distinguish resizing from JPEG decoding.
        rgb = Image.open(src).convert("RGB")
        dest = args.out / name
        dest.mkdir(parents=True, exist_ok=True)
        rgb.save(dest / "input.png")
        batch = processor(images=rgb, return_tensors="pt")
        pixel, grid = batch.pixel_values, batch.image_grid_thw
        t, h, w = grid[0].tolist()
        assert t == 1 and h * w <= 16384 and h % 2 == w % 2 == 0
        pairs = pixel.reshape(-1, 3, 2, 256)
        assert torch.equal(pairs[:, :, 0], pairs[:, :, 1])
        patches = ((pairs[:, :, 0] + 1) * 127.5).round().byte().contiguous().numpy().tobytes()
        total += len(patches)
        if args.probe:
            got = subprocess.check_output([args.probe, dest / "input.png", "qwen4"])
            assert np.frombuffer(got[:8], "<u4").tolist() == [h // 2, w // 2], name
            assert got[8:] == patches, (name, len(patches))
            continue
        (dest / "patches").write_bytes(patches)
        (dest / "grid").write_text(f"{h//2} {w//2}\n")
        for tower, dtype, tag in towers:
            out = tower(pixel.to(dtype), grid_thw=grid).pooler_output.float().numpy()
            assert out.shape == (h * w // 4, 2048) and np.isfinite(out).all()
            out.tofile(dest / tag)
        print(name, h, w, out.shape, flush=True)
    print(len(paths), "pictures,", total, "RGB samples")


if __name__ == "__main__":
    main()
