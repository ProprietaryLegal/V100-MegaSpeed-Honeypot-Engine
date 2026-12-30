# SPDX-License-Identifier: Apache-2.0
"""CPU witness. Run from the repository root with Transformers and the original weights."""
import argparse
import io
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from safetensors import safe_open


def checkpoint(root: Path) -> dict[str, torch.Tensor]:
    index = json.loads((root / "model.safetensors.index.json").read_bytes())["weight_map"]
    names = {k: v for k, v in index.items() if k.startswith("model.vision_")}
    assert len(names) in (809, 1159), "neither the BF16 original nor the NVFP4 release"
    values = {}
    for file in sorted(set(names.values())):
        with safe_open(root / file, framework="pt", device="cpu") as shard:
            for name, origin in names.items():
                if origin == file:
                    values[name.removeprefix("model.")] = shard.get_tensor(name)
    return values


def expand(source: dict[str, torch.Tensor], name: str) -> torch.Tensor:
    raw = source[name]
    if raw.dtype == torch.bfloat16:
        return raw.float()
    if name + "_scale_inv" in source:
        assert raw.dtype == torch.float8_e4m3fn
        powers = source[name + "_scale_inv"].view(torch.float8_e8m0fnu).float()
        return (raw.float().unflatten(-1, (-1, 32)) * powers.unsqueeze(-1)).flatten(1)
    assert raw.dtype == torch.uint8 and name.endswith(".mlp.fc1.weight")
    codes = torch.stack([raw & 15, raw >> 4], -1).flatten(1)
    table = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.])
    levels = torch.cat([table, -table])[codes.long()].unflatten(-1, (-1, 16))
    return (levels * source[name + "_scale"].float().unsqueeze(-1) * source[name + "_scale_2"]).flatten(1)


def pack(root: Path, path: Path) -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "crates/pack/tests"))
    from witness import inverse

    with path.open("rb") as f:
        assert f.read(8) == b"HONEYPK\0"
        f.seek(12)
        size = int.from_bytes(f.read(4), "little")
        f.seek(24)
        head = json.loads(f.read(size))
    assert head["pictures"] is True, "pictures is false"
    start = (size + 24 + 2097151) & -2097152
    tensors = head["tensors"]
    src = checkpoint(root)
    # The release holds the first matrix of each MLP in NVFP4: codes and scales, 50 entries more.
    vision = [i for i, t in enumerate(tensors) if t["name"].startswith("vision_")]
    assert len(vision) == (809 if len(src) == 809 else 859) and vision == list(range(vision[0], vision[-1] + 1))
    used = set()
    total = 0
    for t in tensors[vision[0]:vision[-1] + 1]:
        name = t["name"]
        data = np.memmap(path, mode="r", offset=start + t["offset"], dtype="u1", shape=t["bytes"])
        raw = src[name]
        if t["layout"] == "fp16":
            expect = expand(src, name).half()
            if raw.dtype == torch.float8_e4m3fn:
                used.add(name + "_scale_inv")
            assert torch.isfinite(expect).all(), name
            assert list(expect.shape) == t["shape"], name
            expected = expect.view(torch.uint8).numpy().ravel()
            actual = data
            total += expect.numel()
        else:
            codes = name.endswith(".weight")
            assert t["layout"] == ("qpn2" if codes else "qpn2_scales")
            assert name.endswith((".mlp.fc1.weight", ".mlp.fc1.weight_scale"))
            if codes:
                assert np.float32(t["global_scale"]) == src[name + "_scale_2"].item()
                used.add(name + "_scale_2")
                assert t["shape"] == [8960, 1536]
                total += 8960 * 1536
            else:
                assert t["shape"] == [8960, 96]
            actual = inverse(data.reshape(raw.shape), codes).ravel()
            expected = raw.view(torch.uint8).numpy().ravel()
        assert name not in used and np.array_equal(actual, expected), name
        used.add(name)
    assert used == set(src) and total == 1_921_845_760, (set(src) - used, total)
    print(f"exact: {len(used)} checkpoint tensors, {len(vision)} packed entries, {total} logical values")


def pictures(case: str, photos: Path) -> list[Image.Image]:
    photo = Image.open(photos / "china.jpg").convert("RGB")
    if case in ("256", "1024", "4096"):
        side = 28 * int(int(case) ** .5)
        return [photo.resize((side, side), Image.Resampling.LANCZOS)]
    if case == "one":
        return [photo.resize((28, 28))]
    if case != "mixed":
        raise ValueError(case)
    pdf = Path(__file__).resolve().parents[3] / "docs/v100/sources/architecture/Jia-Dissecting-Volta-1804.06826.pdf"
    png = subprocess.check_output(["pdftoppm", "-f", "1", "-l", "1", "-singlefile", "-scale-to", "560", "-png", str(pdf)])
    page = Image.open(io.BytesIO(png)).convert("RGB")
    strip = Image.open(photos / "flower.jpg").convert("RGB")
    return [photo.resize((180, 118)), page.resize((168, 224)), strip.crop((0, 145, strip.width, 177)).resize((980, 28))]


def first_norm(root: Path, directory: Path) -> None:
    name = "model.language_model.layers.0.input_layernorm.weight"
    shard = json.loads((root / "model.safetensors.index.json").read_bytes())["weight_map"][name]
    with safe_open(root / shard, framework="pt", device="cpu") as file:
        first = file.get_tensor(name).float()
        assert first.shape == (6656,)
        first.numpy().tofile(directory / "first")


def images(folder: Path, photos: Path, probe: Path) -> None:
    """Feed the same lossless pictures to images::muse and check its entire tower input."""
    grid = np.loadtxt(folder / "grid", dtype=int, ndmin=2)
    data = bytearray()
    ends = [0]
    for i, (pic, (h, w)) in enumerate(zip(pictures(folder.name, photos), grid, strict=True)):
        path = folder / f"{i}.png"
        pic.save(path)
        buf = subprocess.check_output([str(probe), str(path), "muse"])
        cells = int(h * w)
        words = np.frombuffer(buf, dtype="<u4")
        assert words[:2].tolist() == [w * 28, h * 28]
        n = int((h + 15) // 16 * ((w + 15) // 16))
        assert words[2] == 0
        ends.extend((words[3:3+n] + ends[-1]).tolist())
        at = 3 + n + 12 * cells
        assert words[at:at + cells + 2].tolist() == [200080] + [200092] * cells + [200081]
        data.extend(buf[(at + cells + 2) * 4:])
    assert ends == np.fromfile(folder / "windows", "<i4").tolist()
    assert data == (folder / "patches").read_bytes()
    (folder / "images").write_bytes(data)
    print(folder.name, len(data) // 4, "samples exact through PNG, resize and patching")


class Encoder(torch.nn.Module):
    def __init__(self, root: Path):
        super().__init__()
        from transformers.models.muse_glimmer import modeling_muse_glimmer as meta

        cfg = meta.MuseGlimmerConfig.from_pretrained(root, local_files_only=True)
        vision = cfg.vision_config
        vision._attn_implementation = "sdpa"
        with torch.device("meta"):
            self.vision_tower = meta.MuseGlimmerVisionModel(vision)
            self.vision_adapter = meta.MuseGlimmerVisionAdapter(cfg)
            self.vision_projection = torch.nn.Linear(4096, 6656, bias=False)
        self.vision_tower.rotary_emb = meta.MuseGlimmerVisionRotaryEmbedding(vision)
        self.norm = meta.MuseGlimmerRMSNorm(eps=cfg.text_config.rms_norm_eps, with_scale=False)
        source = checkpoint(root)
        self.load_state_dict({k: expand(source, k) for k in self.state_dict()}, strict=True, assign=True)
        self.eval()

    def forward(self, pixels: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
        state = self.vision_tower(pixel_values=pixels, grid_thw=grid).last_hidden_state
        return self.norm(self.vision_projection(self.vision_adapter(state)))

    def round_activations(self) -> None:
        # A second run through Meta's modules isolates half precision. Keep both residual branches in float.
        def rounded(_layer, _args, result: torch.Tensor) -> torch.Tensor:
            return result.half().float()

        def round_input(_layer, args: tuple[torch.Tensor]) -> tuple[torch.Tensor]:
            return (args[0].half().float(),)

        for param in self.parameters():
            param.copy_(param.half().float())
        for name, layer in self.named_modules():
            if isinstance(layer, torch.nn.Linear):
                layer.register_forward_pre_hook(round_input)
                if not name.endswith((".attn.proj", ".mlp.fc2")):
                    layer.register_forward_hook(rounded)
            elif isinstance(layer, (torch.nn.LayerNorm, torch.nn.GELU)) or layer is self.norm:
                layer.register_forward_hook(rounded)


@torch.inference_mode()
def make(root: Path, directory: Path, cases: list[str], photos: Path) -> None:
    from transformers import MuseGlimmerImageProcessor
    from transformers.vision_utils import get_vision_window_index
    from transformers.models.muse_glimmer.modeling_muse_glimmer import get_vision_pixel_shuffle_index

    processor = MuseGlimmerImageProcessor.from_pretrained(root, local_files_only=True)
    batches = {}
    for case in cases:
        folder = directory / case
        folder.mkdir(parents=True, exist_ok=True)
        batch = processor(images=pictures(case, photos), return_tensors="pt")
        pixels, grid = batch.pixel_values, batch.image_grid_thw
        order, ends = get_vision_window_index(grid, spatial_merge_size=1, window_size=448, patch_size=14)
        assert torch.equal(pixels[:, :588], pixels[:, 588:])
        assert (grid[:, 0] == 1).all() and (grid[:, 1:] % 2 == 0).all()
        patches = pixels[order]
        assert torch.equal(patches, (patches * 255).round() / 255)
        patches.numpy().tofile(folder / "patches")
        grid_cells = grid[:, 1:] // 2
        np.savetxt(folder / "grid", grid_cells.numpy(), fmt="%d")
        order.argsort()[get_vision_pixel_shuffle_index(grid, 2)].int().numpy().tofile(folder / "shuffle")
        ends.int().numpy().tofile(folder / "windows")
        print(case, grid.tolist(), "window ends", ends.tolist(), flush=True)
        batches[folder] = pixels, grid
    encoder = Encoder(root)
    for key in ("float", "half"):
        if key == "half":
            encoder.round_activations()
        for folder, inputs in batches.items():
            cells = encoder(*inputs)
            assert torch.isfinite(cells).all() and cells.shape == (inputs[0].shape[0] // 4, 6656)
            cells.numpy().tofile(folder / key)
            print(folder.name, key, list(cells.shape), "peak", cells.abs().max().item(), flush=True)


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("job", choices=["pack", "make", "images"])
    args.add_argument("model", type=Path)
    args.add_argument("output", type=Path)
    args.add_argument("cases", nargs="*")
    args.add_argument("--probe", type=Path, help="images crate probe executable")
    args.add_argument("--photos", type=Path, help="folder with the photographs china.jpg and flower.jpg, as scikit-learn ships them")
    opt = args.parse_args()
    if opt.job == "pack":
        pack(opt.model, opt.output)
    else:
        if opt.photos is None:
            args.error("make and images require --photos DIR")
        cases = opt.cases or ["one", "mixed"]
        opt.output.mkdir(parents=True, exist_ok=True)
        first_norm(opt.model, opt.output)
        if opt.job == "images":
            assert opt.probe is not None
            for case in cases:
                images(opt.output / case, opt.photos, opt.probe)
        else:
            make(opt.model, opt.output, cases, opt.photos)
