# SPDX-License-Identifier: Apache-2.0
"""deepseek.py PROBE MAKER WORK [--spoil border|filter]: DeepSeek's preprocessing against the maker's own (image_processor.py with Pillow), byte by byte.

PROBE is the example `probe` of this crate, MAKER the folder `inference` of the published model, WORK a folder for the pictures. First the grids of every size up to 700 pixels a side and of
a hundred thousand larger ones; then the pixels of pictures of at least 300 sizes, the maker's own photos among them. --spoil changes the maker's side, and the test has to fail."""
import importlib
from io import BytesIO
import json
from pathlib import Path
import random
from subprocess import run
import sys
from types import SimpleNamespace

import numpy as np
from PIL import Image
import torch

PATCH = 14


def ours(probe: str, *arguments: object, given: bytes | None = None) -> bytes:
    return run([probe, *map(str, arguments)], input=given, stdout=-1, check=True).stdout


def grids(probe: str, maker, args) -> None:
    some = random.Random(1214)
    sizes = [(w, h) for w in range(1, 701) for h in range(1, 701)]
    sizes += [(some.randint(1, 8000), some.randint(1, 8000)) for _ in range(90_000)]
    sizes += [(some.randint(1, 32_768), some.randint(1, 60)) for _ in range(5_000)] + [(some.randint(1, 60), some.randint(1, 32_768)) for _ in range(5_000)]
    answer = np.frombuffer(ours(probe, "-", "deepseek-grids", given=np.asarray(sizes, "<u4").tobytes()), "<u4").reshape(-1, 2)
    assert len(answer) == len(sizes)
    for (w, h), got in zip(sizes, answer.tolist()):
        _, _, height, width = maker.plan_image_grid(w, h, args)
        assert got == [height // PATCH, width // PATCH], f"{w} by {h}: {got}, the maker's {height // PATCH} by {width // PATCH} patches"
    print(len(sizes), "grids are the maker's")


def pixels(probe: str, maker, args, inference: Path, work: Path) -> None:
    rng, some = np.random.default_rng(1214), random.Random(4121)
    photos = [Image.open(inference / "examples/images" / name).convert("RGB") for name in ("carrots.jpeg", "corn.jpeg")]
    sizes = [(1, 1), (2, 2), (41, 43), (544, 544), (10_000, 20), (20, 10_000), (5000, 5000), (100, 1), (1, 100), (30_000, 1), (1, 30_000), (2550, 3300), (1920, 1080)]
    sizes += [(some.randint(1, 1200), some.randint(1, 1200)) for _ in range(240)] + [(some.randint(1, 6000), some.randint(1, 6000)) for _ in range(60)]
    pictures: list[tuple[str, Image.Image | Path]] = [(name, inference / "examples/images" / name) for name in ("carrots.jpeg", "corn.jpeg")]  # the files as they are
    pictures += [(f"photo at {w} by {h}", photos[0].resize((w, h))) for w, h in ((some.randint(30, 3000), some.randint(30, 3000)) for _ in range(40))]
    for w, h in sizes:
        # large even fields with an edge, and noise in every third
        field = np.asarray(Image.fromarray(rng.integers(0, 256, (7, 5, 3), np.uint8)).resize((w, h), Image.Resampling.NEAREST))
        pictures.append((f"{w} by {h}", Image.fromarray(rng.integers(0, 256, (h, w, 3), np.uint8) if (w + h) % 3 == 0 else field)))
    steps = torch.from_numpy((np.arange(256, dtype=np.float32) / 255 - 0.5) / 0.5).to(torch.bfloat16)
    assert len(steps.unique()) == 256  # each byte has a value of its own in the BF16 that the maker's tower gets
    for name, picture in pictures:
        file = picture if isinstance(picture, Path) else work / "picture.png"
        if not isinstance(picture, Path):
            picture.save(file, compress_level=1)
        patches, lines, columns, _, _ = maker.load_image({"data": file.read_bytes()}, args)
        answer = BytesIO(ours(probe, file, "deepseek"))
        assert np.frombuffer(answer.read(8), "<u4").tolist() == [lines, columns], name
        got = np.frombuffer(answer.read(), np.uint8).reshape(-1, 3, PATCH, PATCH)
        assert torch.equal(steps[torch.from_numpy(got.copy()).long()], patches), f"{name}: pixels differ"
    print(len(pictures), "pictures have the maker's pixels")


def main() -> None:
    probe, inference, work = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    work.mkdir(parents=True, exist_ok=True)
    sys.path[:0] = [str(inference)]
    maker = importlib.import_module("image_processor")
    config = json.loads((inference / "config.json").read_text())
    args = SimpleNamespace(**{key: value for key, value in config.items() if key.startswith("vision_")})
    spoil = sys.argv[sys.argv.index("--spoil") + 1] if "--spoil" in sys.argv else None
    if spoil == "border":
        pad = maker.ImageOps.pad
        maker.ImageOps = SimpleNamespace(pad=lambda *a, **k: pad(*a, centering=(0.5, 0.45), **k))
    if spoil == "filter":
        pad = maker.ImageOps.pad
        maker.ImageOps = SimpleNamespace(pad=lambda *a, **k: pad(*a, method=Image.Resampling.BILINEAR, **k))
    grids(probe, maker, args)
    pixels(probe, maker, args, inference, work)
    if spoil:
        raise SystemExit(f"INCONCLUSIVE: nothing noticed the spoiled {spoil}")


if __name__ == "__main__":
    main()
