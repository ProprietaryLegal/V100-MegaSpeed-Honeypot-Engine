# SPDX-License-Identifier: Apache-2.0
"""Independent CPU oracles. Pass the probe executable and test data directory."""

import struct
import sys
from io import BytesIO
from pathlib import Path
from subprocess import check_output

import numpy as np
from PIL import Image, ImageOps

probe, root = sys.argv[1], Path(sys.argv[2])
screen = Path("/usr/share/doc/nsight-systems/_images/nvtx-screenshot.png")


def over_white(im):
    im = ImageOps.exif_transpose(im)
    if im.mode.startswith("I;16"):
        return im.convert("RGB")
    rgba = im.convert("RGBA")
    bg = Image.new("RGB", im.size, "white")
    bg.paste(rgba, mask=rgba.getchannel("A"))
    return bg


def compare(path, im, *args):
    answer = check_output([probe, path, *map(str, args)])
    assert struct.unpack("<II", answer[:8]) == im.size, (path, im.size, answer[:8])
    actual = np.frombuffer(answer[8:], np.uint8).reshape(im.height, im.width, 3)
    diff = np.abs(actual.astype(np.int16) - np.asarray(im))
    assert diff.max() == 0, (
        path,
        args,
        diff.max(),
        np.count_nonzero(diff),
        np.unravel_index(diff.argmax(), diff.shape),
    )


def corpus():
    folder = root / "corpus"
    folder.mkdir(exist_ok=True)
    rng = np.random.default_rng(1228)
    for i in range(36):
        w, h = 1 + i * 5, 1 + (i * 41) % 139
        im = Image.fromarray(rng.integers(0, 256, (h, w, 4), dtype="uint8"))
        exif = Image.Exif()
        exif[274] = 1 + i % 8
        for mode in ["1", "L", "LA", "RGB", "RGBA", "P"]:
            options = {"compress_level": i % 10, "exif": exif}
            if mode == "P":
                options.update(bits=1 << (i % 4), transparency=0)
            im.convert(mode).save(folder / f"{i}-{mode}.png", **options)
        im.save(folder / f"{i}.gif", interlace=bool(i % 2), transparency=0)
        for mode in ["L", "RGB", "CMYK"]:
            im.convert("RGB").convert(mode).save(
                folder / f"{i}-{mode}.jpg",
                quality=89,
                subsampling=i % 3,
                progressive=bool(i % 2),
                restart_marker_blocks=i % 5,
                exif=exif,
            )
        for lossless in [True, False]:
            im.save(folder / f"{i}-{lossless}.webp", lossless=lossless, exif=exif)
    Image.open(root / "lake.jpg").crop((0, 0, 4000, 3000)).save(
        root / "photo.jpg", quality=90
    )
    Image.open(screen).convert("RGB").resize((1920, 1080)).save(root / "screen.png")
    print(len(list(folder.iterdir())), "Pillow fixtures")


def muse():
    import torch
    from transformers.models.muse_glimmer.image_processing_muse_glimmer import (
        MuseGlimmerImageProcessor,
    )
    from transformers.vision_utils import (
        get_vision_position_ids,
        get_vision_window_index,
    )

    torch.set_num_threads(1)
    processor = MuseGlimmerImageProcessor()
    sizes = [
        (512, 384),
        (448, 448),
        (1920, 1080),
        (2001, 1711),
        (123, 123),
        (56, 19),
        (1, 1),
        (973, 457),
    ]
    sizes.extend((5 + i * 59 % 511, 7 + i * 191 % 393) for i in range(192))
    original = Image.open(screen).convert("RGB")
    for i, size in enumerate(sizes):
        im = original.resize(size)
        path = root / "tower.png"
        im.save(path)
        out = processor(images=im, return_tensors="pt")
        grid = out.image_grid_thw
        _, rows, cols = grid[0].tolist()
        order, ends = get_vision_window_index(grid, 1, 448, 14)
        pos = (get_vision_position_ids(grid, 1).flip(-1) + 1)[order]
        words = [200080] + [200092] * (rows * cols // 4) + [200081]
        expected = [
            np.array([cols * 14, rows * 14]),
            ends,
            order.argsort(),
            pos,
            np.array(words),
        ]
        data = BytesIO(check_output([probe, path, "muse"]))
        for field in expected:
            field = np.asarray(field, dtype="<u4")
            assert data.read(field.nbytes) == field.tobytes(), (
                size,
                field.shape,
                field.flatten()[:5],
            )
        values = np.frombuffer(data.read(), "<f4").reshape(-1, 1176)
        target = out.pixel_values.reshape(-1, 1176)[order].numpy()
        assert np.array_equal(values, target), (
            i,
            size,
            np.abs(values - target).max(),
            np.count_nonzero(values - target),
        )
    print(len(sizes), "exact Muse tensors")


def suite():
    from subprocess import run

    paths = sorted((root / "pngsuite").rglob("*.png"))
    assert len(paths) >= 175 and sum(p.name.startswith("x") for p in paths) == 14, len(
        paths
    )
    for path in paths:
        if path.name.startswith("x"):
            assert (
                run([probe, path], capture_output=True, check=False).returncode == 1
            ), path
        else:
            compare(path, over_white(Image.open(path)))
    print(len(paths), "PngSuite cases")


def main(group):
    if group == "make":
        corpus()
    elif group == "scale":
        im = Image.open(screen).convert("RGB")
        for size in [
            (115, 713),
            (1777, 871),
            (1614, 552),
            (333, 947),
            (1877, 1024),
            (1, 1),
        ]:
            for filt in ["BILINEAR", "BICUBIC", "LANCZOS"]:
                compare(
                    screen,
                    im.resize(size, getattr(Image.Resampling, filt)),
                    filt,
                    *size,
                )
        print("18 exact resizes")
    elif group == "random":
        rng = np.random.default_rng(1228)
        for _ in range(500):
            w, h, x, y = map(int, rng.integers(1, 230, size=4))
            im = Image.fromarray(rng.integers(0, 256, (h, w, 3), dtype=np.uint8))
            path = root / "resize.png"
            im.save(path)
            for method in [
                Image.Resampling.LANCZOS,
                Image.Resampling.BILINEAR,
                Image.Resampling.BICUBIC,
            ]:
                compare(path, im.resize((x, y), method), method.name, x, y)
        print("1500 exact random resizes")
    elif group == "muse":
        muse()
    elif group == "suite":
        suite()
    else:
        paths = list((root / "corpus").glob("*." + group))
        assert len(paths) >= {"png": 216, "jpg": 108, "gif": 36, "webp": 72}[group], (
            group
        )
        if group == "jpg":
            paths.extend([root / "lake.jpg", root / "land.jpg", root / "photo.jpg"])
        if group == "png":
            paths.extend(
                [
                    screen,
                    root / "screen.png",
                    screen.parent / "3407-profile-osrt-nvtx-summary.png",
                ]
            )
        for p in sorted(paths):
            compare(p, over_white(Image.open(p)))
        print(len(paths), group, "files")


if not __debug__ or not sys.argv[3:]:
    raise ValueError("Run with assertions enabled and at least one test group")
for test in sys.argv[3:]:
    main(test)
