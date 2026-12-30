# SPDX-License-Identifier: Apache-2.0
"""Compare the replicated half word table with the original. Optionally run the two real gather doors."""
from __future__ import annotations

import argparse
import ctypes as C
import json
import struct
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from beside import Rooms
from card import Card, Kind


def weight(path: Path, name: str) -> np.ndarray:
    with path.open("rb") as f:
        magic, version, size = struct.unpack("<8sII8x", f.read(24))
        assert magic == b"HONEYPK\0" and version == 1
        head = json.loads(f.read(size))
    base = (size + 24 + (1 << 21) - 1) & -(1 << 21)
    w = next(w for w in head["tensors"] if w["name"] == name)
    assert w["layout"] == "fp16"
    return np.memmap(path, np.float16, "r", offset=base + w["offset"], shape=tuple(w["shape"]))


def check(root: Path, folder: Path, spoil: bool) -> None:
    key = "model.language_model.embed_tokens.weight"
    path = root / json.loads((root / "model.safetensors.index.json").read_text())["weight_map"][key]
    with path.open("rb") as f:
        size, = struct.unpack("<Q", f.read(8))
        spec = json.loads(f.read(size))[key]
    assert spec["dtype"] == "BF16" and spec["shape"] == [202048, 6656]
    src = np.memmap(path, np.uint16, "r", offset=8 + size + spec["data_offsets"][0], shape=tuple(spec["shape"]))
    tables = [weight(p, "embed_tokens.weight") for p in sorted(folder.glob("rank*.hpk"))]
    assert len(tables) in (2, 4)
    for table in tables:
        assert table.shape == (202240, 6656) and not table[len(src):].view(np.uint16).any()
    for i in range(0, len(src), 1024):
        expected = (src[i:i+1024].astype(np.uint32) << 16).view(np.float32).astype(np.float16)
        for table in tables:
            got = table[i:i+len(expected)].copy()
            if spoil:
                got.view(np.uint16)[-1, -1] ^= 1
            np.testing.assert_array_equal(got.view(np.uint16), expected.view(np.uint16))
    print(f"{len(tables)} ranks, {src.size} embeddings and {tables[0].size - src.size} padding values each")


def bounds() -> None:
    # All vector lanes of the main gather and all scalar lanes of the drafter.
    for width, repeats in [(832, 4), (6656, 26)]:
        indices = [turn * 256 + lane for turn in range(repeats) for lane in range(256)
                   if turn * 256 + lane < width]
        assert indices == list(range(width))
        for word in (0, 201818, 202047, 202239):
            assert 0 <= word * width + indices[0] <= word * width + indices[-1] < 202240 * width < 2**31
        for rows in (1, 16 * 8, 4096, 8192):
            assert (rows - 1) * width + indices[-1] == rows * width - 1


@contextmanager
def mapped(card: Card, table: np.ndarray) -> Iterator[C.c_void_p]:
    host, address = C.c_void_p(), C.c_void_p()
    card("cuMemHostAlloc", C.byref(host), C.c_size_t(table.nbytes), 2)
    try:
        C.memmove(host, table.ctypes.data, table.nbytes)
        card("cuMemHostGetDevicePointer_v2", C.byref(address), host, 0)
        yield address
    finally:
        card("cuMemFreeHost", host)


def device(root: Path, pack: Path, kernels: Path, questions: Path) -> None:
    config = json.loads((root / "config.json").read_text())["text_config"]
    eps = float(config["rms_norm_eps"])
    card = Card(0)
    norm, draft = Kind(card, kernels, "norm"), Kind(card, kernels, "draft")
    table = weight(pack, "embed_tokens.weight")
    first = weight(pack, "layers.0.input_layernorm.weight")
    w = weight(pack, "dflash2.layers.0.input_layernorm.weight")
    with mapped(card, table) as vocab:
        for request in questions.read_text().splitlines():
            ids = np.array(json.loads(request)["prompt"], np.int32)
            for words in (ids[:1], ids, np.array([0, 202047, 202239, -1, 202240], np.int32)):
                rows = len(words)
                with Rooms(card) as room:
                    past = room.empty(np.float16, rows, 6656)
                    hidden = room.empty(np.float16, rows, 6656)
                    norm.door("first_half", rows=rows, words=202240, eps=eps, word=room(words), table=vocab,
                              next=room(first), past=past, hidden=hidden)()
                    card.wait()
                    x = table[np.clip(words, 0, 202239)].astype(np.float64)
                    x[(words < 0) | (words >= 202240)] = 0
                    y = x / np.sqrt(np.mean(x*x, axis=1, keepdims=True) + eps)
                    np.testing.assert_allclose(past.get(), y, rtol=.00051, atol=6e-8)
                    z = past.get().astype(np.float64)
                    z = z * (1 + first.astype(np.float64)) / np.sqrt(np.mean(z*z, axis=1, keepdims=True) + eps)
                    np.testing.assert_allclose(hidden.get(), z, rtol=.00051, atol=6e-8)
                    print(rows, "rows against FP64", y.size + z.size)
            with Rooms(card) as room:
                anchors = ids[:min(16, len(ids))]
                count = len(anchors)
                residual = room.empty(np.float32, count, 8, 6656)
                hidden = room.empty(np.float16, count, 8, 6656)
                draft.door("begin_half", chats=count, block=8, anchor=room(anchors), table=vocab,
                           weight=room(w), past=residual, hidden=hidden)()
                card.wait()
                seeds = np.full((count, 8), 201818)
                seeds[:, 0] = anchors
                np.testing.assert_array_equal(residual.get(), table[seeds])
                # Each weight is rounded to BF16, then the normalized product to BF16.
                # Half a BF16 step relative to the binade floor is 1/256.
                bits = w.astype(np.float32).view(np.uint32)
                gain = ((bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff0000).view(np.float32)
                x = table[seeds].astype(np.float64)
                y = x * gain / np.sqrt(np.mean(x*x, axis=-1, keepdims=True) + 1.e-5)
                np.testing.assert_allclose(hidden.get(), y, rtol=1/256 + 2.e-6, atol=6.e-8)
                print(count, "draft anchors", y.size, "normalized values vs FP64")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("pack", type=Path)
    parser.add_argument("--spoil", action="store_true")
    parser.add_argument("--device", type=Path, nargs=2, metavar=("KERNELS", "QUESTIONS"))
    args = parser.parse_args()
    bounds()
    if args.device:
        assert not args.spoil
        device(args.original, args.pack / "rank0.hpk", *args.device)
    else:
        check(args.original, args.pack, args.spoil)
