# SPDX-License-Identifier: Apache-2.0
"""Use the reference CUDA M8 pair on the normalized rows of a real mixer."""
import argparse
import ctypes as C
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "pack/tests"))
from qwen4_panels import Card, Image, Room, compare
from card import Kind
from older import Older


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("capture", type=Path)
    parser.add_argument("library", type=Path, help="folder with the older build's library")
    parser.add_argument("test", type=Path)
    args = parser.parse_args()
    image = Image(args.image, False)
    card = Card(0)
    state = Kind(card, args.test, "state")
    ref = Older(args.library)
    raw = np.fromfile(args.capture / "state_mix.wide.in", np.float32).reshape(8, 4, 2048)
    result = np.fromfile(args.capture / "state_inject.result.in", np.float16).reshape(8, 2048)
    gains = np.fromfile(args.capture / "state_inject.gains.in", np.float32).reshape(8, 4)
    for add in (False, True):
        for inject in (True, False):
            key = "layers.1.attn_hyper_connection." if inject else "hyper_connection_mixer."
            down = Room(card, image.data(key + "down.m8"))
            up = Room(card, image.data(key + "up.m8"))
            norm = Room(card, image.data(key + "hc_norm.weight").view(np.float16))
            expected = None
            for rows in (8, 1, 2, 3, 4, 5, 6, 7, 9, 63, 64, 65, 256, 257, 1024):
                index = (np.arange(rows) + rows) % 8
                x = Room(card, raw[index])
                y = Room(card, np.full((rows, 2048), np.nan, np.float16))
                z = Room(card, gains[index])
                r = Room(card, result[index])
                scratch = Room(card, np.full(rows * 8448, np.nan, np.float32))
                run = state.door("add_m8" if add else "m8", rows=rows, inject=int(inject),
                                 wide=x, norm=norm, down=down, up=up, hidden=y, gains=z,
                                 scratch=scratch, **({"result": r} if add else {}))
                run()
                card.wait()
                got, write, wide = y.get(), z.get(), x.get()
                want = raw[index].astype(np.float64)
                if add:
                    want += gains[index, :, None] * result[index, None, :].astype(np.float64)
                np.testing.assert_array_equal(wide, want.astype(np.float32))
                unit = want / np.sqrt(np.mean(want ** 2, axis=2, keepdims=True) + 1e-6)
                unit *= 1 + norm.get().reshape(4, 2048).astype(np.float64)
                normalized = scratch.get().view(np.float16)[:rows * 8192].reshape(unit.shape)
                np.testing.assert_allclose(normalized, unit, rtol=0.00051, atol=4e-8)
                if expected is None:
                    a = Room(card, np.full((8, 256), np.nan, np.float16))
                    b = Room(card, np.full((8, 4), np.nan, np.float16))
                    out = Room(card, np.full_like(got, np.nan))
                    ptr = C.c_void_p
                    rc = ref.fn("hc_down_silu_inj_m8_packed")(ptr(scratch.at), ptr(down.at), ptr(a.at),
                                                              ptr(b.at), 8, int(inject), None)
                    if rc:
                        raise ValueError(f"reference down {rc}")
                    rc = ref.fn("hc_up_mix_m8_packed")(ptr(a.at), ptr(up.at), ptr(scratch.at), ptr(out.at), 8, None)
                    if rc:
                        raise ValueError(f"reference up {rc}")
                    card("cuCtxSynchronize")
                    expected = out.get()
                    logits = b.get().astype(np.float64)
                    gain = 2 / (1 + np.exp(-logits / 4)) if inject else np.zeros((8, 4))
                    for room in (a, b, out):
                        room.free()
                compare(key, got.view(np.uint8).reshape(-1), expected[index])
                np.testing.assert_allclose(write, gain[index], rtol=2e-6, atol=1e-7)
                for room in (x, y, z, r, scratch):
                    room.free()
            for room in (down, up, norm):
                room.free()
            print("matched", key, "add", add, flush=True)


if __name__ == "__main__":
    main()
