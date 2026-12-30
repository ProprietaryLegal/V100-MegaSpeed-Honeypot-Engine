# SPDX-License-Identifier: Apache-2.0
"""Check calibrated V-12 projections with real FP32 rows and a NumPy decoder.

ink_test.py CAPTURES [LIBRARY_DIR]
CAPTURES holds L{00,17,47}r0.dense and golden-near/chat/L{00,17,47}.w00038.safetensors.
Without a library, prove the judges and check the recorded input shapes on CPU.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "test"))
from card import Card, Kind, Room


def field(path: Path, name: str, kind: str) -> np.ndarray:
    with path.open("rb") as f:
        size = int.from_bytes(f.read(8), "little")
        entry = json.loads(f.read(size))[name]
    if entry["dtype"] != kind:
        raise ValueError(f"{path} {name}: expected {kind}")
    start, end = entry["data_offsets"]
    data = np.memmap(path, {"U8": "u1", "F32": "<f4"}[kind],
                     mode="r", offset=8 + size + start, shape=tuple(entry["shape"]))
    assert data.nbytes == end - start
    return data


def decode(raw: np.ndarray, role: str) -> tuple[np.ndarray, np.ndarray]:
    # Published file layout. Decode every group of 32 neighbours, then
    # reorder whole strips of 16 output rows into plain CPU matrices.
    bits, k, lengths, per_block, crew = {
        "global": (8, 4608, [3276, 264, 264], 3, 8),
        "local": (8, 4608, [3276, 256, 256], 3, 8),
        "out": (9, 1536, [4608], 4, 6),
    }[role]
    strips = [(n + 15) // 16 for n in lengths]
    blocks = (sum(strips) + per_block - 1) // per_block
    turns = k // 64 // crew
    units = blocks * turns * per_block * crew
    end = units * bits * 128
    w = raw[:end].reshape(units, bits * 128).view("<u2")
    # Two vectors of four words per lane, and a final single word at nine bits.
    lo = w[:, :512].reshape(units, 2, 32, 4, 2).transpose(0, 2, 1, 3, 4).reshape(units, 32, 8, 2)
    codes = np.empty((units, 32, 16, 2), np.int16)
    if bits == 8:
        codes[:, :, ::2] = lo & 255
        codes[:, :, 1::2] = lo >> 8
    else:
        words = np.concatenate([lo, w[:, 512:].reshape(units, 32, 1, 2)], axis=2)
        codes[:, :, :9] = words & 511
        for i in range(6):
            codes[:, :, i + 9] = (words[:, :, i] >> 9) | ((words[:, :, 7 + i // 3] >> (9 + 2 * (i % 3))) & 3) << 7
        codes[:, :, 15] = (words[:, :, 6] >> 9) | (words[:, :, 7] >> 15) << 7 | (words[:, :, 8] >> 15) << 8
    codes -= 1 << (bits - 1)
    power = raw[-sum(strips) * 64:].view("<f4")
    packed = raw[end:-power.nbytes].reshape(blocks, per_block, crew, -1, 32, 4)
    factor = packed.transpose(0, 3, 5, 1, 2, 4).reshape(blocks, -1, per_block, crew, 32)[:, :turns]
    f = factor.reshape(units, 32, 1).astype(np.int32)
    scale = np.ldexp(1.0 + (f & 31) / 32.0, (f >> 5) - 7)
    value = (codes.reshape(units, 32, 32) * scale).astype(np.float16)
    value = value.reshape(blocks, turns, per_block, crew, 32, 32)
    lane = np.arange(32)
    row = (lane // 4 % 2) * 8 + lane % 4 + (lane // 16) * 4
    order = np.argsort(row * 2 + lane // 8 % 2)
    plain = value.transpose(0, 2, 4, 1, 3, 5)[:, :, order].reshape(-1, 16, 2, turns, crew, 32)
    plain = plain.transpose(0, 1, 3, 4, 2, 5).reshape(-1, k)
    n = sum((s + 1) // 2 for s in strips) * 32
    weights, powers = np.zeros((n, k), np.float16), np.zeros(n, np.float32)
    i = j = 0
    for length, count in zip(lengths, strips):
        assert np.all(power[i:i + length] > 0)
        assert not np.any(power[i + length:i + 16 * count])
        assert not np.any(plain[i + length:i + 16 * count])
        weights[j:j + length] = plain[i:i + length]
        powers[j:j + length] = power[i:i + length]
        i += count * 16
        j += ((count + 1) // 2) * 32
    return weights, powers


def reading(weights: np.ndarray, powers: np.ndarray) -> np.ndarray:
    lane = np.arange(32)
    row = (lane // 4 % 4) * 8 + lane % 4 + (lane // 16) * 4
    by_lane = weights.reshape(-1, 32, weights.shape[1] // 32, 4, 8)[:, row]
    tiles = by_lane.transpose(0, 2, 3, 1, 4).ravel().view(np.uint8)
    return np.concatenate([tiles, powers.view(np.uint8)])


def multiply(weights: np.ndarray, powers: np.ndarray, inputs: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    # V-12 decode/kernels/inkling2_dense/check.py, truth() and judge().
    # FP32 terms have five half steps per block of 32 plus 16 plain operations.
    y = np.zeros((8, 3872), np.float64)
    magnitude = np.zeros_like(y)
    for x, at, length in zip(inputs, [0, 3296, 3584], [3276, 264, 264]):
        target = slice(at, at + length)
        w = weights[target].astype(np.float64) * powers[target, None]
        y[:, target] = x.astype(np.float64) @ w.T
        magnitude[:, target] = np.abs(x.astype(np.float64)) @ np.abs(w).T
    half_step = np.exp2(np.floor(np.log2(np.maximum(np.abs(y), 2.**-14))) - 11)
    limit = (5 * (4608 // 32) + 16) * 2.**-24 * magnitude + 1.0001 * half_step
    return y, limit


def check(actual: np.ndarray, y: np.ndarray, limit: np.ndarray, live: int) -> None:
    for start, length in [(0, 3276), (3296, 264), (3584, 264)]:
        selected = np.s_[:live, start:start + length]
        error = np.abs(actual[selected].astype(np.float64) - y[selected])
        bad = ~(error <= limit[selected])
        if bad.any():
            i, j = np.argwhere(bad)[0]
            raise ValueError(f"wide: {bad.sum()} wrong, first {i},{j+start}: {actual[i,j+start]} vs {y[i,j+start]}")
        end = start + ((length + 15) // 16) * 16
        assert not np.any(actual[:live, start+length:end])
        assert np.isnan(actual[:live, end:start+((length+31)//32)*32]).all()
    assert np.isnan(actual[live:]).all()


def test(folder: Path, layer: int, role: str, card: Card | None, lib: Kind | None) -> None:
    tag = f"L{layer:02}"
    raw = field(folder / f"{tag}r0.dense", "out.9" if role == "out" else "wide.8", "U8")
    weights, powers = decode(raw, role)
    expected = reading(weights, powers)
    assert np.count_nonzero(expected) and np.isfinite(weights).all()
    print(tag, role, len(raw), "packed,", expected.size, "opened bytes,", np.count_nonzero(weights), "nonzero")
    if lib:
        header = np.zeros(16, np.int32)
        head = Room(card, header)
        source = Room(card, raw)
        poison = np.full_like(expected, 0x55)
        dest = Room(card, poison)
        for live in [0, 1, None]:
            header[3] = 0 if live is None else live
            head.put(header)
            dest.put(poison)
            lib.door("ink_open_" + role, head=None if live is None else head, matrix=source, opened=dest)()
            card.wait()
            got = dest.get()
            target = poison if live == 0 else expected
            bad = np.flatnonzero(got != target)
            if bad.size:
                raise ValueError(f"{tag} {role} {live}: {bad.size} wrong bytes, first {bad[0]}")
        dest.free()
    if role == "global":
        capture = folder / f"{tag}.w00038.safetensors"
        for first in [0, 8]:
            xs = [field(capture, name, "F32")[first:first+8].astype(np.float16) for name in ["x_q", "x_k", "x_v"]]
            y, limit = multiply(weights, powers, xs)
            assert np.isfinite(y).all() and np.count_nonzero(y) > 0
            print(tag, first, "FP64 nonzero", np.count_nonzero(y))
            spoiled = y.astype(np.float16)
            spoiled[:, :3276] *= -1
            try:
                check(spoiled, y, limit, 8)
            except ValueError as err:
                print("caught", err)
            else:
                raise AssertionError("sign fault missed")
            if lib:
                inp = [Room(card, x) for x in xs]
                poison = np.full(y.shape, np.nan, np.float16)
                out = Room(card, poison)
                launch = lib.door("ink_wide", head=head, matrix=source, xq=inp[0], xk=inp[1], xv=inp[2], wide=out)
                for live in range(8, -1, -1):
                    header[3] = live
                    head.put(header)
                    out.put(poison)
                    for room, x in zip(inp, xs):
                        changed = x.copy()
                        changed[live:] = np.nan
                        room.put(changed)
                    launch()
                    card.wait()
                    got = out.get()
                    check(got, y, limit, live)
                    if live == 8:
                        full = got.copy()
                    np.testing.assert_array_equal(got[:live].view(np.uint16), full[:live].view(np.uint16))
                for _ in range(20):
                    header[3] = 8
                    head.put(header)
                    for room, x in zip(inp, xs):
                        room.put(x)
                    out.put(poison)
                    launch()
                    card.wait()
                    np.testing.assert_array_equal(out.get().view(np.uint16), full.view(np.uint16))
                for room in [out, *inp]:
                    room.free()
    if lib:
        np.testing.assert_array_equal(source.get(), raw)
        head.free()
        source.free()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("captures", type=Path)
    parser.add_argument("library", type=Path, nargs="?")
    args = parser.parse_args()
    device = Card(0) if args.library else None
    library = Kind(device, args.library, "multiply") if device else None
    for index, case in [(0, "local"), (17, "global"), (47, "global"), (47, "out")]:
        test(args.captures, index, case, device, library)
    print("PASS", "device" if device else "host judges only")
