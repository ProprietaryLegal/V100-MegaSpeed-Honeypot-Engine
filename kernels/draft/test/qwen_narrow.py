# SPDX-License-Identifier: Apache-2.0
"""qwen_narrow.py OLD_LIBS NEW_LIBS STATES PACKS [--planes DIR]
qwen_narrow.py --prepare PACKS DIR

Play the four ranks with the FP16 launch on the restored L4_16 weights.
Give the settled sums to the packed launch. Check every bit it would send
in every half layer, as well as every bit of the final rows on each rank.
--prepare does the CPU work once for several builds of the same launch.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import numpy as np

import qwen_block as block
from incoai_narrow import Format, Matrix, pack_matrix, restore, rows, unpack4

STRIP = np.dtype([("codes", "<u4", (32, 4)), ("scale", "<f2", (32, 2))])
GATE = ("mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")
UP = ("attention_conv.kernel_projection", "mlp_conv.kernel_projection",
      "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj")


def strips(m: Matrix) -> np.ndarray:
    """One 640-byte record per eight outputs and 128 inputs, in warp order."""
    height, groups = m.scales.shape
    shape = height // 8, groups // 8
    result = np.empty(shape, STRIP)
    lane = np.arange(32)
    r, g = (lane & 3) + 4 * (lane >> 4), (lane >> 2) & 3
    q = unpack4(rows(m.codes, np.arange(height))) + 8
    tiles = q.reshape(shape[0], 8, shape[1], 4, 4, 8).transpose(0, 2, 1, 4, 3, 5)
    digits = tiles[:, :, r, g][..., [0, 2, 4, 6, 1, 3, 5, 7]]
    result["codes"] = np.bitwise_or.reduce(digits.astype(np.uint32) << (4 * np.arange(8, dtype=np.uint32)), axis=-1)
    scales = m.scales.reshape(shape[0], 8, shape[1], 8).transpose(0, 2, 1, 3)
    group = (g // 2 + 4 * (g % 2))[:, None] + [0, 2]
    result["scale"] = scales[:, :, r[:, None], group]
    return result.view(np.uint8).reshape(-1)


def planes(w: block.Drafter, rank: int, source: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The output and down matrices already have this rank's columns in Drafter.plane."""
    tensors = w.packs[rank].tensors
    start = tensors["dflash2.layers.0.input_layernorm.weight"]["offset"]
    halves, packed = source.copy(), source.copy()

    def place(layer: int, name: str) -> slice:
        t = tensors[f"dflash2.layers.{layer}.{name}.weight"]
        at = t["offset"] - start
        return slice(at, at + t["bytes"])

    for layer in range(block.LAYERS):
        for target, names in (("mlp.gate_proj", GATE), ("mlp.up_proj", UP)):
            out = packed[place(layer, target)]
            for name in names:
                at = place(layer, name)
                width = {"self_attn.o_proj": 512, "mlp.down_proj": 1536}.get(name, block.HIDDEN)
                matrix = pack_matrix(source[at].view(block.HALF).reshape(-1, width), Format.L4_16)
                halves[at] = restore(matrix).view(np.uint8).reshape(-1)
                data = strips(matrix)
                out[:len(data)] = data
                out = out[len(data):]
    return halves, packed


def prepare(packs: Path, folder: Path) -> None:
    w = block.Drafter.read(packs)
    folder.mkdir()
    for rank in range(block.CARDS):
        source = w.plane(rank)
        halves, packed = planes(w, rank, source)
        np.savez(folder / f"rank{rank}.npz", source=sha256(source).hexdigest(), halves=halves, packed=packed)
        print(f"rank {rank} prepared", flush=True)


def read(w: block.Drafter, rank: int, folder: Path | None) -> tuple[np.ndarray, np.ndarray]:
    source = w.plane(rank)
    if folder is None:
        return planes(w, rank, source)
    with np.load(folder / f"rank{rank}.npz") as saved:
        if saved["source"].item() != sha256(source).hexdigest():
            raise ValueError(f"rank {rank} prepared for a different pack")
        halves, packed = saved["halves"], saved["packed"]
        if any(a.shape != source.shape or a.dtype != source.dtype for a in (halves, packed)):
            raise ValueError(f"rank {rank} has a malformed plane")
        return halves, packed


def compare(name: str, got: np.ndarray, want: np.ndarray) -> None:
    if got.shape != want.shape or got.dtype != block.HALF or want.dtype != block.HALF:
        raise AssertionError(f"{name} wrong shape or type")
    a, b = got.view(np.uint16), want.view(np.uint16)
    bad = a != b
    if bad.any():
        at = tuple(int(i) for i in np.unravel_index(bad.argmax(), bad.shape))
        raise AssertionError(f"{name} {bad.sum()} of {bad.size} halves differ, first at {at}, "
                             f"packed 0x{a[at]:04x}, FP16 0x{b[at]:04x}")


def check(old: Path, new: Path, states: Path, packs: Path, folder: Path | None) -> None:
    with np.load(states) as s:
        mask = s["mask"]
        chats = [block.Chat(int(e), int(n), row, 0, k[:, :e], v[:, :e])
                 for e, n, row, k, v in zip(s["ends"], s["words"], s["rows"], s["keys"], s["values"], strict=True)]
    if len(chats) != 8 or not np.isfinite(mask).all() or not mask.any():
        raise ValueError("expected eight recorded chats and a nonzero finite mask row")
    w = block.Drafter.read(packs)
    card = block.Card(0)
    print(card.name, old, new, flush=True)
    table = np.full((block.WORDS, block.HIDDEN), np.nan, block.HALF)
    table[block.MASK] = mask
    for chat in chats:
        table[chat.word] = chat.row
    embed = block.Room(card, table)
    before, after = (block.Kind(card, libs, "draft") for libs in (old, new))
    reference, candidate = [], []
    for rank in range(block.CARDS):
        halves, packed = read(w, rank, folder)
        reference.append(block.Rank(card, before, rank, halves, embed, 9))
        candidate.append(block.Rank(card, after, rank, packed, embed, 9))

    words = nonzero = sent = cases = 0

    def play(some: list[block.Chat], size: int, slots: list[int], extras: list[int | None], repeats: int = 1) -> np.ndarray:
        nonlocal words, nonzero, sent, cases
        label = f"{len(some)}x{size} behind {[c.end for c in some]}"
        want, said = block.settled(reference, some, size, slots, extras)
        if not np.isfinite(want).all() or not want.any():
            raise AssertionError(f"{label} invalid FP16 reference")
        sheets = block.deal(candidate, some, slots, extras)
        guessed = [int(e is not None) for e in extras]
        for _ in range(repeats):
            for r in candidate:
                told, got = r.go(slots, guessed, size, said, 6 + cases)
                compare(f"{label} rank {r.rank} sums", told[:, :len(got)], said[:, r.rank, :len(got)])
                compare(f"{label} rank {r.rank} rows", got, want)
                words += got.size
                nonzero += np.count_nonzero(got)
                sent += told[:, :len(got)].size
            cases += 1
        for r in candidate:
            if not block.same(r.sheets.get(), sheets):
                raise AssertionError(f"{label} rank {r.rank} wrote the sheets")
        return want

    known = [play([chat], 8, [i], [i - 1 if i else None]) for i, chat in enumerate(chats)]
    print("eight chats agree on every rank", flush=True)
    for size in range(2, 9):
        for count in range(1, block.MOST // size + 1):
            ids = [(cases + 5 * i) % 8 for i in range(count)]
            slots = [(cases + 7 * i) % 9 for i in range(count)]
            extras = [(cases + 3 * i) % 8 if i % 3 else None for i in range(count)]
            got = play([chats[i] for i in ids], size, slots, extras, 20 if (count, size) == (2, 8) else 1)
            compare(f"{count}x{size} in company", got, np.concatenate([known[i][:size] for i in ids]))
    print("all group sizes and twenty repeated launches agree", flush=True)
    for i, end in enumerate((1, 2, 2047, 2048, 2049, 2055, 2056, 2057, 4103, 100_003, 1_000_000)):
        chat = chats[4 + i % 4].longer(end)
        play([chat], 8, [i % 9], [min(i % 8, end)])
        if end in (2047, 2049, 4103):
            play([block.edged(chat)], 8, [8], [None])
    play([replace(chats[5], word=-1, row=np.zeros_like(mask))], 8, [8], [0])
    print(f"PASS {cases} blocks, {words} output halves ({nonzero} nonzero), {sent} halves sent, all bits equal")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare", nargs=2, type=Path, metavar=("PACKS", "DIR"))
    mode.add_argument("--planes", type=Path, metavar="DIR")
    parser.add_argument("paths", nargs="*", type=Path)
    args = parser.parse_args()
    if args.prepare and not args.paths:
        prepare(*args.prepare)
    elif not args.prepare and len(args.paths) == 4:
        check(*args.paths, args.planes)
    else:
        parser.error("supply OLD_LIBS NEW_LIBS STATES PACKS or --prepare PACKS DIR")
