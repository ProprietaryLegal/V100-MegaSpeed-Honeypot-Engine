# SPDX-License-Identifier: Apache-2.0
"""Integer and FP32 reference for the small Qwen4 draft products.

Use pick for a single-rank pack, head for one quarter of lm_head.weight
including padding, or matrix for a layer or fc. Masks are one to sixteen
rows of width 2048. All arrays supplied as .npy files are FP16. Results
are .npz files with global word ids. Only the drafter uses these codes.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import numpy as np

WIDTH = 2048
LOCAL = 62080
WORDS = 248077
GROUPS = 160
PREFIX = 1024
FINAL = 16


class Screen(Enum):
    """Sign prefix, survivors of each group, survivors of the whole quarter."""
    LEAN = (768, 8, 128)
    SMALL = (PREFIX, 8, 128)
    WIDE = (PREFIX, 16, 160)


def halves(x: np.ndarray, width: int) -> None:
    if x.ndim != 2 or x.dtype != np.float16 or x.shape[1] != width or not np.isfinite(x).all():
        raise ValueError(f"expected finite FP16 rows of width {width}")


def tiles(data: np.ndarray) -> np.ndarray:
    """32 consecutive bytes from each of eight output rows side by side."""
    return data.reshape(len(data) // 8, 8, -1, 32).transpose(0, 2, 1, 3).copy()


def rows(plane: np.ndarray, ids: np.ndarray) -> np.ndarray:
    return plane[ids // 8, :, ids % 8, :].reshape(len(ids), -1)


def pack4(q: np.ndarray) -> np.ndarray:
    biased = q.astype(np.int16) + 8
    return tiles((biased[:, 0::2] | (biased[:, 1::2] << 4)).astype(np.uint8))


def unpack4(packed: np.ndarray) -> np.ndarray:
    both = np.stack((packed & 15, packed >> 4), axis=-1)
    return both.reshape(len(packed), -1).astype(np.int8) - 8


@dataclass(frozen=True)
class Head:
    sign: np.ndarray
    scale: np.ndarray
    fine: np.ndarray
    fine_scale: np.ndarray


def pack_head(weight: np.ndarray) -> Head:
    """Signs use the low bit first, nibbles the low four bits first. Scales are FP32."""
    if weight.shape != (LOCAL, WIDTH):
        raise ValueError("expected one head quarter")
    halves(weight, WIDTH)
    sign = tiles(np.packbits(weight >= 0, axis=1, bitorder="little"))
    scale = np.empty(LOCAL, np.float32)
    fine = np.empty((LOCAL // 8, WIDTH // 64, 8, 32), np.uint8)
    fine_scale = np.empty_like(scale)
    for start in range(0, LOCAL, 1024):
        w = weight[start:start + 1024].astype(np.float32)
        end = start + len(w)
        scale[start:end] = np.abs(w).mean(axis=1)
        step = np.maximum(np.sqrt(np.mean(w*w, axis=1)), np.float32(1.e-10)) * np.float32(.35)
        for _ in range(3):
            code = np.clip(np.rint(w / step[:, None]), -7, 7)
            step = np.maximum((w*code).sum(1) / np.maximum((code*code).sum(1), 1), np.float32(1.e-10))
        fine[start // 8:end // 8] = pack4(code)
        fine_scale[start:end] = step
    return Head(sign, scale, fine, fine_scale)


def best(ids: np.ndarray, scores: np.ndarray, n: int) -> np.ndarray:
    return np.lexsort((ids, -scores), axis=-1)[..., :n]


@dataclass(frozen=True)
class List16:
    first: np.ndarray
    second: np.ndarray
    ids: np.ndarray
    scores: np.ndarray


def shortlist(head: Head, masks: np.ndarray, rank: int, screen: Screen = Screen.SMALL) -> List16:
    """Screen one card. Keep integer partial sums across the two sign passes.

    Each mask has a common positive scale. Leave it out of both local rankings.
    Use the unquantized mask and FP16 head for the final product.
    """
    halves(masks, WIDTH)
    if rank not in range(4) or not 1 <= len(masks) <= 16:
        raise ValueError("need rank 0..3 and 1..16 masks")
    base = rank * LOCAL
    prefix, per_group, refine = screen.value
    live = min(LOCAL, WORDS - base)
    x = masks.astype(np.float32)
    step = np.maximum(np.abs(x).max(1), np.float32(1.e-10)) / np.float32(127)
    q = np.clip(np.rint(x / step[:, None]), -127, 127).astype(np.int32)
    partial = np.empty((len(x), LOCAL), np.int32)
    split = prefix // 256
    for start in range(0, LOCAL, 2048):
        at = np.arange(start, min(start + 2048, LOCAL))
        data = rows(head.sign[:, :split], at)
        signed = np.unpackbits(data, axis=1, bitorder="little").astype(np.int32)*2 - 1
        partial[:, at] = q[:, :prefix] @ signed.T
    scores = partial.astype(np.float32) * head.scale
    scores[:, live:] = -np.inf
    groups = scores.reshape(len(x), -1, GROUPS).transpose(0, 2, 1)
    # Stable order along the last axis gives lower ids priority within a group.
    places = np.argsort(-groups, axis=2, kind="stable")[:, :, :per_group]
    first = (places*GROUPS + np.arange(GROUPS)[None, :, None]).reshape(len(x), -1)
    second = np.empty((len(x), refine), np.int32)
    ids = np.empty((len(x), FINAL), np.int32)
    last = np.empty(ids.shape, np.float32)
    for j, keep in enumerate(first):
        data = rows(head.sign[:, split:], keep)
        signed = np.unpackbits(data, axis=1, bitorder="little").astype(np.int32)*2 - 1
        full = partial[j, keep] + signed @ q[j, prefix:]
        order = best(keep, full.astype(np.float32) * head.scale[keep], refine)
        fine = keep[order]
        second[j] = fine
        code = unpack4(rows(head.fine, fine))
        dot = code.astype(np.int32) @ q[j]
        value = dot.astype(np.float32) * head.fine_scale[fine]
        take = best(fine, value, FINAL)
        ids[j], last[j] = fine[take], value[take]
    return List16(first.astype(np.int32) + base, second + base, ids + base, last)


def fp16_scores(masks: np.ndarray, weight: np.ndarray, ids: np.ndarray) -> np.ndarray:
    """CPU check with FP32 sums in sixteen parts. Tensor-core reduction can differ at rounding boundaries."""
    if ids.ndim != 2 or len(ids) != len(masks) or np.any(ids < 0) or np.any(ids >= len(weight)):
        raise ValueError("expected valid finalists for each mask")
    halves(masks, WIDTH)
    selected = weight[ids]
    halves(selected.reshape(-1, WIDTH), WIDTH)
    products = masks[:, None].astype(np.float32) * selected.astype(np.float32)
    parts = products.reshape(*ids.shape, 16, 128).sum(axis=-1, dtype=np.float32)
    return np.add.accumulate(parts, axis=-1)[..., -1].astype(np.float16)


def launch_scores(kernels: Path, masks: np.ndarray, weight: np.ndarray, ids: np.ndarray) -> np.ndarray:
    """Use the existing eight-column product for the exact final rounding."""
    from incoai_layers import Card, Kind, Room

    card = Card(0)
    multiply = Kind(card, kernels, "multiply")
    out = np.empty(ids.shape, np.float16)
    for j, picks in enumerate(ids):
        w, x, y = (Room(card, a) for a in (weight[picks], masks[j], out[j]))
        multiply.door("half_rows", rows=1, columns=FINAL, width=WIDTH, matrix=w, input=x, output=y)()
        card.wait()
        out[j] = y.get()
        for buf in (w, x, y):
            buf.free()
    return out


def head_command(args: argparse.Namespace) -> None:
    weight = np.load(args.weight, allow_pickle=False)
    masks = np.load(args.masks, allow_pickle=False)
    head = pack_head(weight)
    found = shortlist(head, masks, args.rank, Screen[args.screen])
    ids = found.ids - args.rank * LOCAL
    if args.kernels is None:
        scores = fp16_scores(masks, weight, ids)
    else:
        scores = launch_scores(args.kernels, masks, weight, ids)
    np.savez(args.output, **vars(head), **vars(found), rescored=scores)


@dataclass(frozen=True)
class Offers:
    ids: np.ndarray
    scores: np.ndarray


def offer(head: Head, masks: np.ndarray, rank: int, group: int, count: int) -> Offers:
    """Raw masks, FP32 sums. One block offers count words from groups g and g+80.

    Group sizes 2, 3, 4 and 6 go straight to the nibble products. With 8,
    finish the signs of those eight, then take two per group to the nibbles.
    """
    halves(masks, WIDTH)
    if rank not in range(4) or not 1 <= len(masks) <= 16 or group not in (2, 3, 4, 6, 8) or count not in (2, 3):
        raise ValueError("invalid head quarter, mask count or offer shape")
    x = masks.astype(np.float32)
    base = rank * LOCAL
    split = PREFIX // 256
    partial = np.empty((len(x), LOCAL), np.float32)
    for start in range(0, LOCAL, 2048):
        at = np.arange(start, min(start + 2048, LOCAL))
        data = rows(head.sign[:, :split], at)
        signed = np.unpackbits(data, axis=1, bitorder="little").astype(np.float32)*2 - 1
        partial[:, at] = x[:, :PREFIX] @ signed.T
    scores = partial * head.scale
    scores[:, min(LOCAL, WORDS - base):] = -np.inf
    groups = scores.reshape(len(x), -1, GROUPS).transpose(0, 2, 1)
    places = np.argsort(-groups, axis=2, kind="stable")[:, :, :group]
    first = places*GROUPS + np.arange(GROUPS)[None, :, None]
    blocks = GROUPS // 2
    ids = np.empty((len(x), blocks, count), np.int32)
    values = np.empty(ids.shape, np.float32)
    for j, initial in enumerate(first):
        keep = initial.flatten()
        if group == 8:
            data = rows(head.sign[:, split:], keep)
            signed = np.unpackbits(data, axis=1, bitorder="little").astype(np.float32)*2 - 1
            full = partial[j, keep] + signed @ x[j, PREFIX:]
            score = (full * head.scale[keep]).reshape(GROUPS, group)
            keep = np.take_along_axis(initial, best(initial, score, 2), axis=1).flatten()
        code = unpack4(rows(head.fine, keep))
        fine = (code.astype(np.float32) @ x[j]) * head.fine_scale[keep]
        pair = keep.reshape(2, blocks, -1).transpose(1, 0, 2).reshape(blocks, -1)
        value = fine.reshape(2, blocks, -1).transpose(1, 0, 2).reshape(blocks, -1)
        take = best(pair, value, count)
        ids[j] = np.take_along_axis(pair, take, axis=1) + base
        values[j] = np.take_along_axis(value, take, axis=1)
    return Offers(ids, values)


def pick_command(args: argparse.Namespace) -> None:
    """One full vocabulary in a single-rank pack, split exactly as on four cards."""
    from incoai_layers import Planes

    pack = Planes(args.pack)
    if pack.cards != 1:
        raise ValueError("expected a single-rank pack")
    weight = pack.weight("lm_head")
    masks = np.load(args.masks, allow_pickle=False)
    parts = []
    if args.planes is not None:
        args.planes.mkdir(parents=True, exist_ok=True)
    for rank, w in enumerate(np.split(weight, 4)):
        head = pack_head(w)
        parts.append(offer(head, masks, rank, args.group, args.offers))
        if args.planes is not None:
            np.savez(args.planes / f"rank{rank}.npz", **vars(head))
    ids = np.stack([p.ids for p in parts], axis=1)
    scores = np.stack([p.scores for p in parts], axis=1)
    offered = ids.reshape(len(masks), -1)
    order = best(offered, scores.reshape(len(masks), -1), FINAL)
    picks = np.take_along_axis(offered, order, axis=1)
    if args.kernels is None:
        values = fp16_scores(masks, weight, picks)
    else:
        values = launch_scores(args.kernels, masks, weight, picks)
    order = best(picks, values, FINAL)
    np.savez(args.output, offers=ids, fine_scores=scores, picks=picks,
             ids=np.take_along_axis(picks, order, axis=1), scores=np.take_along_axis(values, order, axis=1))


class Format(Enum):
    """Bits, places per FP16 scale (zero means one output row), least-squares fit."""
    Q8_ROW = (8, 0, False)
    Q8_128 = (8, 128, False)
    Q4_16 = (4, 16, False)
    Q4_32 = (4, 32, False)
    Q4_128 = (4, 128, False)
    L4_16 = (4, 16, True)
    L4_32 = (4, 32, True)
    L4_128 = (4, 128, True)


@dataclass(frozen=True)
class Matrix:
    fmt: Format
    codes: np.ndarray
    scales: np.ndarray


def _round(w: np.ndarray, limit: int, fit: bool) -> tuple[np.ndarray, np.ndarray]:
    # Round the scale once to its stored precision before rounding the codes.
    peak = np.abs(w).max(1)
    step = np.maximum(peak / np.float32(limit), np.float32(2.**-24)).astype(np.float16)
    scale = step.astype(np.float32)
    code = np.clip(np.rint(w / scale[:, None]), -limit, limit)
    if fit:
        for _ in range(3):
            # Minimise squared error for these integers, then reassign the integers.
            numerator = (w*code).sum(1)
            denominator = (code*code).sum(1)
            step = np.maximum(numerator / np.maximum(denominator, 1), np.float32(2.**-24)).astype(np.float16)
            scale = step.astype(np.float32)
            code = np.clip(np.rint(w / scale[:, None]), -limit, limit)
    return code.astype(np.int8), step


def pack_matrix(weight: np.ndarray, fmt: Format) -> Matrix:
    """Quantize complete output rows. Slice columns for tensor parallelism after computing scales."""
    bits, block, fit = fmt.value
    n, width = weight.shape
    halves(weight, width)
    group = block or width
    if not n or not width or n % 8 or width % group or (width*bits) % 256:
        raise ValueError("expected complete groups, 8 outputs and 32-byte strips")
    codes = np.empty((n // 8, width*bits // 256, 8, 32), np.uint8)
    scales = np.empty((n, width // group), np.float16)
    for i in range(0, n, 256):
        w = weight[i:i + 256].astype(np.float32)
        q, s = _round(w.reshape(-1, group), (1 << (bits - 1)) - 1, fit)
        q = q.reshape(w.shape)
        codes[i // 8:(i + len(w)) // 8] = pack4(q) if bits == 4 else tiles(q.view(np.uint8))
        scales[i:i + len(w)] = s.reshape(len(w), -1)
    return Matrix(fmt, codes, scales)


def restore(plane: Matrix) -> np.ndarray:
    """One signed byte or biased nibble times one half. Round the product to half before the MMA."""
    bits, block, _ = plane.fmt.value
    width = plane.codes.shape[1]*256 // bits
    group = block or width
    weight = np.empty((len(plane.scales), width), np.float16)
    for i in range(0, len(weight), 256):
        scale = plane.scales[i:i + 256]
        data = rows(plane.codes, np.arange(i, i + len(scale)))
        q = unpack4(data) if bits == 4 else data.view(np.int8)
        w = q.reshape(-1, group).astype(np.float32) * scale.reshape(-1, 1).astype(np.float32)
        weight[i:i + len(scale)] = w.reshape(-1, width).astype(np.float16)
    return weight


def project(plane: Matrix, x: np.ndarray) -> np.ndarray:
    """FP16 operands with FP32 sums, before any output rounding."""
    weight = restore(plane)
    halves(x, weight.shape[1])
    return np.einsum("ik,jk->ij", x, weight, dtype=np.float32)


def matrix_command(args: argparse.Namespace) -> None:
    w = np.load(args.weight, allow_pickle=False)
    x = np.load(args.input, allow_pickle=False)
    packed = pack_matrix(w, Format[args.format])
    np.savez(args.output, codes=packed.codes, scales=packed.scales, scores=project(packed, x))


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(required=True)
    head = commands.add_parser("head", help="integer masks and a two-pass sign screen on one head quarter")
    head.add_argument("rank", type=int, choices=range(4))
    head.add_argument("weight", type=Path)
    head.add_argument("masks", type=Path)
    head.add_argument("output", type=Path)
    head.add_argument("--screen", choices=tuple(Screen.__members__), default="SMALL")
    head.add_argument("--kernels", type=Path, help="use the real half_rows for finalist rounding on visible device 0")
    head.set_defaults(run=head_command)
    pick = commands.add_parser("pick", help="FP16 masks, paired groups and 16 finalists over all four quarters")
    pick.add_argument("pack", type=Path, help="single-rank rank0.hpk")
    pick.add_argument("masks", type=Path)
    pick.add_argument("output", type=Path)
    pick.add_argument("--planes", type=Path, help="directory for each quarter's packed signs, nibbles and scales")
    pick.add_argument("--group", type=int, choices=(2, 3, 4, 6, 8), default=6, help="8 finishes signs and keeps 2")
    pick.add_argument("--offers", type=int, choices=(2, 3), default=2)
    pick.add_argument("--kernels", type=Path, help="use the real half_rows for finalist rounding on visible device 0")
    pick.set_defaults(run=pick_command)
    matrix = commands.add_parser("matrix", help="layer or fc product with two FP16 .npy matrices")
    matrix.add_argument("format", choices=tuple(Format.__members__))
    matrix.add_argument("weight", type=Path)
    matrix.add_argument("input", type=Path)
    matrix.add_argument("output", type=Path)
    matrix.set_defaults(run=matrix_command)
    args = cli.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
