# SPDX-License-Identifier: Apache-2.0
"""Run after doors-make and kernels/build.sh OUT compute_70: python3 -B kernels/draw/check.py OUT."""
from __future__ import annotations

import argparse
import json
import sys
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from reference import Dice, at_positions, chi_square, distribution, draw, verify, witness

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "test"))
from card import Card, Kind, Room

# Muse tokenizer IDs of the five leaders, in recorded order, first reference question.
LEADERS = [919, 3815, 1154, 563, 64797]


class Memory(ExitStack):
    def __init__(self, kind: Kind) -> None:
        super().__init__()
        self.card = kind.card

    def put(self, array: np.ndarray) -> Room:
        room = Room(self.card, array)
        self.callback(room.free)
        return room


def letter(dice: list[Dice]) -> np.ndarray:
    return np.frombuffer(b"".join(d.packed() for d in dice), "<u4").reshape(-1, 8)


def board(mem: Memory, rows: int) -> Room:
    # Whatever lay there before must not matter.
    return mem.put(np.full(768*rows + 480, 0x5a5a5a5a5a5a5a5a, np.uint64))


def split(scores: np.ndarray, parts: int) -> np.ndarray:
    rows, words = scores.shape
    columns = (words + 8*parts-1) // (8*parts) * 8
    # NaNs in padding are deliberate. They must not poison a row.
    padded = np.pad(scores, ((0, 0), (0, parts*columns - words)), constant_values=np.nan)
    return np.ascontiguousarray(padded.reshape(rows, parts, columns).transpose(1, 0, 2))


def check_tiles(best: np.ndarray, scores: np.ndarray, columns: int) -> None:
    for part, rows in enumerate(best):
        for r, tiles in enumerate(rows):
            for i, tile in enumerate(tiles):
                start = part*columns + i*4096
                end = min(start + 4096, (part+1)*columns)
                data = scores[r, start:end]
                if np.isnan(data).any() or np.isposinf(data).any():
                    assert np.max(tile) == 2**64-1
                    continue
                order = np.flatnonzero(np.isfinite(data))
                want = order[np.argsort(-data[order], kind="stable")[:64]]
                listed = tile[tile != 0]
                ids = ((~listed) & 0xffffffff).astype(np.int64)
                np.testing.assert_array_equal(np.sort(ids), np.sort(start + want), err_msg="tiles")
                # Compare each key by decoding it, including negative zero.
                rank = (listed >> 32).astype(np.int32)
                raw = np.where(rank >= 32768, rank - 32768, 65536 - rank)
                np.testing.assert_array_equal(raw.astype(np.uint16).view(np.float16), scores[r, ids])


def check_logs(result: np.ndarray, requests: np.ndarray, scores: np.ndarray, dice: list[Dice],
               drawn: np.ndarray) -> None:
    for line, (r, n, full) in zip(result, requests):
        ids, logs = distribution(scores[r], dice[r], bool(full))
        want = np.full(21, -1, dtype=np.int32)
        values = np.full(21, -np.inf)
        if drawn[r] >= 0:
            size = min(len(ids), int(n))
            want[0], want[1:1+size] = drawn[r], ids[:size]
            values[0], values[1:1+size] = logs[ids == drawn[r]][0], logs[:size]
        np.testing.assert_array_equal(line[:, 0].view(np.int32), want, err_msg="logprobs")
        np.testing.assert_allclose(line[:, 1].view(np.float32), values, rtol=2e-7, atol=1e-7, err_msg="logprobs")


def compare(kind: Kind, scores: np.ndarray, dice: list[Dice], parts: int, *,
            logs: bool = True, tiles: bool = True, options: bool = True) -> None:
    rows, words = scores.shape
    assert len(dice) == rows
    data = split(scores, parts)
    columns = data.shape[2]
    expected = np.array([draw(row, d) for row, d in zip(scores, dice)])
    with Memory(kind) as mem:
        source = mem.put(data)
        chosen = mem.put(np.full(rows, -6, np.int32))
        params = dict(rows=rows, columns=columns, words=words, parts=parts, dice=mem.put(letter(dice)), drawn=chosen)
        kind.door("pick", **params, scores=source, board=board(mem, rows))()
        kind.card.wait()
        np.testing.assert_array_equal(chosen.get(), expected, err_msg=f"pick {rows}x{words}/{parts}")
        if tiles:
            count = (columns+4095)//4096
            best = mem.put(np.zeros((parts, rows, count, 64), np.uint64))
            for part in range(parts):
                kind.door("tiles", rows=rows, columns=columns, words=words, first=part*columns,
                          scores=source.at + part*rows*columns*2, best=best.at + part*rows*count*512)()
            kind.card.wait()
            check_tiles(best.get(), scores, columns)
            chosen.put(np.full(rows, -5, np.int32))
            kind.door("choose", **params, best=best)()
            kind.card.wait()
            np.testing.assert_array_equal(chosen.get(), expected, err_msg=f"choose {rows}x{words}/{parts}")
        if logs and options:
            requests = np.array([(i, (20, 0, 3)[i % 3], i % 2) for i in range(rows)], np.uint32)
            reply = mem.put(np.full((rows, 21, 2), 0x12345678, np.uint32))
            kind.door("logprobs", **params, scores=source, count=len(requests), requests=mem.put(requests), logs=reply)()
            kind.card.wait()
            check_logs(reply.get(), requests, scores, dice, expected)
        np.testing.assert_array_equal(source.get(), data)


def shapes(kind: Kind) -> None:
    # Move the first witness between neighbours of varying score and setting.
    real = witness()
    typical = Dice()
    expected = draw(real[0], typical)
    with Memory(kind) as mem:
        for rows in range(1, 161):
            at = rows//2
            data = real[(np.arange(rows) + rows) % 3]
            data[at] = real[0]
            dice = [Dice(k=0, place=i, seed=rows) for i in range(rows)]
            dice[at] = typical
            result = mem.put(np.full(rows, -3, np.int32))
            kind.door("pick", rows=rows, words=5, columns=5, parts=1, dice=mem.put(letter(dice)),
                      scores=mem.put(data), drawn=result, board=board(mem, rows))()
            kind.card.wait()
            assert result.get()[at] == expected, rows
    print("1..160 rows, changed neighbours and positions")


def controls(kind: Kind) -> None:
    # Check the real words before and after adjustment, then carry them
    # through a grammar and both probability conventions in the same queue.
    rows, words = 5, 202048
    raw = np.full((rows, words), -np.inf, np.float16)
    raw[:, LEADERS] = witness()[0]
    raw[2, -1] = np.nan
    raw[3, [-1, 63, 64, 50512, 101024, 151536]] = 2.
    changes = [(0, 563, -1., 1.25, 0.), (0, 919, 3., 2., .75),
               (0, 3815, .25, 1., -.5), (3, 101024, 2., 1.5, 1.5),
               (3, 202047, -1., 2., -.25)]
    edits = np.zeros((len(changes), 5), np.uint32)
    adjusted = raw.copy()
    for i, (r, j, bias, rep, debit) in enumerate(changes):
        edits[i, :2] = r, j
        edits[i, 2:] = np.array([bias, rep, debit], np.float32).view(np.uint32)
        v = float(raw[r, j]) + bias
        adjusted[r, j] = (v / rep if v > 0 else v * rep) - debit
    which = np.array([0, 2, 3, 4], np.uint32)
    bits = np.zeros((len(which), words), np.uint8)
    bits[0, [919, 1154, 3815]] = 1
    bits[1, 919] = 1
    bits[2, [63, 64, 50512, 101024, 202047]] = 1
    # Last row has an empty mask, row 2 a forbidden NaN. Both must fail.
    masked = adjusted.copy()
    for i, r in enumerate(which):
        masked[r, (bits[i] == 0) & np.isfinite(masked[r])] = -np.inf
    allowed = np.packbits(bits, bitorder="little", axis=1)
    assert allowed.shape[1] == 25256
    dice = [Dice(k=2), Dice(0.), Dice(), Dice(.9, .8, .05, 0), Dice()]
    wanted = np.array([draw(row, d) for row, d in zip(masked, dice)])
    for parts in (1, 2, 4):
        with Memory(kind) as mem:
            data = split(raw, parts)
            columns = data.shape[2]
            scores = mem.put(data)
            change, mask, selected = mem.put(edits), mem.put(allowed), mem.put(which)
            common = dict(rows=rows, columns=columns, words=words)
            shards = [dict(**common, first=j*columns, scores=scores.at + j*rows*columns*2) for j in range(parts)]
            for shard in shards:
                kind.door("adjust", **shard, count=len(edits), changes=change)()
            kind.card.wait()
            np.testing.assert_array_equal(scores.get(), split(adjusted, parts), err_msg="adjust")
            for shard in shards:
                kind.door("mask", **shard, count=len(which), which=selected, allowed=mask)()
            chosen = mem.put(np.full(rows, -2, np.int32))
            params = dict(**common, parts=parts, scores=scores, dice=mem.put(letter(dice)), drawn=chosen)
            kind.door("pick", **params, board=board(mem, rows))()
            requests = np.array([[0, 20, 0], [1, 20, 1], [3, 2, 0]], np.uint32)
            reply = mem.put(np.zeros((len(requests), 21, 2), np.uint32))
            kind.door("logprobs", **params, count=len(requests), requests=mem.put(requests), logs=reply)()
            kind.card.wait()
            np.testing.assert_array_equal(scores.get(), split(masked, parts), err_msg="mask")
            np.testing.assert_array_equal(chosen.get(), wanted, err_msg="pick")
            check_logs(reply.get(), requests, masked, dice, wanted)
    print("Sparse penalties, 25256-byte mask, requested rows and log probabilities")


def boundary(kind: Kind) -> None:
    # Each tail term is below half an FP32 ulp at 1. Adding them one at a
    # time to the leading mass would erase the entire tail. The two limits
    # below must retain either just the leader or every allowed tied word.
    row = np.full((1, 202048), -18., np.float16)
    row[0, 0] = 0.
    for k in (0, 64):
        count = k or row.size
        p = np.float32(1 / (1 + (count - 1) * np.exp(-18.)))
        for toward, wanted in ((0., 1), (1., count)):
            d = Dice(k=k, p=float(np.nextafter(p, np.float32(toward))))
            assert len(distribution(row[0], d)[0]) == wanted
            # The list of reported leaders exposes the cut even if ID 0 wins both races.
            compare(kind, row, [d], 4, tiles=bool(k))
    print("FP32 neighbours of the nucleus boundary with 64 and 202048 candidates")


def statistics(kind: Kind) -> None:
    rows, trials = 160, 500_000
    # Use the real global IDs in the Philox counter. The record gives five
    # scores, so the expected chances are conditional on these five words.
    muse = np.full(202048, -np.inf, np.float16)
    muse[LEADERS] = witness()[0]
    small = np.array([0., -.5, -2.], np.float16)
    for door, data, d in (("pick", small, Dice(p=1., k=3)), ("choose", muse, Dice())):
        ids, logs = distribution(data, d)
        assert ids.tolist() == ([0, 1, 2] if door == "pick" else LEADERS)
        with Memory(kind) as mem:
            batch = np.tile(data, (rows, 1))
            source = mem.put(batch)
            if door == "choose":
                best = mem.put(np.zeros((rows, (len(data)+4095)//4096, 64), np.uint64))
                kind.door("tiles", rows=rows, columns=len(data), words=len(data), first=0,
                          scores=source, best=best)()
                inputs = dict(best=best)
            else:
                inputs = dict(scores=source, board=board(mem, rows))
            params = np.tile(letter([d]), (trials, 1))
            params[:, 6] = np.arange(trials)
            packed = mem.put(params)
            out = mem.put(np.full(trials, -1, np.int32))
            assert trials % rows == 0
            for start in range(0, trials, rows):
                kind.door(door, **inputs, rows=rows, columns=len(data), words=len(data), parts=1,
                          dice=packed.at + start*32, drawn=out.at + start*4)()
            kind.card.wait()
            results = out.get()
            assert np.all((results >= 0) & (results < len(data)))
            positions = np.arange(trials, dtype=np.uint64)[:, None]
            np.testing.assert_array_equal(results, at_positions(ids, logs, d.seed, positions))
            print(door, end=" ")
            chi_square(np.bincount(results, minlength=len(data))[ids], np.exp(logs))


def cases(kind: Kind, options: bool, quick: bool) -> None:
    real = witness()
    if options:
        controls(kind)
    compare(kind, real, [Dice(place=pos) for pos in (70, 182, 1939)], 1, options=options)
    ties = np.array([[1, 1, -0., 0., 1, 1, 1], [-np.inf, 2, 1, 0, 2, 1, -2],
                     [0., -0., -1., -2., -3., -4., -5.], [1., -np.inf, -np.inf, -np.inf, -np.inf, -np.inf, -np.inf],
                     [np.nan, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, -np.nan],
                     [-np.inf]*7, [0, 1, 2, 3, 4, np.inf, 5]], np.float16)
    compare(kind, ties, [Dice(k=3, p=.2), Dice(minimum=1), Dice(temperature=0)] + [Dice()]*5, 1, options=options)
    rng = np.random.default_rng(1228)
    settings = [Dice(), Dice(0.), Dice(.7, .5, .1, 12), Dice(2., 1., 1., 64),
                Dice(k=1), Dice(.03, 1., 0., 2), Dice(1., .95, 0., 64, 2**64-1, 2**56+9), Dice(k=7)]
    width = 16391 if quick else 202048
    scores = rng.normal(size=(8, width)).astype(np.float16)
    scores[0, ::503] = 4
    scores[1, [0, width-1]] = 7
    scores[2, width//2 - 2:width//2+3] = 5
    scores[3, :] = 0.
    scores[4, -1] = -np.nan
    for parts in (1, 2, 4):
        compare(kind, scores, settings, parts, options=options)
        wide = [Dice(k=0), Dice(k=65), Dice(.7, .6, .05, 0), Dice(k=width//2),
                Dice(k=2**32-1), Dice(k=0, p=1.), Dice(2., .95, .01, 333), Dice(k=0, minimum=1.)]
        compare(kind, scores, wide, parts, tiles=False, options=options)
    print("FP64 words, exact tile sets, 1/2/4 parts, greedy, filters, ties, padding, faults")
    if quick:
        return
    if options:
        boundary(kind)
    shapes(kind)
    compare(kind, np.tile(scores, (20, 1)), settings*20, 4, logs=False)
    end = rng.normal(size=(2, 524288)).astype(np.float16)
    end[0, -1] = 10.
    end[1] = -np.inf
    end[1, -1] = -65504.
    compare(kind, end, [Dice(), Dice()], 4, options=options)
    compare(kind, end, [Dice(k=0, p=1.), Dice(k=0)], 1, tiles=False, options=options)
    print("160 x 202048, 524288-word limit")
    statistics(kind)


def broken(card: Card, folder: Path) -> None:
    """Load separately built altered libraries listed in broken.json. The generator is not included."""
    faults = json.loads((folder / "broken.json").read_text())
    assert {name.split("_")[0] for name in faults} == {"tiles", "choose", "pick", "adjust", "mask", "logprobs"}
    for name, fault in faults.items():
        door = name.split("_")[0]
        assert fault["where"] == "card"
        library = Path(fault["library"])
        link = library.with_name("libhoneypot_draw.so")
        if not link.exists():
            link.symlink_to(library.name)
        assert link.samefile(library)
        kind = Kind(card, link.parent, "draw")
        try:
            cases(kind, door not in {"pick", "tiles", "choose"}, quick=True)
        except AssertionError as mismatch:
            if door not in str(mismatch):
                raise
            print(f"Caught {name}: {fault['what']}")
        else:
            raise AssertionError(f"missed spoiled {name}")


def probe(kind: Kind) -> None:
    """Small enough for instruction-level CUDA checkers on a shared card."""
    data = np.resize(witness(), (3, 4104))
    with Memory(kind) as mem:
        scores = mem.put(data)
        change = np.array([0, 0, 0, 0x40000000, 0x3f000000], np.uint32)
        common = dict(rows=3, words=4104, columns=4104, first=0, scores=scores, count=1)
        kind.door("adjust", **common, changes=mem.put(change))()
        bits = np.full(65, 0x5555555555555555, np.uint64)
        kind.door("mask", **common, which=mem.put(np.array([1], np.uint32)), allowed=mem.put(bits))()
        kind.card.wait()
        data[0, 0] = -.5
        data[1, 1::2] = -np.inf
        np.testing.assert_array_equal(scores.get(), data)
    compare(kind, data, [Dice(k=3), Dice(), Dice(0.)], 1)
    compare(kind, data, [Dice(k=0), Dice(k=1000), Dice(k=0, p=1.)], 2, tiles=False)
    print("Checked six doors with ties, partial tiles, split rows and 20 leaders")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--draw-only", action="store_true")
    parser.add_argument("--broken", action="store_true", help="supply altered libraries and broken.json (generator not included)")
    parser.add_argument("--probe", action="store_true", help="small input for Compute Sanitizer")
    args = parser.parse_args()
    verify()
    device = Card(0)
    print(device.name)
    if args.broken:
        broken(device, args.folder)
    elif args.probe:
        probe(Kind(device, args.folder, "draw"))
    else:
        cases(Kind(device, args.folder, "draw"), not args.draw_only, args.quick)
