# SPDX-License-Identifier: Apache-2.0
"""Every door of a round beside the reference's programs for the same work, on the same rows.

  beside.py NEW PRESENT [--card N] [--only multiply,few,tall,attention,rounds,prompt,norm,head] [--times] [--quick]

NEW holds libhoneypot_<kind>.so (kernels/build.sh), PRESENT the older build's library with libcudart, libcublas and libcublasLt. The bytes must be
equal, bit for bit. The matrices add in an order of their own: `multiply` and `tall` ask that every number is the exact one rounded once, near
the present one and with no larger error, `few` that a row has the same bytes whoever stands beside it. Nothing may be written beside the
memory a door is given; a launch must come back while its queue waits. --times adds how long both take, by turns; only on a V100 does that say
something. On another card NEW is built for compute_70, so that the driver finishes both the same way.
Ends with 0 if every case held, 1 if one did not. A case whose expected bytes say nothing (all equal, or not finite) is a failure too."""
from __future__ import annotations

import argparse
import statistics
import sys
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from card import Card, Gate, Kind, Room
from present import Gemm, Paged, Present, QkNorm, Rms, Sandwich, Softcap

HALF, WORD = np.float16, np.int32
WIDTH, HEADS, KV_HEADS, HEAD, MIDDLE = 6656, 32, 2, 128, 19968  # Muse Glimmer 1.5 30B
VOCABULARY = 202048
NORM_EPS, POST_EPS = 1e-5, 1e-8
SCORE_SCALE = 3.87 / np.sqrt(128)
CAP = 20.0


@dataclass
class Bench:
    card: Card
    present: Present
    folder: Path
    times: bool
    quick: bool
    held: int = 0
    failed: list[str] = field(default_factory=list)
    errors: dict[str, tuple[float, float, float]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.gate = Gate(self.card)
        assert not self.gate.lets(self.card.wait, seconds=0.2), "the gate does not hold the queue"

    def launch(self, door: Callable[[], None]) -> None:
        """A launch of ours, and the wait for its end. It must come back while its queue waits, also a program's first one."""
        if not self.gate.lets(door):
            self.failed.append("a launch waited for the card")
            print("FAIL  a launch waited for the card", flush=True)

    def kind(self, name: str) -> Kind:
        return Kind(self.card, self.folder, name)

    def judge(self, case: str, what: str) -> None:
        """`what` is wrong; nothing, if the case holds."""
        if what:
            self.failed.append(case)
            print(f"FAIL  {case}: {what}", flush=True)
        else:
            self.held += 1

    def equal(self, case: str, new: np.ndarray, expected: np.ndarray, says_something: bool = True) -> None:
        """`says_something`: whether equal or infinite numbers all over would mean that the case tests nothing."""
        if not new.size or new.shape != expected.shape or new.dtype != expected.dtype:
            return self.judge(case, f"nothing to compare: {new.dtype}{new.shape} and {expected.dtype}{expected.shape}")
        wrong = new.view(np.uint8).reshape(-1) != expected.view(np.uint8).reshape(-1)
        what = ""
        if wrong.any():
            a, b = new.astype(np.float64).reshape(-1), expected.astype(np.float64).reshape(-1)
            other = a != b
            with np.errstate(invalid="ignore"):
                far = np.nanmax(np.abs(a - b)) if other.any() else 0.0
            what = f"{int(other.sum())} of {a.size} numbers differ, by up to {far:.3g}; first at {np.unravel_index(int(np.argmax(other)), new.shape)}"
        elif says_something:
            numbers = expected.astype(np.float64)
            if not np.isfinite(numbers).all() or (numbers.size > 1 and numbers.min() == numbers.max()):
                what = "the expected bytes say nothing"
        self.judge(case, what)

    def near(self, case: str, new: np.ndarray, present: np.ndarray, where: tuple, exact: np.ndarray, room: np.ndarray | float,
             usual: np.ndarray | float = 1.0, work_out: Callable[..., np.ndarray] | None = None) -> None:
        """For programs that add in another order than the present ones. `exact` is worked out in FP64 for the numbers at `where`. There every
        number is the exact one, rounded once to a half, give or take `room`; and the error is no larger than the reference's, or than that of
        the exact numbers rounded once. Everywhere, seen from the reference's number, nothing is missing.
        `usual`: how large numbers are at each place, against each other. Where some are very large by chance, they must not hide what is wrong with
        the others: `work_out` gives the exact numbers at some places, and it is asked for those that are far from the present ones for their row."""
        if not new.size or new.shape != present.shape or not exact.size or not np.isfinite(exact).all():
            return self.judge(case, "nothing to compare")
        a, b = new.astype(np.float64), present.astype(np.float64)
        if not np.isfinite(b).all() or not b.any():
            return self.judge(case, "the expected numbers say nothing")
        if not np.isfinite(a).all():
            return self.judge(case, f"{int((~np.isfinite(a)).sum())} of {a.size} are no numbers")

        def step(x: np.ndarray) -> np.ndarray:
            return np.spacing(np.minimum(np.abs(x), 65472).astype(HALF)).astype(np.float64)  # behind the largest half comes no other

        size = np.sqrt(np.mean(b**2))
        wrong_new, wrong_present = np.abs(a[where] - exact), np.abs(b[where] - exact)
        rounded_once = np.abs(exact.astype(HALF).astype(np.float64) - exact)
        rms_new, rms_present, rms_least = (np.sqrt(np.mean(wrong**2)) for wrong in (wrong_new, wrong_present, rounded_once))
        gap, steps = np.abs(a - b), 4 * step(b)
        far = gap > 0.02 * np.sqrt(np.mean((b / usual) ** 2)) * usual + steps
        if work_out and not far.any():
            row = np.minimum(size, np.median(np.abs(b), axis=-1, keepdims=True))
            places = np.nonzero(gap > 0.02 * row + steps)
            if places[0].size:
                there = work_out(*places)
                far[places] = np.abs(a[places] - there) > 0.5 * step(there) + room * np.broadcast_to(row / size, a.shape)[places]
        what = ""
        if far.any():
            what = f"{int(far.sum())} of {a.size} numbers are far from the present ones; first at {np.unravel_index(int(np.argmax(far)), a.shape)}"
        elif (more := wrong_new > 0.5 * step(exact) + room).any():
            what = f"{int(more.sum())} of {exact.size} numbers are not the exact one rounded to a half"
        elif rms_new > 1.05 * max(rms_present, rms_least):  # put to another scale, a present number has another step
            what = f"its error is {rms_new:.4g}, the present one {rms_present:.4g}, rounded once {rms_least:.4g}"
        self.errors[case] = (rms_new / size, rms_present / size, float((new != present.astype(HALF)).mean()))
        self.judge(case, what)

    def tell_errors(self) -> None:
        for case, (new, present, differ) in self.errors.items():
            print(f"error {case}: {new:.3e} of the numbers' size, present {present:.3e}; {differ:.2%} are not the same half")
        self.errors.clear()

    def clock(self, case: str, old: Callable[[], None], new: Callable[[], None], launches: int = 40, laps: int = 7, both_ours: bool = False) -> None:
        if not self.times:
            return
        laps_old, laps_new, old_queue = [], [], None if both_ours else self.present.driver_queue
        old(), new()
        self.card.wait(self.present.driver_queue), self.card.wait()
        for lap in range(laps):
            turns = [(old, laps_old, old_queue), (new, laps_new, None)]
            for work, into, queue in turns if lap % 2 == 0 else reversed(turns):
                into.append(self.card.microseconds(work, launches, queue))
        spread = max(laps_old) - min(laps_old)
        faster = all(o - n > spread for o, n in zip(laps_old, laps_new))
        slower = all(n - o > spread for o, n in zip(laps_old, laps_new))
        verdict = "faster" if faster else "SLOWER" if slower else "no difference shown"
        print(f"time  {case}: old {statistics.median(laps_old):.2f} us (spread {spread:.2f}), new {statistics.median(laps_new):.2f} us: {verdict}", flush=True)


def halves(seed: int, *shape: int, scale: float = 1.0) -> np.ndarray:
    return (np.random.default_rng(seed).standard_normal(shape, np.float32) * scale).astype(HALF)


def matrix(seed: int, columns: int, width: int) -> tuple[np.ndarray, np.ndarray]:
    """Codes and scales of a matrix: all sixteen codes; scales of both signs of exponent, none that is no number."""
    random = np.random.default_rng(seed)
    return random.integers(0, 256, (columns, width // 2), np.uint8), random.integers(0x10, 0x68, (columns, width // 16), np.uint8)


MIX = (0x9E3779B1, 0x85EBCA77, 0xC2B2AE3D, 0x27D4EB2F, 0x165667B1, 0xD6E8FEB9, 0xA0761D65, 0xE7037ED1)


def told(seed: int, columns: int, width: int, low: int = 0x10, high: int = 0x68) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A matrix whose scales, `low` up to `high`, can be told from its codes, and its bases (docs/formats.md, "Bases")."""
    random = np.random.default_rng(seed)
    codes = random.integers(0, 256, (columns, width // 2), np.uint8)
    words = codes.view(np.uint32).reshape(columns // 32, width // 64, 4, 32, 2)  # of four groups, each lane's two
    mix = (words * np.array(MIX, np.uint32).reshape(4, 1, 2)).sum((2, 4), np.uint32)
    bases = random.integers(low, high - 15, (columns // 32, 32), np.uint8)
    scales = np.stack([mix >> 28 - 4 * group & 15 for group in range(4)], 2) + bases[:, None, None]
    return codes, scales.astype(np.uint8).reshape(columns, width // 16), bases.reshape(columns)


class Rooms:
    """Memory of one case, given back at its end."""

    def __init__(self, card: Card) -> None:
        self.card, self.all = card, []

    def __enter__(self) -> Rooms:
        return self

    def __exit__(self, *_: object) -> None:
        for room in self.all:
            room.free()

    def __call__(self, content: np.ndarray) -> Room:
        self.all.append(Room(self.card, content))
        return self.all[-1]

    def empty(self, kind: type, *shape: int) -> Room:
        return self(np.full(np.prod(shape) * np.dtype(kind).itemsize, 0xA5, np.uint8).view(kind).reshape(shape))


def run(bench: Bench, old: Callable[[], None], new: Callable[[], None]) -> None:
    old()
    bench.card.wait(bench.present.driver_queue)
    bench.launch(new)


def unpacked(codes: np.ndarray, scales: np.ndarray, columns: np.ndarray) -> np.ndarray:
    """Some columns of a matrix in panels as numbers, [column][width], from the description of the format (docs/formats.md)."""
    width = codes.shape[1] * 2
    groups = width // 16
    out = np.empty((len(columns), width))
    level = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6])
    level = np.concatenate([level, -level])
    all_codes, all_scales = codes.reshape(-1, groups, 32, 8), scales.reshape(-1, groups, 32)
    place = np.array([0, 2, 4, 6, 1, 3, 5, 7])
    for i, column in enumerate(columns):
        inside = column % 32
        lane = (inside >> 3) * 4 + (inside & 3) + (16 if inside & 4 else 0)
        code, scale = all_codes[column // 32, :, lane], all_scales[column // 32, :, lane].astype(int)
        nibbles = np.stack([code & 15, code >> 4], axis=-1).reshape(groups, 2, 8)
        values = np.empty((groups, 2, 8))
        values[:, :, place] = level[nibbles]
        exponent, rest = scale >> 3 & 15, scale & 7
        of_scale = np.where(exponent == 0, rest * 2.0**-9, (1 + rest / 8) * 2.0 ** (exponent - 7.0))
        out[i] = (values.reshape(groups, 16) * of_scale[:, None]).reshape(-1)
    return out


@dataclass
class Shape:
    """A matrix, or several beside each other in one multiply."""

    name: str
    width: int
    outputs: list[int]
    silu: bool
    pieces: int  # of the width, in the multiplies of a round

    @property
    def columns(self) -> int:
        return sum(self.outputs) * (2 if self.silu else 1)

    @property
    def scale(self) -> tuple[float, ...]:
        return (6e-4, 9e-4) if self.silu else (1e-3, 2e-3, 5e-3, 7e-4)

    def fields(self, codes: Room, scales: Room, source: int, to: list[int]) -> tuple[str, dict[str, object]]:
        """The door, without what stands before its name, and what all doors of matrices are told but the rows."""
        fields: dict[str, object] = dict(width=self.width, columns=self.outputs[0], codes=codes, scales=scales, input=source)
        if self.silu:
            return "silu", fields | dict(scale=self.scale, output=to[0])
        if len(self.outputs) == 4:
            return "split", fields | dict(scale=self.scale, kv_columns=self.outputs[2], q=to[0], gate=to[1], k=to[2], v=to[3])
        return "plain", fields | dict(scale=self.scale[0], output=to[0])


SHAPES = [Shape("o", 4096, [WIDTH], False, 6), Shape("down", MIDDLE, [WIDTH], False, 6),
          Shape("a narrow one", 1152, [1376], False, 5),  # an odd number of panels, and pieces of unequal length
          Shape("q, gate, k, v", WIDTH, [HEADS * HEAD] * 2 + [KV_HEADS * HEAD] * 2, False, 4), Shape("gate and up", WIDTH, [MIDDLE], True, 1)]


class Pieces:
    """Where the pieces of the width meet in a multiply of a round, for up to so many rows."""

    def __init__(self, room: Rooms, shape: Shape, rows: int, pieces: int) -> None:
        pairs, eights = (shape.columns + 63) // 64, (rows + 7) // 8
        self.met = room(np.zeros(pairs * eights, np.uint32))
        self.fields = dict(parts=pieces, sums=room.empty(np.float32, pairs * 64 * pieces * eights * 8), met=self.met)


def near_present(b: Bench, prefix: str, many: list[int]) -> None:
    """Another order of the sum than the reference's, so near and not equal."""
    kind = b.kind("multiply")
    for shape in SHAPES:
        width, parts, silu, columns, globals_ = shape.width, shape.outputs, shape.silu, shape.columns, shape.scale
        codes, scales = matrix(columns + width, columns, width)
        random = np.random.default_rng(columns)
        some = np.sort(random.choice(sum(parts), 64, replace=False))
        weights = unpacked(codes, scales, some)
        ups = unpacked(codes, scales, some + sum(parts)) if silu else weights
        # The reference has one scale for all: its numbers times this are what they would be with ours.
        by = np.concatenate([np.full(c, g / globals_[0], np.float32) for c, g in zip(parts, globals_[1:] if silu else globals_)])
        with Rooms(b.card) as room:
            w, s, space = room(codes), room(scales), room.empty(np.uint8, 256 << 20)
            for rows in many:
                numbers = halves(rows, rows, width)
                x, old = room(numbers), room.empty(HALF, rows, sum(parts))
                places = [room.empty(HALF, rows, c) for c in parts]
                door, fields = shape.fields(w, s, x.at, [place.at for place in places])
                pieces = None if prefix else Pieces(room, shape, rows, shape.pieces)
                go_new = kind.door(prefix + door, rows=rows, **fields, **(pieces.fields if pieces else {}))
                go_old = b.present.with_form("gemm_nvfp4", Gemm, b.present.session, input=x, weight_codes=w, weight_scales=s,
                                             global_scale_host=globals_[0], output=old, workspace=space, workspace_bytes=space.bytes, m=rows, n=columns,
                                             k=width, layout=2, fuse_silu_mul=silu)
                run(b, go_old, go_new)
                product = numbers.astype(np.float64) @ weights.T * globals_[0]
                product = (product / (1 + np.exp(-product)) * (numbers.astype(np.float64) @ ups.T * globals_[0]) if silu else product) * by[some]
                got = np.concatenate([place.get() for place in places], axis=1)
                expected = old.get() * by
                # Up to 2^-23 of the sum is cut off at each of width / 4 additions: the V100 does not round there.
                room_for_sums = width // 4 * 2.0**-23 * np.sqrt(np.mean(expected.astype(np.float64)**2))

                def work_out(row: np.ndarray, column: np.ndarray) -> np.ndarray:
                    there = np.empty(row.size)
                    for i in range(0, row.size, 64):
                        x64, c = numbers[row[i : i + 64]].astype(np.float64), column[i : i + 64]
                        first = np.sum(x64 * unpacked(codes, scales, c), axis=1) * globals_[0]
                        if silu:
                            first = first / (1 + np.exp(-first)) * np.sum(x64 * unpacked(codes, scales, c + sum(parts)), axis=1) * globals_[0]
                        there[i : i + 64] = first * by[c]
                    return there

                case = f"multiply, {shape.name}, {rows} rows of a {'prompt' if prefix else 'round'}"
                b.near(case, got, expected, np.s_[:, some], product, room_for_sums, work_out=work_out)
                if pieces:
                    b.judge(f"{case}, met", "it is not zero again" if pieces.met.get().any() else "")
                space.get()
                b.clock(case, go_old, go_new, launches=5)
    b.tell_errors()


def multiply(b: Bench) -> None:
    near_present(b, "", [1, 5, 8, 9, 23, 70] if b.quick else [*range(1, 10), 15, 16, 17, 24, 31, 32, 33, 40, 48, 56, 63, 64, 65, 80, 100, 129, 512])


def tall(b: Bench) -> None:
    near_present(b, "tall_", [9, 130, 600, 2048] if b.quick else [*range(1, 17), 64, 127, 128, 129, 300, 512, 513, 1000, 2048, 4096])


def few(b: Bench) -> None:
    """A row has the same bytes alone, among eight and among many; and with one piece those of the multiplies for prompts."""
    kind = b.kind("multiply")
    many = (9, 16, 31, 40, 70) if b.quick else (2, 7, 9, 12, *range(15, 18), 24, 25, 31, 32, 33, 40, 48, 49, 56, 63, 64, 65, 72, 80, 81, 129, 257)
    for shape in SHAPES:
        codes, scales = matrix(shape.columns + shape.width, shape.columns, shape.width)
        most, width = max(many), shape.width
        with Rooms(b.card) as room:
            w, s, x = room(codes), room(scales), room(halves(1, most, width))
            old, new, high = ([room.empty(HALF, most, c) for c in shape.outputs] for _ in range(3))
            for number in dict.fromkeys((shape.pieces, 8, 4, 1)):
                pieces = Pieces(room, shape, most, number)

                def door(top: int, end: int, to: list[Room], prefix: str = "") -> Callable[[], None]:
                    name, fields = shape.fields(w, s, x.at + 2 * top * width, [part.at + 2 * top * c for part, c in zip(to, shape.outputs)])
                    return kind.door(prefix + name, rows=end - top, **fields, **({} if prefix else pieces.fields))

                for top in range(0, most, 8):
                    door(top, min(top + 8, most), old)()
                b.card.wait()
                alone = [part.get() for part in old]
                case = f"multiply, {shape.name} in {number} pieces"
                for top in (0, 6, most - 1):
                    b.launch(door(top, top + 1, new))
                    for i, part in enumerate(new):
                        b.equal(f"{case}, row {top} by itself, output {i}", part.get()[top], alone[i][top])
                for rows in many:
                    b.launch(door(0, rows, new))
                    for i, part in enumerate(new):
                        b.equal(f"{case}, {rows} rows, output {i}", part.get()[:rows], alone[i][:rows])
                b.judge(f"{case}, met", "it is not zero again" if pieces.met.get().any() else "")
                if number == 1:
                    b.launch(door(0, most, high, "tall_"))
                    for i, part in enumerate(high):
                        b.equal(f"{case} and as a prompt, output {i}", part.get(), alone[i])


def angles(reach: int) -> np.ndarray:
    turn = np.outer(np.arange(reach), 500000.0 ** (-np.arange(HEAD // 2) / (HEAD // 2)))
    return np.concatenate([np.cos(turn), np.sin(turn)], axis=1).astype(np.float32)


def families(rows: int) -> Iterator[tuple[str, np.ndarray]]:
    yield "a chain", np.array([(2 << r) - 1 + (r << 8) for r in range(rows)], WORD)
    if rows > 2:
        # Row 0 is the root; each other row hangs on one of those before it.
        random, parents = np.random.default_rng(rows), [-1]
        parents += [int(random.integers(0, r)) for r in range(1, rows)]
        seen, depth = [1], [0]
        for r in range(1, rows):
            seen.append(seen[parents[r]] | 1 << r)
            depth.append(depth[parents[r]] + 1)
        yield "a tree", np.array([s + (d << 8) for s, d in zip(seen, depth)], WORD)


def attention(b: Bench) -> None:
    kind = b.kind("attention")
    assert b.present.has_round
    shapes = [(8, 1), (16, 1), (32, 2)]
    for window in (True, False):
        lengths = [0, 1, 23, 24, 25, 100, 1000, 2039, 2040, 2041, 2047, 2048, 2049, 2080, 3000, 5113] + ([] if window else [6000, 20011])
        for heads, kv_heads in shapes:
            deepest = max(lengths) + 8
            pages = deepest // 16 + 1
            # A window layer keeps the last 2,048 rows and those of a round: its table comes round again.
            kept = (2048 + 16) // 16 + 1 if window else pages
            table = np.arange(pages, dtype=WORD) % kept if window else np.random.default_rng(heads).permutation(pages).astype(WORD)
            with Rooms(b.card) as room:
                # Rows of length 1, as the norm leaves them, so that no key drowns the others.
                key = np.random.default_rng(7).standard_normal((kept * 16, kv_heads, HEAD), np.float32)
                key /= np.sqrt((key**2).mean(-1, keepdims=True))
                old_k, new_k = room(key.astype(HALF)), room(key.astype(HALF))
                value = halves(8, kept * 16, kv_heads, HEAD)
                old_v, new_v = room(value), room(value)
                turn, places_of = room(angles(deepest)), room(table)
                ones = room(np.ones(HEAD, HALF))
                for rows in (1, 3, 8) if b.quick else range(1, 9):
                    q, k = halves(rows, rows, heads, HEAD, scale=3), halves(rows + 10, rows, kv_heads, HEAD, scale=3)
                    v, gate = halves(rows + 20, rows, kv_heads, HEAD), halves(rows + 30, rows, heads, HEAD, scale=2)
                    old_q, new_q, new_key, new_value, gates = room(q), room(q), room(k), room(v), room(gate)
                    old_out, new_out = room.empty(HALF, rows, heads, HEAD), room.empty(HALF, rows, heads, HEAD)
                    old_room, new_room = room.empty(np.float32, rows, 166400), room.empty(np.float32, rows, 85760)
                    length_at, positions_at, places_at, family_at = (room.empty(WORD, n) for n in (1, rows, rows, rows))
                    for before in lengths:
                        for how, family in families(rows):
                            positions = before + (family >> 8)
                            slots = np.arange(before, before + rows)
                            places = table[slots // 16] * 16 + slots % 16
                            if rows > 1:
                                places[rows // 2] = -1  # one that is not kept
                            length_at.put(np.array([before + rows], WORD))
                            positions_at.put(positions.astype(WORD))
                            places_at.put(places.astype(WORD))
                            family_at.put(family)
                            old_q.put(q), new_q.put(q)
                            old_k.put(key.astype(HALF)), new_k.put(key.astype(HALF)), old_v.put(value), new_v.put(value)
                            norm = QkNorm(q=old_q.at, k=new_key.at, v=new_value.at, q_norm_w=ones.at, k_norm_w=ones.at, cos_sin_cache=turn.at,
                                          positions=positions_at.at, slot_mapping=places_at.at, k_cache=old_k.at, v_cache=old_v.at, num_tokens=rows,
                                          num_q_heads=heads, num_kv_heads=kv_heads, head_dim=HEAD, rotary_dim=HEAD if window else 0, block_size=16,
                                          rms_eps=NORM_EPS, neox_style=True)
                            paged = Paged(q=old_q.at, k_cache=old_k.at, v_cache=old_v.at, block_table=places_of.at, seq_lens=length_at.at,
                                          output=old_out.at, workspace=old_room.at, workspace_bytes=old_room.bytes, num_seqs=1, num_tokens=rows,
                                          max_q_len=rows, max_kv_len=before + rows, max_blocks_per_seq=pages, num_q_heads=heads,
                                          num_kv_heads=kv_heads, head_dim=HEAD, block_size=16, sliding_window=2048 if window else 0,
                                          softmax_scale=SCORE_SCALE, is_causal=True)
                            go_old = b.present.round(norm, paged, gates, family_at)
                            fields = dict(rows=rows, heads=heads, kv_heads=kv_heads, slots=kept * 16, pages=pages, eps=NORM_EPS, scale=SCORE_SCALE,
                                          length=length_at, places=places_at, table=places_of, family=family_at, gate=gates, k=new_key, v=new_value,
                                          q=new_q, keys=new_k, values=new_v, sums=new_room, output=new_out)
                            if window:
                                fields |= dict(reach=deepest, positions=positions_at, angles=turn)
                            go_new = kind.door("round_window" if window else "round_all", **fields)
                            run(b, go_old, go_new)
                            case = f"attention_round_{'window' if window else 'all'}, {heads} heads, {rows} rows after {before}, {how}"
                            b.equal(case, new_out.get(), old_out.get())
                            b.equal(case + ", keys", new_k.get(), old_k.get())
                            b.equal(case + ", values", new_v.get(), old_v.get())
                            b.equal(case + ", queries", new_q.get(), old_q.get())
                            if heads == 32 and how == "a chain" and before in (1000, 5113, 20011):
                                b.clock(case, go_old, go_new)
                    new_room.get()


def rounds(b: Bench) -> None:
    """Rounds of several chats beside our own rounds of one: the same bytes. (Those are set beside the reference's in `attention`.)"""
    kind, random = b.kind("attention"), np.random.default_rng(1)
    many = [[1], [8], [3, 8, 1, 5], [1] * 64, [8] * 8]
    if not b.quick:
        many = [[r] for r in range(1, 9)] + [[1, 1], [2, 1, 7], [3, 8, 1, 5], [1] * 64, [8] * 8, [5] * 12]
    # Chats that differ; or one chat, whose rows stand behind each other as if several rounds of 8 came one after the other.
    cases = [(rows, False) for rows in many] + [([8, 1], True), ([8, 8, 8, 5], True), ([8] * 8, True)]
    cases += [([0, 3, 0, 8], False), ([1, 0], False)]  # entries without rows
    for window in (True, False):
        for heads, kv_heads in ((8, 1), (16, 1), (32, 2)):
            for rows, one_chat in cases:
                total, chats = sum(rows), len(rows)
                starts = np.cumsum([0] + rows)
                before = 2000 + starts[:-1] if one_chat else random.choice([0, 1, 31, 500, 2041, 2047, 2048, 3000, 5113], chats)
                length = before + rows
                pages = int(length.max()) // 16 + 1
                kept = (2048 + total) // 16 + 2 if window else pages
                pool = random.permutation(kept * (1 if one_chat else chats)).reshape(-1, kept).astype(WORD)
                table = np.stack([pool[0 if one_chat else c][np.arange(pages) % kept] for c in range(chats)])
                # The chats have their lines in another order than their rows, and there are lines of chats that are not in the round.
                whose = random.permutation(chats + 2)[:chats].astype(WORD)
                lines = np.full((chats + 2, pages), -1, WORD)
                lines[whose] = table
                slots = pool.size * 16
                family, positions, places = [], [], []
                for c, count in enumerate(rows):
                    if not count:
                        continue
                    trees = [family for _, family in families(count)]
                    family.append(trees[c % len(trees)])
                    positions.append(before[c] + (family[-1] >> 8))
                    at = np.arange(before[c], length[c])
                    places.append(table[c][at // 16] * 16 + at % 16)
                    if count > 3:
                        places[-1][2] = -1
                family, positions, places = (np.concatenate(x).astype(WORD) for x in (family, positions, places))
                with Rooms(b.card) as room:
                    keys, values = halves(1, slots, kv_heads, HEAD), halves(2, slots, kv_heads, HEAD)
                    q, k, v = halves(3, total, heads, HEAD, scale=3), halves(4, total, kv_heads, HEAD, scale=3), halves(5, total, kv_heads, HEAD)
                    gate = halves(6, total, heads, HEAD, scale=2)
                    k_at, v_at, gate_at, turn = room(k), room(v), room(gate), room(angles(int(length.max())))
                    old = dict(q=room(q), keys=room(keys), values=room(values), output=room.empty(HALF, total, heads, HEAD))
                    new = dict(q=room(q), keys=room(keys), values=room(values), output=room.empty(HALF, total, heads, HEAD))
                    sums, table_at, length_at = room.empty(np.float32, total, 85760), room(lines), room(length.astype(WORD))
                    family_at, positions_at, places_at = room(family), room(positions), room(places)
                    starts_at, whose_at = room(starts.astype(WORD)), room(whose)
                    name, same = "window" if window else "all", dict(heads=heads, kv_heads=kv_heads, slots=slots, pages=pages, eps=NORM_EPS, scale=SCORE_SCALE)
                    if window:
                        same |= dict(reach=int(length.max()), angles=turn)

                    def one(c: int) -> Callable[[], None]:
                        top, wide, narrow = int(starts[c]), heads * HEAD * 2, kv_heads * HEAD * 2
                        fields = dict(same, rows=rows[c], length=length_at.at + 4 * c, places=places_at.at + 4 * top,
                                      table=table_at.at + 4 * int(whose[c]) * pages, family=family_at.at + 4 * top, gate=gate_at.at + top * wide,
                                      k=k_at.at + top * narrow, v=v_at.at + top * narrow, q=old["q"].at + top * wide, keys=old["keys"],
                                      values=old["values"], sums=sums, output=old["output"].at + top * wide)
                        if window:
                            fields["positions"] = positions_at.at + 4 * top
                        return kind.door(f"round_{name}", **fields)

                    singles = [one(c) for c in range(chats) if rows[c]]
                    fields = dict(same, rows=total, chats=chats, tables=chats + 2, starts=starts_at, length=length_at, whose=whose_at,
                                  places=places_at, table=table_at, family=family_at, gate=gate_at, k=k_at, v=v_at, sums=sums, **new)
                    if window:
                        fields["positions"] = positions_at
                    together = kind.door(f"rounds_{name}", **fields)

                    def go_old() -> None:
                        for single in singles:
                            single()

                    go_old()
                    b.card.wait()
                    b.launch(together)
                    of = rows if chats < 9 else f"{rows[0]} rows, {chats} times"
                    case = f"attention_rounds_{name}, {heads} heads, {'one chat' if one_chat else 'chats'} of {of}"
                    for what in new:
                        b.equal(f"{case}, {what}", new[what].get(), old[what].get())
                    sums.get()
                    if heads == 32:
                        b.clock(f"{case}; old: one round a chat", go_old, together, launches=10, both_ours=True)


def look_exactly(q: np.ndarray, keys: np.ndarray, values: np.ndarray, sees: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Attention of some queries [n][128], each with its row of `sees` [n][keys], in FP64; and how far a sum may be off because every weight is
    rounded to a half: 2^-11 of itself, or 2^-25 of the largest one."""
    scores = np.where(sees, q.astype(np.float64) @ keys.astype(np.float64).T * SCORE_SCALE, -np.inf)
    weights = np.exp(scores - scores.max(axis=1, keepdims=True))
    total = weights.sum(axis=1, keepdims=True)
    values = values.astype(np.float64)
    room = 1.25 * 2.0**-10 * (weights @ np.abs(values)) / total + (sees * 2.0**-25) @ np.abs(values) / total
    return weights @ values / total, room


def prompt(b: Bench) -> None:
    """Many rows of one chat: keep and prompt beside the reference's two programs for the same."""
    kind = b.kind("attention")
    shapes = [(32, 2), (8, 1)] if b.quick else [(32, 2), (16, 1), (8, 1)]
    many = (9, 130, 1000) if b.quick else (*range(1, 18), 64, 100, 129, 300, 1000, 2048, 4096)
    for window in (True, False):
        for heads, kv_heads in shapes:
            for rows in many:
                for before in (0, 1, 40, 2047, 3000) + (() if window else (6000,)):
                    length, pages = before + rows, (before + rows) // 16 + 1
                    kept = (2048 + rows) // 16 + 2 if window else pages
                    table = np.arange(pages, dtype=WORD) % kept if window else np.random.default_rng(heads).permutation(pages).astype(WORD)
                    slots = np.arange(length)
                    places = table[slots // 16] * 16 + slots % 16
                    with Rooms(b.card) as room:
                        key = np.random.default_rng(7).standard_normal((kept * 16, kv_heads, HEAD), np.float32)
                        key /= np.sqrt((key**2).mean(-1, keepdims=True))
                        value = halves(8, kept * 16, kv_heads, HEAD)
                        # What nobody may look at: slots that no row of the chat has.
                        free = np.setdiff1d(np.arange(kept * 16), places)
                        key[free], value[free] = np.nan, np.nan
                        old_k, new_k, old_v, new_v = room(key.astype(HALF)), room(key.astype(HALF)), room(value), room(value)
                        q, k = halves(rows, rows, heads, HEAD, scale=3), halves(rows + 10, rows, kv_heads, HEAD, scale=3)
                        v, gate = halves(rows + 20, rows, kv_heads, HEAD), halves(rows + 30, rows, heads, HEAD, scale=2)
                        old_q, new_q, new_value, gates = room(q), room(q), room(v), room(gate)
                        old_key, new_key = room(k), room(k)  # the present program norms and turns K where it lies
                        old_out, new_out = room.empty(HALF, rows, heads, HEAD), room.empty(HALF, rows, heads, HEAD)
                        turn, ones, table_at = room(angles(length)), room(np.ones(HEAD, HALF)), room(table)
                        length_at, starts = room(np.array([length], WORD)), room(np.array([0, rows], WORD))
                        positions_at, places_at = room(slots[before:].astype(WORD)), room(places[before:].astype(WORD))
                        space, sums = room.empty(np.float32, 8, 166400), room.empty(np.float32, 320, 130 * 128)
                        norm = b.present.with_form("qk_norm_rope_kv_write", QkNorm, q=old_q, k=old_key, v=new_value, q_norm_w=ones, k_norm_w=ones,
                                                   cos_sin_cache=turn, positions=positions_at, slot_mapping=places_at, k_cache=old_k, v_cache=old_v,
                                                   num_tokens=rows, num_q_heads=heads, num_kv_heads=kv_heads, head_dim=HEAD,
                                                   rotary_dim=HEAD if window else 0, block_size=16, rms_eps=NORM_EPS, neox_style=True)
                        look = b.present.prompt(Paged(q=old_q.at, k_cache=old_k.at, v_cache=old_v.at, block_table=table_at.at, seq_lens=length_at.at,
                                                      query_start_loc=starts.at, output=old_out.at, workspace=space.at, workspace_bytes=space.bytes,
                                                      num_seqs=1, num_tokens=rows, max_q_len=rows, max_kv_len=length, max_blocks_per_seq=pages,
                                                      num_q_heads=heads, num_kv_heads=kv_heads, head_dim=HEAD, block_size=16,
                                                      sliding_window=2048 if window else 0, softmax_scale=SCORE_SCALE, is_causal=True), gates)
                        fields = dict(kv_heads=kv_heads, slots=kept * 16, eps=NORM_EPS, keys=new_k, values=new_v)
                        if window:
                            fields |= dict(reach=length, positions=positions_at, angles=turn)
                        name = "window" if window else "all"
                        keep = kind.door(f"keep_{name}", rows=rows, places=places_at, k=new_key, v=new_value, **fields)

                        def cut(top: int, end: int, expected: int = length) -> Callable[[], None]:
                            """The rows `top` to `end` of the pass, as a pass of their own."""
                            row = heads * HEAD * 2
                            part = dict(fields, rows=end - top, heads=heads, pages=pages, expected=expected, scale=SCORE_SCALE, table=table_at,
                                        q=new_q.at + top * row, sums=sums,
                                        gate=gates.at + top * row, output=new_out.at + top * row,
                                        length=length_at if end == rows else room(np.array([before + end], WORD)))
                            if window:
                                part |= dict(positions=positions_at.at + top * 4)
                            return kind.door(f"prompt_{name}", **part)

                        new_look = cut(0, rows)

                        def go_old() -> None:
                            norm(), look()

                        def go_new() -> None:
                            keep(), new_look()

                        case = f"attention_prompt_{name}, {heads} heads, {rows} rows after {before}"
                        run(b, go_old, go_new)
                        b.equal(case + ", keys", new_k.get(), old_k.get(), says_something=False)
                        b.equal(case + ", values", new_v.get(), old_v.get(), says_something=False)
                        got, present = new_out.get(), old_out.get()
                        some = np.unique(np.random.default_rng(rows + before).integers(0, rows, 6).tolist() + [0, rows - 1])
                        exact, off = np.empty((len(some), heads, HEAD)), np.empty((len(some), heads, HEAD))
                        turned, stored, meant = old_q.get(), old_k.get()[places], old_v.get()[places]
                        for h in range(heads):
                            behind = before + some[:, None] - slots[None, :]
                            sees = (behind >= 0) & (behind < (2048 if window else length))
                            of = h // (heads // kv_heads)
                            exact[:, h], off[:, h] = look_exactly(turned[some, h], np.where(sees.any(0)[:, None], stored[:, of], 0),
                                                                  np.where(sees.any(0)[:, None], meant[:, of], 0), sees)
                        opened = 1 / (1 + np.exp(-gate.astype(np.float64)))
                        share = opened[some]
                        b.near(case, got, present, np.s_[some], exact * share, off * share, opened)
                        # However the pass is cut, and wherever the borders are at which a second block takes over the keys.
                        cuts = {"for a short chat": [cut(0, rows, 1)], "for a long chat": [cut(0, rows, 1 << 20)]}
                        if rows > 40:
                            cuts["cut behind row 37"] = [cut(0, 37), cut(37, rows)]
                        for how, parts in cuts.items():
                            new_out.put(np.zeros_like(got))
                            for part in parts:
                                b.launch(part)
                            b.near(f"{case}, {how}", new_out.get(), present, np.s_[some], exact * share, off * share, opened)
                        if heads == 32 and before in (0, 6000):
                            b.clock(case, go_old, go_new, launches=5)
    b.tell_errors()


def norm(b: Bench) -> None:
    kind = b.kind("norm")
    many = [1, 2, 3, 8, 100] if b.quick else [*range(1, 17), 100, 1000, 4096]
    post, next_ = halves(1, WIDTH, scale=0.3), halves(2, WIDTH, scale=0.3)
    with Rooms(b.card) as room:
        w_post, w_next, ones = room(post), room(next_), room(np.ones(WIDTH, HALF))
        for rows in many:
            hidden, past = halves(rows, rows, WIDTH, scale=5), halves(rows + 1, rows, WIDTH, scale=30)
            if rows > 1:
                hidden[-1] *= HALF(2**-10)  # so small that the epsilon counts
            for gemma in (True, False):
                old_h, old_p, new_h, new_p = room(hidden), room(past), room(hidden), room(past)
                go_old = b.present.with_form("local_sandwich_norm_fp16", Sandwich, hidden_inout=old_h, residual_inout=old_p, post_norm_weight=w_post,
                                             next_norm_weight=w_next, num_tokens=rows, hidden_size=WIDTH, post_eps=POST_EPS, next_eps=NORM_EPS,
                                             post_gemma_style=True, next_gemma_style=gemma)
                go_new = kind.door("sandwich", rows=rows, width=WIDTH, post_eps=POST_EPS, next_eps=NORM_EPS, next_gemma=gemma, hidden=new_h,
                                   past=new_p, post=w_post, next=w_next)
                run(b, go_old, go_new)
                case = f"norm_sandwich, {rows} rows, {'1 + w' if gemma else 'w'}"
                b.equal(case, new_h.get(), old_h.get())
                b.equal(case + ", past", new_p.get(), old_p.get())
                if rows in (1, 4, 8, 4096):
                    b.clock(case, go_old, go_new)

                x, old, new = room(hidden), room.empty(HALF, rows, WIDTH), room.empty(HALF, rows, WIDTH)
                go_old = b.present.with_form("rms_norm_fp16", Rms, input=x, weight=w_next, output=old, num_tokens=rows, hidden_size=WIDTH,
                                             eps=NORM_EPS, gemma_style=gemma)
                go_new = kind.door("rms", rows=rows, width=WIDTH, eps=NORM_EPS, gemma=gemma, input=x, weight=w_next, output=new)
                run(b, go_old, go_new)
                b.equal(f"norm_rms, {rows} rows, {'1 + w' if gemma else 'w'}", new.get(), old.get())
                if rows in (1, 4, 8, 4096):
                    b.clock(f"norm_rms, {rows} rows", go_old, go_new)

    # The reference unpacks the table on the host, each number once in FP32 and once more to a half, and runs three programs.
    words, scale = 3000, np.float32(0.0010698106)  # one of the few with which it shows in what order the two scales are multiplied
    codes, scales = matrix(3, words, WIDTH)
    level = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6], np.float32)
    level = np.concatenate([level, -level])
    exponent, rest = scales.astype(np.int32) >> 3 & 15, scales.astype(np.int32) & 7
    of_scale = np.where(exponent == 0, rest * 2.0**-9, (1 + rest / 8) * 2.0 ** (exponent - 7)).astype(np.float32)
    pairs = np.stack([level[codes & 15], level[codes >> 4]], axis=-1).reshape(words, WIDTH)
    table = ((pairs * np.repeat(of_scale, 16, axis=1)) * scale).astype(HALF)
    with Rooms(b.card) as room:
        w, s, t, w_next, ones = room(codes), room(scales), room(table), room(next_), room(np.ones(WIDTH, HALF))
        for rows in many:
            word = np.random.default_rng(rows).integers(0, words, rows, WORD)
            if rows > 2:
                word[1], word[2] = -1, words  # no words of the table: rows of zeros
            word_at, old_p, old_h, new_p, new_h = room(word), *(room.empty(HALF, rows, WIDTH) for _ in range(4))
            look = b.present.plain("embedding_lookup_fp16", word_at, t, old_h, rows, WIDTH, words)
            first = b.present.with_form("rms_norm_fp16", Rms, input=old_h, weight=ones, output=old_p, num_tokens=rows, hidden_size=WIDTH, eps=NORM_EPS)
            again = b.present.with_form("rms_norm_fp16", Rms, input=old_p, weight=w_next, output=old_h, num_tokens=rows, hidden_size=WIDTH,
                                        eps=NORM_EPS, gemma_style=True)

            def go_old() -> None:
                look(), first(), again()

            go_new = kind.door("first", rows=rows, width=WIDTH, words=words, eps=NORM_EPS, scale=float(scale), word=word_at, codes=w, scales=s,
                               next=w_next, past=new_p, hidden=new_h)
            run(b, go_old, go_new)
            b.equal(f"norm_first, {rows} rows, past", new_p.get(), old_p.get())
            b.equal(f"norm_first, {rows} rows, hidden", new_h.get(), old_h.get())
            if rows in (1, 4, 8, 4096):
                b.clock(f"norm_first, {rows} rows", go_old, go_new)


def head(b: Bench) -> None:
    kind = b.kind("head")
    for columns, words in ((VOCABULARY, VOCABULARY), (VOCABULARY + 192, VOCABULARY), (4096, 4001), (32, 1)):
        for rows in (1, 2, 8, 16) if b.quick else (*range(1, 17), 64, 160) if columns < 10000 else range(1, 17):
            with Rooms(b.card) as room:
                # Coarse scores, so that many share the first place.
                scores = np.round(halves(rows + columns, rows, columns, scale=8) * 2) / 2
                old, new, found = room(scores.astype(HALF)), room(scores.astype(HALF)), room.empty(np.uint64, 160)
                old_best, new_best, peak = room.empty(WORD, rows), room.empty(WORD, rows), room.empty(np.float32, rows)
                cap = b.present.with_form("logit_softcap_mask_fp16", Softcap, logits=old, num_rows=rows, local_vocab_size=columns,
                                          unpadded_vocab_size=words, softcap=CAP)
                best = b.present.plain("local_argmax_fp16", old, peak, old_best, rows, columns, 0)

                def go_old() -> None:
                    cap(), best()

                go_new = kind.door("capped", rows=rows, columns=columns, words=words, cap=CAP, scores=new, found=found, best=new_best)
                run(b, go_old, go_new)
                case = f"head_capped, {rows} rows, {words} of {columns}"
                b.equal(case, new.get(), old.get(), says_something=words == columns)
                b.equal(case + ", best", new_best.get(), old_best.get(), says_something=False)
                found.get()
                if rows in (1, 4, 8) and columns > 10000:
                    b.clock(case, go_old, go_new)
    with Rooms(b.card) as room:
        scores = halves(5, 6, 4096)
        scores[1, 77], scores[3, 4090] = np.nan, np.nan  # the second one behind the last word
        scores[2], scores[4] = 0.0, -np.inf
        scores[2, ::2] = -0.0
        new, found, new_best = room(scores), room.empty(np.uint64, 160), room.empty(WORD, 6)
        kind.door("capped", rows=6, columns=4096, words=4000, cap=CAP, scores=new, found=found, best=new_best)()
        b.card.wait()
        expected = [int(np.argmax(scores[r, :4000])) for r in range(6)]
        expected[1] = -1
        expected[4] = 0
        b.equal("head_capped, a NaN, equal zeros, a row of -inf", new_best.get(), np.array(expected, WORD), says_something=False)


KINDS = {"multiply": multiply, "few": few, "tall": tall, "attention": attention, "rounds": rounds, "prompt": prompt, "norm": norm, "head": head}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("new", type=Path)
    parser.add_argument("present", type=Path)
    parser.add_argument("--card", type=int, default=0)
    parser.add_argument("--only", default=",".join(KINDS))
    parser.add_argument("--times", action="store_true")
    parser.add_argument("--quick", action="store_true")
    said = parser.parse_args()
    card = Card(said.card)
    bench = Bench(card, Present(card, said.card, said.present), said.new, said.times, said.quick)
    for name in said.only.split(","):
        held, failed = bench.held, len(bench.failed)
        KINDS[name](bench)
        print(f"{name}: {bench.held - held} cases held, {len(bench.failed) - failed} failed", flush=True)
    print(f"{card.name}: {bench.held} held, {len(bench.failed)} failed")
    return 1 if bench.failed or not bench.held else 0


if __name__ == "__main__":
    sys.exit(main())
