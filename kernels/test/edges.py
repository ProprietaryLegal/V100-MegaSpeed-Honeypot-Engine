# SPDX-License-Identifier: Apache-2.0
"""What beside.py cannot show, against numbers that arithmetic gives: the ends of every range, rows beside others that are no numbers, chats of
262,144 rows, addresses beyond 2^32, recorded launches.

  edges.py FOLDER [--card N] [--only head,norm,multiply,attention,far] [--size small|large|limits]

Every piece of memory has exactly the size that doors.def promises, without guards, and what is only written is not set before. So
compute-sanitizer sees each step beside it (memcheck, initcheck, racecheck, synccheck; not for `far`, whose memory has holes).
Ends with an error at the first case that does not hold."""
from __future__ import annotations

import argparse
import ctypes as C
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path

import numpy as np

from beside import CAP, NORM_EPS, POST_EPS, WIDTH, halves, matrix, unpacked
from card import Card, Kind

H, I, F, U = np.float16, np.int32, np.float32, C.c_uint64
HEAD, BACK, PAGE = 128, 2048, 16


class Memory(ExitStack):
    """Pieces of the card's memory, given back at the end."""

    def __init__(self, kind: Kind) -> None:
        super().__init__()
        self.card, self.kind = kind.card, kind
        self.arrays: dict[int, np.ndarray] = {}

    def empty(self, dtype: type, *shape: int) -> int:
        host, at = np.empty(shape, dtype), U()
        self.card("cuMemAlloc", C.byref(at), U(host.nbytes))
        self.callback(self.card, "cuMemFree", at)
        self.arrays[at.value] = host
        return at.value

    def put(self, array: np.ndarray) -> int:
        array = np.ascontiguousarray(array)
        at = self.empty(array.dtype.type, *array.shape)
        self.card("cuMemcpyHtoD", U(at), C.c_void_p(array.ctypes.data), U(array.nbytes))
        return at

    def get(self, at: int) -> np.ndarray:
        self.card.wait()
        array = self.arrays[at]
        self.card("cuMemcpyDtoH", C.c_void_p(array.ctypes.data), U(at), U(array.nbytes))
        return array

    def copy(self, to: int, source: int) -> None:
        self.card("cuMemcpyDtoDAsync_v2", U(to), U(source), U(self.arrays[to].nbytes), self.card.queue)

    def fill(self, at: int) -> None:
        self.card("cuMemsetD8Async", U(at), 255, U(self.arrays[at].nbytes), self.card.queue)

    def record(self, launch: Callable[[], None]) -> Callable[[], None]:
        graph, run = C.c_void_p(), C.c_void_p()
        self.card("cuStreamBeginCapture_v2", self.card.queue, 0)
        launch()
        self.card("cuStreamEndCapture", self.card.queue, C.byref(graph))
        self.callback(self.card, "cuGraphDestroy", graph)
        self.card("cuGraphInstantiateWithFlags", C.byref(run), graph, U(0))
        self.callback(self.card, "cuGraphExecDestroy", run)
        return lambda: self.card("cuGraphLaunch", run, self.card.queue)


def same(what: str, got: np.ndarray, expected: np.ndarray) -> None:
    np.testing.assert_array_equal(got, np.broadcast_to(expected, got.shape), err_msg=what)


def pieces(m: Memory, columns: int, rows: int, parts: int) -> dict[str, object]:
    """Where the parts of the width meet; nowhere, if there is only one."""
    if parts == 1:
        return dict(parts=1, sums=None, met=None)
    columns, eights = (columns + 63) // 64 * 64, (rows + 7) // 8
    return dict(parts=parts, sums=m.empty(F, columns, parts, eights * 8), met=m.put(np.zeros((eights, columns // 64), np.uint32)))


def products(kind: Kind, size: str) -> None:
    """Rows of ones times matrices of ones and minus ones: every part of every row has its own number, and two rows are no numbers."""
    shapes = {"small": [(1, 1, 128, 32, 32)], "large": [(2, 5, 384, 288, 64), (8, 160, 384, 288, 64), (70, 513, 256, 32, 96)],
              "limits": [(512, 16384, 128, 32, 32), (3, 3, 32768, 32, 32), (3, 3, 128, None, 65536)]}[size]
    for few, many, width, wide, kv in shapes:
        for door, most in (("plain", 524288), ("split", 65536), ("silu", 262144)):
            for prefix, rows, parts_of_width in (("", few, 1), ("", few, min(64, width // 64)), ("tall_", many, 0)):
                columns = wide or most
                parts = [columns, columns, kv, kv] if door == "split" else [columns]
                count = sum(parts) * (2 if door == "silu" else 1)
                # Code 2 and scale 0x38 both mean 1; code 10 means -1.
                codes = np.full((count // 32, width // 16, 32, 8), 0x22, np.uint8)
                codes[1::2] = 0xAA
                sign = np.repeat(1.0 - 2 * (np.arange(count // 32) % 2), 32)
                x = np.ones((rows, width), H)
                if rows > 2:
                    x[1], x[-1] = np.nan, np.inf
                factors = {"plain": [1.0], "split": [1.0, 2.0, 3.0, 4.0], "silu": [1.0, 2.0]}[door]
                scale = tuple(factor / width for factor in factors)
                with Memory(kind) as m:
                    outputs = [m.empty(H, rows, part) for part in parts]
                    more = pieces(m, count, rows, parts_of_width) if parts_of_width else {}
                    to = dict(q=outputs[0], gate=outputs[1], k=outputs[2], v=outputs[3], kv_columns=kv) if door == "split" else dict(output=outputs[0])
                    kind.door(prefix + door, rows=rows, width=width, columns=columns, scale=scale if len(scale) > 1 else scale[0], codes=m.put(codes),
                              scales=m.put(np.full((count, width // 16), 0x38, np.uint8)), input=m.put(x), **to, **more)()
                    first = 0
                    for part, at, factor in zip(parts, outputs, factors):
                        expected = sign[first : first + part] * factor
                        first += part
                        if door == "silu":
                            expected = expected / (1 + np.exp(-expected)) * sign[part:] * factors[1]
                        same(f"{prefix}{door}", m.get(at)[np.isfinite(x[:, 0])], expected.astype(H))
                    if more.get("met"):
                        same("met", m.get(more["met"]), np.uint32(0))
                print(f"multiply_{prefix}{door}, {rows} rows, {width} by {columns}{f', {parts_of_width} parts' if more else ''}: held", flush=True)
    if size == "small":
        order(kind)
    if size == "limits":
        codes, scales = matrix(11, 32, 32768)
        numbers = halves(12, 9, 32768)
        exact = numbers.astype(np.float64) @ unpacked(codes, scales, np.arange(32)).T / 1024
        for door in ("plain", "tall_plain"):
            with Memory(kind) as m:
                out, more = m.empty(H, 9, 32), pieces(m, 32, 9, 7) if door == "plain" else {}
                kind.door(door, rows=9, width=32768, columns=32, scale=1 / 1024, input=m.put(numbers), codes=m.put(codes), scales=m.put(scales),
                          output=out, **more)()
                error = np.abs(m.get(out).astype(np.float64) - exact)
                # One rounding to a half; and at each of width / 4 additions the V100 cuts off up to 2^-23 of the sum.
                room = np.spacing(np.abs(exact).astype(H)).astype(np.float64) / 2 + 32768 / 4 * 2.0**-23 * np.sqrt(np.mean(exact**2))
                assert (error <= room).all(), f"{door}: {error.max()}"
                print(f"multiply_{door}, 32,768 values a row: held, error at most {error.max():.2e}", flush=True)


def order(kind: Kind) -> None:
    """The order in which a row is added shows where a number is lost beside a much larger one: a + B - B is 0 from the left, and B - B + a is a."""
    a, big = 2.0**-10, 2.0**15
    for number, columns in ((1, 64), (3, 64), (8, 64), (3, 40960), (8, 40960)):
        width = 128 * number
        # Three steps of one piece; far apart in it; in three pieces; and on both sides of where a piece begins.
        places = [(0, 4, 8), (3, 21, 100)] + ([(5, 128, 257), (width - 384, width - 200, width - 1), (5, 127, 128), (width - 250, width - 129, width - 128)] if number > 1 else [])
        x, expected = np.zeros((2 * len(places), width), H), np.tile([0, a], len(places))
        for row, place in enumerate(places):
            x[2 * row, place], x[2 * row + 1, place] = (a, big, -big), (big, -big, a)
        for door in ("plain", "silu", "tall_plain", "tall_silu"):
            if "tall" in door and number > 1:
                continue
            count, silu = columns * (2 if "silu" in door else 1), "silu" in door
            with Memory(kind) as m:
                out = m.empty(H, len(x), columns)
                more = {} if "tall" in door else pieces(m, count, len(x), number)
                kind.door(door, rows=len(x), width=width, columns=columns, scale=(1.0, 1.0) if silu else 1.0, input=m.put(x), output=out,
                          codes=m.put(np.full((count, width // 2), 0x22, np.uint8)), scales=m.put(np.full((count, width // 16), 0x38, np.uint8)), **more)()
                wanted = expected / (1 + np.exp(-expected)) * expected if silu else expected
                same(f"{door}, the order of a sum", m.get(out), wanted[:, None].astype(H))
        print(f"multiply, {number} pieces of 128 values, {columns} columns: added in order", flush=True)


def norms(kind: Kind, size: str) -> None:
    for rows, width in {"small": [(1, 128)], "large": [(5, 640), (160, 2048)], "limits": [(4096, 128), (3, 32768)]}[size]:
        with Memory(kind) as m:
            word = np.zeros(rows, I)
            if rows > 2:
                word[1:3] = -1, 1  # no words of the table
            past, hidden = m.empty(H, rows, width), m.empty(H, rows, width)
            kind.door("first", rows=rows, width=width, eps=NORM_EPS, words=1, scale=1.0, word=m.put(word), codes=m.put(np.full(width // 2, 0x22, np.uint8)),
                      scales=m.put(np.full(width // 16, 0x38, np.uint8)), next=m.put(np.ones(width, H)), past=past, hidden=hidden)()
            for at, factor in ((past, 1), (hidden, 2)):
                same("first", m.get(at), (word == 0)[:, None] * H(factor))
        with Memory(kind) as m:
            x = np.full((rows, width), 65504, H)  # the largest half
            x[:, 1::2] *= -1
            if rows > 2:
                x[1] = np.nan
            at = m.put(x)
            kind.door("rms", rows=rows, width=width, eps=NORM_EPS, gemma=False, input=at, output=at, weight=m.put(np.ones(width, H)))()
            same("rms where it lies", m.get(at), np.sign(x))
        with Memory(kind) as m:
            x = np.ones((rows, WIDTH), H)
            if rows > 2:
                x[-1] = np.inf
            hidden, past = m.put(x), m.put(np.full((rows, WIDTH), 3, H))
            kind.door("sandwich", rows=rows, width=WIDTH, post_eps=POST_EPS, next_eps=NORM_EPS, next_gemma=True, hidden=hidden, past=past,
                      post=m.put(np.ones(WIDTH, H)), next=m.put(np.full(WIDTH, 2, H)))()
            for at, number in ((past, 5), (hidden, 3)):
                got = m.get(at)
                same("sandwich", got[np.isfinite(x[:, 0])], np.full(WIDTH, number, H))
                assert rows <= 2 or np.isnan(got[-1]).all()
        print(f"norm_first, rms, {rows} rows of {width}; sandwich, {rows} rows: held", flush=True)


def head(kind: Kind, size: str) -> None:
    for rows, columns in {"small": [(1, 32)], "large": [(5, 40), (160, 4104)], "limits": [(160, 4104), (5, 524288)]}[size]:
        words = columns - 3
        x = np.zeros((rows, columns), H)
        x[:, :6] = -65504, -CAP, 0, CAP, 65504, 65504  # the last two are the largest: the lower number wins
        x[:, words:] = np.nan
        expected = np.full(rows, 4, I)
        if rows > 3:
            x[1, words - 1], x[2, words - 1], x[3, 0] = np.nan, np.inf, -np.float16(np.nan)
            expected[1] = expected[3] = -1
        with Memory(kind) as m:
            scores, found, best = m.put(x), m.empty(np.uint64, 160), m.empty(I, rows)
            launch = kind.door("capped", scores=scores, rows=rows, columns=columns, words=words, cap=CAP, found=found, best=best)
            launch()
            same("best word", m.get(best), expected)
            capped = m.get(scores)
            same("behind the last word", capped[:, words:], H(-np.inf))
            same("capped", capped[:, :words], (CAP * np.tanh(x[:, :words].astype(np.float64) / CAP)).astype(H))
            # Recorded, with other scores each time, and another launch in between that uses the same work space.
            other = np.zeros_like(x)
            other[:, words - 1] = 1
            graph, first, second = m.record(launch), m.put(x), m.put(other)
            for source, wanted in ((second, words - 1), (first, expected), (second, words - 1)):
                kind.door("capped", scores=scores, rows=1, columns=32, words=32, cap=CAP, found=found, best=best)()
                m.copy(scores, source)
                graph()
                same("recorded", m.get(best), np.asarray(wanted, I))
        print(f"head_capped, {rows} rows of {columns}: held", flush=True)


class Chat:
    """A chat whose keys are all zeros, so that a row's attention is the mean of the values it sees, and half of that behind the open gate. The
    values tell the place. Among very many, `far_apart`, one row more or less would be lost in the rounding: then all are zeros but every 509th,
    which is large. What nobody may look at is no number, or has no page."""

    def __init__(self, window: bool, length: int, rows: int, kv_heads: int, ring: bool, far_apart: bool) -> None:
        self.window, self.length, self.rows = window, length, rows
        self.pages = (length + PAGE - 1) // PAGE
        kept = min(self.pages, (BACK + rows) // PAGE + 2) if ring and window else self.pages
        place, start = np.arange(length), length - rows
        self.value = (np.where(place % 509, 0, 512 * (1 + place // 509 % 3)) if far_apart else place % 29 - 13).astype(H)
        self.first = max(0, start - BACK + 1) if window else 0
        self.table = np.arange(self.pages, dtype=I) % kept
        self.table[: self.first // PAGE] = -1
        self.keys, self.values = (np.full((kept * PAGE, kv_heads, HEAD), np.nan, H) for _ in range(2))
        seen = place[self.first :]
        slots = self.table[seen // PAGE] * PAGE + seen % PAGE
        self.keys[slots], self.values[slots] = 0, self.value[seen, None, None]

    def means(self, end: np.ndarray) -> np.ndarray:
        """Of what the rows before `end` see, half."""
        sums = np.concatenate([[0], np.cumsum(self.value.astype(np.float64))])
        first = np.maximum(0, end - BACK) if self.window else np.zeros_like(end)
        return (sums[end] - sums[first]) / (end - first) / 2


def mean(what: str, got: np.ndarray, expected: np.ndarray) -> None:
    """`expected`: one number for each row [rows][heads][128]; or no number."""
    expected = expected[:, None, None]
    assert (np.isnan(got) == np.isnan(expected)).all(), f"{what}: {int((np.isnan(got) != np.isnan(expected)).sum())} are numbers and should not, or the reverse"
    # A sum goes from one block to the next as a whole number of 16 bits.
    room = np.spacing(np.abs(np.nan_to_num(expected)).astype(H)).astype(np.float64) / 2 + 2e-5 * np.maximum(1, np.abs(expected))
    error = np.abs(got.astype(np.float64) - expected)
    assert not (error > room).any(), f"{what}: off by {np.nanmax(error)}"


def turn(m: Memory, window: bool, rows: int) -> dict[str, object]:
    """No turn at all: every row has position 0."""
    return dict(reach=1, positions=m.put(np.zeros(rows, I)), angles=m.put(np.repeat(np.array([1, 0], F), 64))) if window else {}


def chain(rows: int) -> np.ndarray:
    return np.array([(2 << r) - 1 + (r << 8) for r in range(rows)], I)


FORMS = ((8, 1), (16, 1), (32, 2))


def long_chats(kind: Kind, size: str) -> None:
    """The means over whole chats, for one chat, for several at once, and for a prompt; each also recorded, over dirty work space."""
    longest, far_apart = {"small": 1, "large": 2081, "limits": 262144}[size], size == "limits"
    for window in (False, True):
        name = "window" if window else "all"
        for heads, kv in FORMS:
            for rows in {1, min(8, longest)}:
                chat = Chat(window, longest, rows, kv, ring=True, far_apart=far_apart)
                with Memory(kind) as m:
                    shape = (rows, heads, HEAD)
                    q, output, sums = m.put(np.ones(shape, H)), m.empty(H, *shape), m.empty(F, rows, 85760)
                    launch = kind.door(f"round_{name}", rows=rows, heads=heads, kv_heads=kv, slots=len(chat.keys), pages=chat.pages, eps=NORM_EPS, scale=1.0,
                                       length=m.put(np.array([longest], I)), places=m.put(np.full(rows, -1, I)), table=m.put(chat.table),
                                       family=m.put(chain(rows)), gate=m.put(np.zeros(shape, H)), q=q, k=m.put(np.ones((rows, kv, HEAD), H)),
                                       v=m.put(np.ones((rows, kv, HEAD), H)), keys=m.put(chat.keys), values=m.put(chat.values), sums=sums, output=output,
                                       **turn(m, window, rows))
                    expected = chat.means(np.arange(longest - rows, longest) + 1)
                    launch()
                    mean(f"round_{name}", m.get(output), expected)
                    graph = m.record(launch)
                    for _ in range(2):
                        m.fill(sums), m.fill(output)
                        graph()
                    mean(f"round_{name}, recorded", m.get(output), expected)

            # Several chats of all lengths in the same memory, those without rows among them.
            counts = {"small": [1], "large": [8, 0, 1, 5, 8], "limits": [1] * 56 + [8]}[size]
            lengths = np.linspace(longest, max(counts), len(counts)).astype(int)
            chats = [Chat(window, int(length), count, kv, ring=False, far_apart=far_apart) for length, count in zip(lengths, counts)]
            whole, rows = Chat(False, longest, 1, kv, ring=False, far_apart=far_apart), sum(counts)
            lines = np.full((len(chats), whole.pages), -1, I)
            for line, chat in zip(lines[::-1], chats):
                line[: chat.pages] = chat.table
            with Memory(kind) as m:
                shape = (rows, heads, HEAD)
                output, sums = m.empty(H, *shape), m.empty(F, rows, 85760)
                launch = kind.door(f"rounds_{name}", rows=rows, chats=len(chats), tables=len(chats), heads=heads, kv_heads=kv, slots=len(whole.keys),
                                   pages=whole.pages, eps=NORM_EPS, scale=1.0, starts=m.put(np.cumsum([0] + counts).astype(I)), length=m.put(lengths.astype(I)),
                                   whose=m.put(np.arange(len(chats), dtype=I)[::-1]), places=m.put(np.full(rows, -1, I)), table=m.put(lines),
                                   family=m.put(np.concatenate([chain(count) for count in counts])), gate=m.put(np.zeros(shape, H)),
                                   q=m.put(np.ones(shape, H)), k=m.put(np.ones((rows, kv, HEAD), H)), v=m.put(np.ones((rows, kv, HEAD), H)),
                                   keys=m.put(whole.keys), values=m.put(whole.values), sums=sums, output=output, **turn(m, window, rows))
                expected = np.concatenate([chat.means(np.arange(chat.length - chat.rows, chat.length) + 1) for chat in chats])
                launch()
                mean(f"rounds_{name}", m.get(output), expected)
                graph = m.record(launch)
                m.fill(sums), m.fill(output)
                graph()
                mean(f"rounds_{name}, recorded", m.get(output), expected)

            for rows in {"small": [1], "large": [9, 700, 2081], "limits": [16384]}[size]:
                chat = Chat(window, longest, rows, kv, ring=True, far_apart=far_apart)
                with Memory(kind) as m:
                    shape = (rows, heads, HEAD)
                    output, sums = m.empty(H, *shape), m.empty(F, 320, 16640)
                    launch = kind.door(f"prompt_{name}", rows=rows, heads=heads, kv_heads=kv, slots=len(chat.keys), pages=chat.pages, expected=longest,
                                       eps=NORM_EPS, scale=1.0, length=m.put(np.array([longest], I)), table=m.put(chat.table), q=m.put(np.ones(shape, H)),
                                       gate=m.put(np.zeros(shape, H)), keys=m.put(chat.keys), values=m.put(chat.values), sums=sums, output=output,
                                       **turn(m, window, rows))
                    expected = chat.means(np.arange(longest - rows, longest) + 1)
                    launch()
                    mean(f"prompt_{name}", m.get(output), expected)
                    graph = m.record(launch)
                    m.fill(sums), m.fill(output)
                    graph()
                    mean(f"prompt_{name}, recorded", m.get(output), expected)
            print(f"attention_round, rounds, prompt_{name}, {heads} heads, chats of up to {longest} rows: held", flush=True)


def broken_rows(kind: Kind) -> None:
    """A row that is no number, or has no page, reaches those that see it and nobody else."""
    for window in (False, True):
        name = "window" if window else "all"
        for bad in (np.nan, np.inf, -np.inf, 65504):
            hidden = bad != 65504  # the largest half is a number like any other
            seen = np.nan if hidden else (2 + 65504) / 4
            # A root, a child, and the root's other child, which does not see the first one. Then the same as the first of two chats.
            value = np.repeat(np.array([2, bad, 6, 4], H), HEAD).reshape(4, 1, HEAD)
            with Memory(kind) as m:
                shape = (4, 8, HEAD)
                keys, values = (m.put(np.full((32, 1, HEAD), np.nan, H)) for _ in range(2))
                alone, together = m.empty(H, 3, 8, HEAD), m.empty(H, *shape)
                given = dict(heads=8, kv_heads=1, slots=32, pages=1, eps=NORM_EPS, scale=1.0, gate=m.put(np.zeros(shape, H)),
                             k=m.put(np.ones((4, 1, HEAD), H)), v=m.put(value), keys=keys, values=values, sums=m.empty(F, 4, 85760),
                             family=m.put(np.array([1, 3 + (1 << 8), 5 + (1 << 8), 1], I)), places=m.put(np.array([0, 1, 2, 16], I)), **turn(m, window, 4))
                kind.door(f"round_{name}", rows=3, length=m.put(np.array([3], I)), table=m.put(np.array([0], I)), q=m.put(np.ones(shape, H)), output=alone,
                          **given)()
                kind.door(f"rounds_{name}", rows=4, chats=2, tables=2, starts=m.put(np.array([0, 3, 4], I)), length=m.put(np.array([3, 1], I)),
                          whose=m.put(np.array([0, 1], I)), table=m.put(np.array([[0], [1]], I)), q=m.put(np.ones(shape, H)), output=together, **given)()
                mean(f"round_{name}, {bad} in a child", m.get(alone), np.array([1, seen, 2]))
                mean(f"rounds_{name}, {bad} in a child", m.get(together), np.array([1, seen, 2, 2]))
                kept = m.get(keys)[1]
                assert np.isnan(kept).all() if hidden else (kept == 1).all()

        # A round behind forty rows, whose second page is there and then is not; a chat beside it has all of its own.
        for page_gone in (False, True):
            value = (np.arange(64) % 29 - 13).astype(H)
            new = np.array([40, 41, 42, 52], I)  # the slots of the round's rows: three of the first chat, one of the other, which begins at slot 48
            wanted = [np.nan if page_gone else value[: row + 1].mean() / 2 for row in new[:3]] + [value[48:53].mean() / 2]
            table = np.array([[0, -1 if page_gone else 1, 2], [3, -1, -1]], I)
            with Memory(kind) as m:
                shape = (4, 8, HEAD)
                alone, together = m.empty(H, 3, 8, HEAD), m.empty(H, *shape)
                given = dict(heads=8, kv_heads=1, slots=64, pages=3, eps=NORM_EPS, scale=1.0, gate=m.put(np.zeros(shape, H)), k=m.put(np.ones((4, 1, HEAD), H)),
                             v=m.put(np.repeat(value[new], HEAD).reshape(4, 1, HEAD)), keys=m.put(np.ones((64, 1, HEAD), H)), values=m.put(np.repeat(value, HEAD).reshape(64, 1, HEAD)),
                             sums=m.empty(F, 4, 85760), family=m.put(np.append(chain(3), I(1))), places=m.put(new), **turn(m, window, 4))
                kind.door(f"round_{name}", rows=3, length=m.put(np.array([43], I)), table=m.put(table[0]), q=m.put(np.ones(shape, H)), output=alone, **given)()
                kind.door(f"rounds_{name}", rows=4, chats=2, tables=2, starts=m.put(np.array([0, 3, 4], I)), length=m.put(np.array([43, 5], I)),
                          whose=m.put(np.array([0, 1], I)), table=m.put(table), q=m.put(np.ones(shape, H)), output=together, **given)()
                mean(f"round_{name}, a page {'gone' if page_gone else 'there'}", m.get(alone), np.array(wanted[:3]))
                mean(f"rounds_{name}, a page {'gone' if page_gone else 'there'}", m.get(together), np.array(wanted))

        # Row 100 of a prompt is no number; then row 900 has no page, which takes its fifteen neighbours along.
        rows, bad = 3000, 100
        for page_gone in (False, True):
            table, places = np.random.default_rng(1).permutation(rows // PAGE + 1).astype(I), np.arange(rows)
            place = table[places // PAGE] * PAGE + places % PAGE
            value = np.broadcast_to((places % 29 - 13).astype(H)[:, None, None], (rows, 2, HEAD)).copy()
            first, last = (896, 911) if page_gone else (bad, bad)
            if page_gone:
                table[900 // PAGE] = -1
            else:
                value[bad, 1, 77] = np.inf  # of one head only
            with Memory(kind) as m:
                shape, slots = (rows, 32, HEAD), len(table) * PAGE
                keys, values, output, moved = m.empty(H, slots, 2, HEAD), m.empty(H, slots, 2, HEAD), m.empty(H, *shape), turn(m, window, rows)
                given = dict(rows=rows, kv_heads=2, slots=slots, eps=NORM_EPS, keys=keys, values=values, **moved)
                kind.door(f"keep_{name}", k=m.put(np.ones((rows, 2, HEAD), H)), v=m.put(value), places=m.put(place.astype(I)), **given)()
                kind.door(f"prompt_{name}", heads=32, pages=len(table), expected=rows, scale=1.0, length=m.put(np.array([rows], I)), table=m.put(table),
                          q=m.put(np.ones(shape, H)), gate=m.put(np.zeros(shape, H)), sums=m.empty(F, 320, 16640), output=output, **given)()
                sums = np.concatenate([[0], np.cumsum(value[:, 0, 0].astype(np.float64))])
                since = np.maximum(0, places + 1 - BACK) if window else np.zeros(rows, int)
                whole = (sums[places + 1] - sums[since]) / (places + 1 - since) / 2
                spoiled = np.where((places >= first) & (since <= last), np.nan, whole)
                got = m.get(output)
                mean(f"prompt_{name}, first head of K and V", got[:, :16], spoiled if page_gone else whole)
                mean(f"prompt_{name}, second head of K and V", got[:, 16:], spoiled)
        print(f"attention_round, rounds, prompt_{name}, beside broken rows: held", flush=True)


@contextmanager
def sparse(card: Card, size: int) -> Iterator[int]:
    """So many addresses, with memory only at every 2^34th byte, at the end and in front: there a number that has run over leads. It must give wrong
    numbers and not a fault of the card, which others use too."""

    class Allocation(C.Structure):  # CUmemAllocationProp of CUDA 12.8
        _fields_ = [("kind", C.c_int), ("handles", C.c_int), ("location", C.c_int), ("device", C.c_int), ("more", C.c_void_p), ("flags", C.c_ubyte * 8)]

    how, access = Allocation(1, 0, 1, 0), (C.c_int * 3)(1, 0, 3)  # pinned on the one card that is to be seen; read and written there
    base, step = U(), U()
    card("cuMemGetAllocationGranularity", C.byref(step), C.byref(how), 0)
    front, size = step.value, -(-size // step.value) * step.value
    card("cuMemAddressReserve", C.byref(base), U(front + size), U(0), U(0), U(0))
    pieces = [0, *(front + piece for piece in sorted({*range(0, size, 1 << 34), size - step.value}))]
    for piece in pieces:
        handle = U()
        card("cuMemCreate", C.byref(handle), step, C.byref(how), U(0))
        card("cuMemMap", U(base.value + piece), step, U(0), handle, U(0))
        card("cuMemRelease", handle)
        card("cuMemSetAccess", U(base.value + piece), step, C.byref(access), U(1))
        card("cuMemsetD8_v2", U(base.value + piece), 0, step)
    try:
        yield base.value + front
    finally:
        card.wait()
        for piece in pieces:
            card("cuMemUnmap", U(base.value + piece), step)
        card("cuMemAddressFree", base, U(front + size))


def far(kind: Kind, _: str) -> None:
    """The last row of the most slots and of the most positions that the doors take: 34 and 69 GB from their beginning."""
    slots, reach, card = 67108848, 134217728, kind.card
    with sparse(card, slots * 512) as keys, sparse(card, slots * 512) as values, sparse(card, reach * 512) as angles:
        straight = np.repeat(np.array([1, 0], F), 64)
        card("cuMemcpyHtoD", U(angles + (reach - 1) * 512), C.c_void_p(straight.ctypes.data), U(straight.nbytes))
        last = np.empty((2, HEAD), H)
        for number, door in enumerate(("round_window", "rounds_window", "keep_window")):
            with Memory(kind) as m:
                ones, output = np.ones((1, 32, HEAD), H), m.empty(H, 1, 32, HEAD)
                given = dict(rows=1, kv_heads=2, slots=slots, reach=reach, eps=NORM_EPS, positions=m.put(np.array([reach - 1], I)), angles=angles,
                             k=m.put(np.ones((1, 2, HEAD), H)), v=m.put(np.full((1, 2, HEAD), 4 + 2 * number, H)), places=m.put(np.array([slots - PAGE], I)),
                             keys=keys, values=values)
                look = dict(heads=32, pages=1, scale=1.0, length=m.put(np.array([1], I)), table=m.put(np.array([slots // PAGE - 1], I)), q=m.put(ones),
                            gate=m.put(np.zeros_like(ones)), output=output)
                rounds = dict(family=m.put(np.array([1], I)), sums=m.empty(F, 1, 85760))
                if door == "keep_window":
                    kind.door(door, **given)()
                    del given["k"], given["v"], given["places"]
                    kind.door("prompt_window", **given, **look, expected=1, sums=m.empty(F, 320, 16640))()
                elif door == "rounds_window":
                    kind.door(door, **given, **look, **rounds, chats=1, tables=1, starts=m.put(np.array([0, 1], I)), whose=m.put(np.array([0], I)))()
                else:
                    kind.door(door, **given, **look, **rounds)()
                same(door, m.get(output), H(2 + number))
                for at, expected in ((keys, 1), (values, 4 + 2 * number)):
                    card("cuMemcpyDtoH", C.c_void_p(last.ctypes.data), U(at + (slots - PAGE) * 512), U(last.nbytes))
                    same(door, last, H(expected))
            print(f"attention_{door}, slot {slots - PAGE} and position {reach - 1}: held", flush=True)


def attention(kind: Kind, size: str) -> None:
    long_chats(kind, size)
    if size == "large":
        broken_rows(kind)


KINDS = {"head": ("head", head), "norm": ("norm", norms), "multiply": ("multiply", products), "attention": ("attention", attention), "far": ("attention", far)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--card", type=int, default=0)
    parser.add_argument("--only", default=",".join(KINDS))
    parser.add_argument("--size", default="small,large,limits")
    said = parser.parse_args()
    card = Card(said.card)
    for name in said.only.split(","):
        library, test = KINDS[name]
        kind = Kind(card, said.folder, library)
        for size in said.size.split(",") if name != "far" else [""]:
            test(kind, size)
    print(f"{card.name}: all held")


if __name__ == "__main__":
    main()
