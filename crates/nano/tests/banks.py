# SPDX-License-Identifier: Apache-2.0
"""Where a chat of Nano goes on: each program that knows a slot's ten banks (kernels/state/banks.cuh) is played from each of the nine that a span may begin in, for spans of every length.

  banks.py KERNELS [--state OTHER] [--card 0]

KERNELS holds libhoneypot_state.so and libhoneypot_draft.so; OTHER another one of the first. What a bank has to hold behind a span comes from the paper's sums (proof.py) and from the order that the doors promise: the j-th row leaves
its state j banks behind the one that the span began in, going round through nine; of more than eight rows only the last leaves its state, in the next bank; the tenth is for a prompt's end. Every bank
that nobody has to touch holds no numbers: whoever reads one of them shows it, and whoever writes one as well."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from compare import rows
from proof import gdp

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "kernels/test"))
from card import Card, Kind, Room

HEADS, WIDTH, BANKS, ROUND, PROMPT = 6, 3072, 10, 9, 9


def halves(random: np.random.Generator, shape: tuple[int, ...], size: float) -> np.ndarray:
    return (random.standard_normal(shape, np.float32) * size).astype(np.float16)


def left(begin: int, length: int) -> dict[int, int]:
    """Which bank holds what comes of how many rows."""
    return {(begin + j) % ROUND: j for j in range(1, length + 1)} if length <= 8 else {(begin + 1) % ROUND: length}


class Slots:
    """Ten banks of each chat: what a span begins with in one of them, and no numbers in the others."""

    def __init__(self, begins: list[int], first: np.ndarray) -> None:
        self.begins, self.start = begins, np.full((len(begins), BANKS, *first.shape[1:]), np.nan, first.dtype)
        for chat, bank in enumerate(begins):
            self.start[chat, bank] = first[chat]

    def judge(self, name: str, got: np.ndarray, chat: int, after: dict[int, np.ndarray], exact: bool) -> None:
        for bank in range(BANKS):
            if bank in after:
                if exact:
                    np.testing.assert_array_equal(got[chat, bank], after[bank], err_msg=f"{name}: chat {chat}, bank {bank}")
                else:
                    rows(f"{name}, chat {chat} from bank {self.begins[chat]}, bank {bank}", got[chat, bank], after[bank])
            else:
                np.testing.assert_array_equal(got[chat, bank].view(np.uint8), self.start[chat, bank].view(np.uint8), err_msg=f"{name}: chat {chat}, bank {bank} was nobody's to write")


def spans_of(lengths: list[int], begins: list[int], keeps: list[bool]) -> np.ndarray:
    first = np.cumsum([0, *lengths[:-1]])
    return np.array([[a, n, chat, 16 * begin + keep] for chat, (a, n, begin, keep) in enumerate(zip(first, lengths, begins, keeps))], np.int32)


def played(card: Card, kind: Kind, door: str, given: dict[str, object], wanted: tuple[str, ...]) -> dict[str, np.ndarray]:
    rooms = {name: Room(card, value) for name, value in given.items() if isinstance(value, np.ndarray)}
    kind.door(door, **(given | rooms))()
    card.wait()
    got = {name: rooms[name].get() for name in wanted}
    for room in rooms.values():
        room.free()
    return got


def mixers(card: Card, kind: Kind, lengths: list[int], begins: list[int]) -> None:
    random, chats, n = np.random.default_rng(sum(lengths) + begins[0]), len(lengths), sum(lengths)
    fields = dict(projected=halves(random, (n, HEADS * 772), 0.7), taps=halves(random, (HEADS * 704, 4), 0.5), decay=halves(random, (HEADS,), 1.0), bias=halves(random, (HEADS,), 1.0),
                  norm=halves(random, (HEADS, 64), 1.0))
    state, tail = random.standard_normal((chats, HEADS, 128, 64), np.float32) * 0.1, halves(random, (chats, 3, HEADS * 704), 0.7)
    states, tails, keeps = Slots(begins, state[:, None][:, 0]), Slots(begins, tail), [chat % 2 == 0 for chat in range(chats)]
    spans = spans_of(lengths, begins, keeps)
    got = played(card, kind, "gdp", fields | dict(rows=n, heads=HEADS, slots=chats, groups=chats, banked=spans, state=states.start, tail=tails.start, output=np.full((n, HEADS, 64), np.nan, np.float16),
                                                  conv=np.zeros((n, HEADS * 704), np.float16), gated=np.zeros((n, HEADS, 64), np.float32)), ("state", "tail", "output"))
    for chat, (first, length, _, _) in enumerate(spans):
        mine, last, outputs, s, t = fields["projected"][first : first + length], (state[chat], tail[chat]), [], {}, {}
        for at in range(0, length, 8):
            y, some_s, some_t = gdp(**(fields | {"projected": mine[at : at + 8]}), initial=last)
            outputs.append(y)
            s |= {at + j: some_s[j] for j in range(1, len(y) + 1)}
            t |= {at + j: some_t[j] for j in range(1, len(y) + 1)}
            last = some_s[len(y)], some_t[len(y)]
        where = left(begins[chat], int(length)) | ({PROMPT: int(length)} if keeps[chat] else {})
        rows(f"output of {length} rows from bank {begins[chat]}", got["output"][first : first + length], np.concatenate(outputs))
        states.judge("state", got["state"], chat, {bank: s[j] for bank, j in where.items()}, False)
        tails.judge("tail", got["tail"], chat, {bank: t[j] for bank, j in where.items()}, True)


def reading(card: Card, kind: Kind, n: int) -> None:
    """The pass's program: from every bank the bits that it makes from the first one, whose sums crates/nano/tests/recur.py and kernels/state/nano_read_nemo.py judge."""
    random = np.random.default_rng(n)
    fields = dict(projected=halves(random, (n, HEADS * 772), 0.7), taps=halves(random, (HEADS * 704, 4), 0.5), decay=halves(random, (HEADS,), 1.0), bias=halves(random, (HEADS,), 1.0),
                  norm=halves(random, (HEADS, 64), 1.0))
    state, tail = random.standard_normal((1, HEADS, 128, 64), np.float32) * 0.1, halves(random, (1, 3, HEADS * 704), 0.7)
    known: dict[str, np.ndarray] = {}
    for begin in range(ROUND):
        states, tails, keep = Slots([begin], state), Slots([begin], tail), begin % 2 == 0
        got = played(card, kind, "nano_read", fields | dict(rows=n, slots=1, banked=spans_of([n], [begin], [keep]), state=states.start, tail=tails.start, output=np.full((n, HEADS, 64), np.nan, np.float16),
                                                            conv=np.zeros((n, HEADS * 704), np.float16), gated=np.zeros((n, HEADS, 64), np.float32),
                                                            wy=np.zeros(((n + 15) // 16, HEADS, 18178), np.float16)), ("state", "tail", "output"))
        if not begin:
            known = dict(output=got["output"], state=got["state"][0, 1], tail=fields["projected"][-3:, : HEADS * 704])
            assert all(np.isfinite(value).all() for value in known.values())
        np.testing.assert_array_equal(got["output"], known["output"])
        where = [*left(begin, n), *([PROMPT] if keep else [])]
        states.judge("state of a pass", got["state"], 0, {bank: known["state"] for bank in where}, True)
        tails.judge("tail of a pass", got["tail"], 0, {bank: known["tail"] for bank in where}, True)
    print(f"a pass of {n} rows: the same bits from each of the nine banks")


def shift(card: Card, kind: Kind, lengths: list[int], begins: list[int]) -> None:
    random, chats, n = np.random.default_rng(3), len(lengths), sum(lengths)
    target, before = halves(random, (n, WIDTH), 1.0), halves(random, (chats, WIDTH), 1.0)
    histories, keeps = Slots(begins, before), [chat % 2 == 1 for chat in range(chats)]
    spans = spans_of(lengths, begins, keeps)
    where = np.concatenate([np.stack([np.full(length, chat), 100 * chat + 5 + np.arange(length)], 1) for chat, length in enumerate(lengths)]).astype(np.int32)
    got = played(card, kind, "prior", dict(rows=n, groups=chats, chats=chats, pitch=4096, banked=spans, where_at=where, target=target, history=histories.start,
                                           previous=np.full((n, WIDTH), np.nan, np.float16), places=np.zeros(n, np.int32)), ("history", "previous", "places"))
    np.testing.assert_array_equal(got["places"], where[:, 0] * 4096 + where[:, 1] - 1)
    for chat, (first, length, _, _) in enumerate(spans):
        mine = target[first : first + length]
        np.testing.assert_array_equal(got["previous"][first : first + length], np.concatenate([before[chat : chat + 1], mine[:-1]]), err_msg=f"what comes before the rows of chat {chat}")
        after = left(begins[chat], int(length)) | ({PROMPT: int(length)} if keeps[chat] else {})
        histories.judge("the drafter's last row", got["history"], chat, {bank: mine[j - 1] for bank, j in after.items()}, True)
    print(f"the drafter's prior: {chats} chats, {n} rows")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("kernels", type=Path)
    cli.add_argument("--state", type=Path)
    cli.add_argument("--card", type=int, default=0)
    args = cli.parse_args()
    card = Card(args.card)
    state, draft = Kind(card, args.state or args.kernels, "state"), Kind(card, args.kernels, "draft")
    every = list(range(ROUND))
    for turn in range(ROUND):
        lengths = [1 + (chat + turn) % 8 for chat in every]
        mixers(card, state, lengths, every)
        shift(card, draft, lengths, every)
        for lengths in ([1], [8], [3, 5]):  # at most eight rows of all chats are a program of their own
            mixers(card, state, lengths, [turn, (turn + 4) % ROUND][: len(lengths)])
    mixers(card, state, [9, 1, 40, 8, 17], [8, 8, 0, 4, 5])
    shift(card, draft, [9, 1, 40, 8, 17], [8, 8, 0, 4, 5])
    for n in (65, 1024):
        reading(card, state, n)
    print("every case held")
