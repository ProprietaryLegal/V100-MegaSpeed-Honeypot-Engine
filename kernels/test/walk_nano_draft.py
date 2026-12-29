# SPDX-License-Identifier: Apache-2.0
"""The walk through the drafter's layer beside the single launches that it stands for, on one card that plays all four.

  walk_nano_draft.py PRESENT [--round OTHER] [--card 0] [--only list,same,alone,sick] [--quick]

PRESENT is a folder with all of our own libraries, --round one with another library of the kind round. What the card sends to a neighbour comes back as the neighbour's own (walk_nano.py), so four
cards say the same: of the words the ones that this card has, of the join its quarter four times, of the offers its own. For the single launches the two exchanges that are no mail are done here.

list     what goes into a walk and what does not.
same     the keys, the cache, the history and the words guessed are those of the single launches: the search and the choice of the experts too. What a layer adds up in an order of its own is as near
         as in the other layers (walk_nano.py), so a guess may be another word only where the scores of the two lie nearer to each other than that.
alone    a chat has the same bits alone and beside others.
sick     a chat whose rows are no numbers changes nothing of the others.

Ends with 0 if every case held, 1 if one did not."""
from __future__ import annotations

import argparse
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np

from card import Kind, Room
from walk_nano import CHOICES, EXPERTS, LATENT, MIDDLE, RANK, SCORES, WALKED, WIDTH, Call, Layers, Said, Side, Weights, bank_of, differ, distance, halves, join, rows_of

WORDS, OWN, KEYS, SLOT, PITCH = 262144, 65536, 2048, 580, 16384  # words in all and of a card; keys that a head looks at; halves of a row in the drafter's cache; rows of a chat there


class Matrices:
    """The drafter's: its layer is one of those that look back and have experts."""

    def __init__(self, side: Side) -> None:
        random = np.random.default_rng(31)
        self.layer = Weights(side, 300, "a")
        norm = lambda n: (0.5 + random.random(n, np.float32)).astype(np.float16)
        # The quarter of the join that this card does; the other cards' are nothing, so that one who takes them is seen. For the single launch it stands there four times.
        part = halves(random, (WIDTH // 4, 2 * WIDTH), 1 / np.sqrt(2 * WIDTH))
        own = np.full((WIDTH, 2 * WIDTH), np.nan, np.float16)
        own[RANK * (WIDTH // 4) : (RANK + 1) * (WIDTH // 4)] = part
        self.head = halves(random, (OWN, WIDTH), 1 / np.sqrt(WIDTH))
        self.head *= (0.6 + 0.8 * random.random((OWN, 1), np.float32)).astype(np.float16)
        codes = random.integers(0, 256, (OWN, 384), np.uint8)
        scales = np.stack([0.02 + 0.01 * random.random(OWN, np.float32), np.ones(OWN, np.float32)], 1)
        # Words that look alike to the last bit, near each other and far: the first one is taken.
        for apart in (1, 9, 700):
            some = np.arange(apart, OWN, 13)
            codes[some], scales[some] = codes[some - apart], scales[some - apart]
        host = dict(word=norm(WIDTH), hidden=norm(WIDTH), attention=norm(WIDTH), experts=norm(WIDTH), feed=norm(WIDTH), last=norm(WIDTH), reduced=halves(random, (768, WIDTH), 1 / np.sqrt(WIDTH)),
                    head=self.head, codes=codes, scales=scales, join=own, join_alone=np.tile(part, (4, 1)))
        self.of = {name: Room(side.card, value) for name, value in host.items()}


class Drafter:
    """The drafter's launches of a round as the engine makes them, and the rooms that they write."""

    WRITTEN = ("history", "cache", "input", "guess0", "guess1", "guess2")

    def __init__(self, side: Side, m: Matrices, spots: np.ndarray, levels: int = 3, pages: int = 512, number: int = 0, right: tuple[int, ...] = (9, 0, 2), like: Drafter | None = None) -> None:
        # `right`: how many of a chat's rows behind its first had the word that the row before them guessed, in turn. `like`: the round whose first chat this one is alone.
        self.side, self.m, self.spots, self.levels, self.right, self.number, rows = side, m, spots, levels, right, number, len(spots)
        chats = int(spots[:, 0].max()) + 1
        self.rooms: list[Room] = []
        random = np.random.default_rng(17)
        both = rows + chats
        # The drafter's pages belong to one chat for good, in their order: where a row leaves its keys nobody looks up.
        self.pages = np.arange(chats * pages, dtype=np.int32).reshape(chats, pages)
        tokens = random.integers(0, WORDS, rows).astype(np.int32)
        tokens[::2] = RANK * OWN + tokens[::2] % OWN  # half of them this card has
        best = random.integers(0, WORDS, rows).astype(np.int32)
        ranges, spans = [], []
        for chat in range(chats):
            mine = np.flatnonzero(spots[:, 0] == chat)
            ranges.append((mine[0], len(mine)))
            spans.append((mine[0], len(mine), chat, 16 * bank_of(number + chat) + (number + chat + 1) % 2))
            for row in mine[1 : 1 + right[(number + chat) % len(right)]]:
                best[row - 1] = tokens[row]
        cache = np.empty((chats * pages * 16, SLOT), np.float16)
        some = halves(random, (min(pages, 512) * 16, 512), 0.5)
        index = np.random.default_rng(18).integers(-127, 128, (min(pages, 512) * 16, 128), np.int8)
        scale = 0.004 + 0.004 * np.random.default_rng(19).random((min(pages, 512) * 16, 2), np.float32)
        for chat in range(chats):
            for at in range(0, pages * 16, len(some)):
                to = slice(chat * pages * 16 + at, chat * pages * 16 + at + len(some))
                cache[to, :512] = some * np.float16(1 + 0.1 * ((number + chat) % 5) + 0.01 * (at // len(some) % 7))
                cache[to, 512:576] = np.roll(index, 16 * (number + chat), 0).view(np.float16)
                cache[to, 576:] = scale.view(np.float16)
        self.start = dict(target=halves(random, (rows, WIDTH)), history=halves(random, (chats, 10, WIDTH)), cache=cache)
        for chat in range(chats):  # only where the chat begins there is anything
            began = self.start["history"][chat, 0].copy()
            self.start["history"][chat] = 0
            self.start["history"][chat, bank_of(number + chat)] = began
        self.fixed = dict(tokens=tokens, best=best, ranges=np.array(ranges, np.int32), spans=np.array(spans, np.int32))
        if like:
            self.take_from(like, number)
        put = self.put
        empty = lambda *shape, kind=np.float16: put(np.zeros(shape, kind))
        a = self.room = {name: put(value) for name, value in (self.start | self.fixed).items()} | dict(
            asks=put(np.arange(rows, dtype=np.int32)), where=put(spots.astype(np.int32)), table=put(self.pages), previous=empty(both, WIDTH), places=empty(both, kind=np.int32),
            word=empty(chats, kind=np.int32), positions=empty(chats, 2, kind=np.int32), order=empty(chats, kind=np.int32), embedded=empty(both, WIDTH), update=empty(both, WIDTH), conv=empty(both, WIDTH),
            wide=empty(both, 3 * WIDTH), residual=empty(both, WIDTH), input=empty(both, WIDTH), shortcut=empty(both, WIDTH), kv=empty(both, 512), raw=empty(both, 132), projected=empty(both, 1024),
            iq=empty(both, 512), picked=empty(both, KEYS, kind=np.int32), scores=empty(max(both, WALKED), SCORES, kind=np.float32), mixed=empty(both, 1024), latent=empty(both, LATENT), ids=empty(both, CHOICES, kind=np.int32),
            gains=empty(both, CHOICES, kind=np.float32), mid=empty(both, MIDDLE), totals=empty(both, LATENT), normed=empty(both, LATENT), routed=empty(both, WIDTH), offers=empty(both, 160, kind=np.uint64),
            gathered=empty(4, both, 128, kind=np.uint64), **{f"guess{level}": empty(chats, kind=np.int32) for level in range(3)})
        self.calls: list[Call] = []
        self.make(rows, chats, chats * pages * 16, pages)

    def take_from(self, whole: Drafter, chat: int) -> None:
        mine = whole.spots[:, 0] == chat
        self.start = dict(target=whole.start["target"][mine], history=whole.start["history"][chat : chat + 1], cache=whole.start["cache"][chat * len(self.start["cache"]) :][: len(self.start["cache"])])
        first = int(np.flatnonzero(mine)[0])
        self.fixed |= dict(tokens=whole.fixed["tokens"][mine], best=whole.fixed["best"][mine], spans=whole.fixed["spans"][chat : chat + 1] * np.int32([0, 1, 0, 1]))
        assert whole.fixed["ranges"][chat][0] == first

    def right_of(self, chat: int) -> int:
        """How many rows of a chat behind its first were right."""
        return min(self.right[(self.number + chat) % len(self.right)], int((self.spots[:, 0] == chat).sum()) - 1)

    def lies(self, chat: int, number: int) -> int:
        """Where in the cache a row of a text is."""
        return self.pages[chat][0] * 16 + number

    def put(self, content: np.ndarray) -> Room:
        self.rooms.append(Room(self.side.card, content))
        return self.rooms[-1]

    def make(self, rows: int, chats: int, slots: int, pages: int) -> None:
        side, a, w, of = self.side, self.room, self.m.of, self.m.layer.of
        add = lambda name, **fields: self.calls.append(side.form(name, **fields))
        box = dict(rank=RANK, cards=4, stride=16, **{f"box{i}": side.box for i in range(4)})

        def dense(n: int, x: str, width: int, matrix: Room, columns: int, y: str) -> None:
            add("multiply_half_rows", rows=n, width=width, columns=columns, input=a[x], matrix=matrix, output=a[y])

        def rms(n: int, x: str, weight: str, y: str) -> None:
            add("norm_rms", rows=n, width=WIDTH, eps=1e-5, gemma=0, input=a[x], weight=w[weight], output=a[y])

        def intake(n: int, word: str, guesses: bool) -> None:
            add("links_table", **box, rows=n, width=WIDTH, entries=OWN, words=WORDS, word=a[word], shard=w["head"], output=a["embedded"])
            rms(n, "embedded", "word", "update")
            rms(n, "previous", "hidden", "conv")
            add("draft_pair", rows=n, embedding=a["update"], hidden=a["conv"], joined=a["wide"])
            dense(n, "wide", 2 * WIDTH, w["join"], WIDTH, "residual")
            rms(n, "residual", "attention", "input")
            if guesses:
                rms(n, "residual", "experts", "shortcut")
            dense(n, "input", WIDTH, of["kv"], 512, "kv")
            dense(n, "input", WIDTH, of["raw"], 132, "raw")
            add("draft_nano_keys", rows=n, slots=slots, places=a["places"], input=a["input"], kv=a["kv"], raw=a["raw"], qw=of["qw"], qb=of["qb"], kw=of["kw"], kb=of["kb"], normalized=a["conv"],
                cache=a["cache"])

        def send(n: int, width: int, x: str, matrix: Room, routed: Room | None, norm: str) -> None:
            add("links_nano_wide", **side.mail(WIDTH), rows=n, width=width, streams=1, input=a[x], matrix=matrix, wide=a["residual"], write=None, retention=None, routed=routed, read=None, norm=w[norm],
                output=a["input"])

        add("draft_prior", rows=rows, groups=chats, chats=chats, pitch=pages * 16, banked=a["spans"], where_at=a["where"], target=a["target"], history=a["history"], previous=a["previous"],
            places=a["places"])
        intake(rows, "tokens", False)
        for level in range(self.levels):
            add("draft_branch", rows=rows, groups=chats, asks=rows, level=level, pitch=pages * 16, ranges=a["ranges"], ask=a["asks"], best=a["best"], tokens=a["tokens"], where_at=a["where"],
                target=a["target"], last=a[f"guess{level - 1}"] if level else None, hidden=a["input"] if level else None, word=a["word"], previous=a["previous"], positions=a["positions"],
                places=a["places"], order=a["order"])
            intake(chats, "word", True)
            dense(chats, "input", WIDTH, of["q"], 1024, "projected")
            dense(chats, "conv", WIDTH, of["iq"], 512, "iq")
            add("draft_nano_search", rows=chats, heads=4, pages=pages, slots=slots, chats=chats, where_at=a["positions"], table=a["table"], q=a["projected"], iq=a["iq"], raw=a["raw"], cache=a["cache"],
                picked=a["picked"], scores=a["scores"], output=a["mixed"])
            send(chats, 1024, "mixed", of["wo"], None, "feed")
            self.calls += Layers.experts(side, a, chats, of, Weights.rooms)
            dense(chats, "input", WIDTH, of["w1"], 1024, "projected")
            add("experts_squared", rows=chats, width=1024, hidden=a["projected"])
            send(chats, 1024, "projected", of["w2"], a["routed"], "last")
            dense(chats, "input", WIDTH, w["reduced"], 768, "latent")
            add("head_guess", rows=chats, first=RANK * OWN, input=a["input"], projected=a["latent"], codes=w["codes"], scales=w["scales"], matrix=w["head"], offers=a["offers"])
            add("links_tiles", **box, rows=chats, columns=64 * 128, input=a["offers"], output=a["gathered"])
            add("head_winner", rows=chats, cards=4, columns=64 * 128, offers=a["gathered"], best=a[f"guess{level}"])

    def table(self, given: object) -> None:
        """links_table on four cards that all have the words of this one."""
        self.side.card.wait()
        words = np.empty(given.rows, np.int32)
        Room._down(self.room["word"], given.word, words)
        out, mine = np.zeros((given.rows, WIDTH), np.float16), (words >= 0) & (words // OWN == RANK)
        out[mine] = self.m.head[words[mine] % OWN]
        Room._up(self.room["embedded"], given.output, out)

    def tiles(self, given: object) -> None:
        """links_tiles on four cards that all have the same offers."""
        self.side.card.wait()
        own = Room._down(self.room["offers"], given.input, np.empty((given.rows, 128), np.uint64))
        Room._up(self.room["gathered"], given.output, np.tile(own, (4, 1)))

    def alone(self) -> Callable[[], None]:
        """The single launches, with all four quarters of the join where the walk's matrix has one."""
        todo: list[Callable[[], None]] = []
        for name, given in self.calls:
            if name == "links_table":
                todo.append(lambda given=given: self.table(given))
            elif name == "links_tiles":
                todo.append(lambda given=given: self.tiles(given))
            else:
                if name == "multiply_half_rows" and given.width == 2 * WIDTH:
                    other = type(given).from_buffer_copy(given)
                    other.matrix = self.m.of["join_alone"].at
                    given = other
                todo.append(self.side.alone([(name, given)]))
        return lambda: [do() for do in todo] and None

    def join(self) -> Callable[[], None]:
        taken, steps, most = join(self.side.walk.lib, self.calls)
        assert taken == len(self.calls), f"the walk takes {taken} launches of {len(self.calls)}: {self.side.walk.why()}"
        self.counts = self.put(np.zeros(256, np.uint32))
        return self.side.walk.door("nano_draft", list=self.put(steps), counts=self.counts, steps=len(steps), rows=most)

    def run(self, go: Callable[[], None], rooms: tuple[str, ...], given: dict[str, np.ndarray] | None = None) -> dict[str, np.ndarray]:
        for name, value in (self.start | (given or {})).items():
            self.room[name].put(value)
        for level in range(3):
            self.room[f"guess{level}"].put(np.full(self.room[f"guess{level}"].shape, -7, np.int32))
        go()
        self.side.card.wait()
        assert not self.side.box.get()[:4].any(), "a fault in the box"
        return {name: self.room[name].get() for name in rooms}

    def free(self) -> None:
        for room in self.rooms:
            room.free()


def try_list(said: Said, side: Side, m: Matrices) -> None:
    for form in ("4", "2x4", "4x4", "8x4", "16x1", "24x1"):
        one = Drafter(side, m, rows_of(form))
        calls, library = one.calls, side.walk.lib
        taken, steps, most = join(library, calls)
        both = int(one.spots[:, 0].max()) + 1 + len(one.spots)
        said(taken == len(calls) == 88 and most == (8 if len(one.spots) <= 8 else 32), f"list {form}", f"{taken} launches of {len(calls)}, {len(steps)} steps, a program for {most} rows, {both} rows in all")
        said([join(library, calls[: 10 + 26 * n + rest])[0] for n, rest in ((1, 0), (1, 20), (2, 0))] == [36, 36, 62], f"list {form}, whole guesses only", "")
        one.free()


def try_same(said: Said, side: Side, m: Matrices, quick: bool) -> None:
    cases = [("4", (1000,)), ("2x4", (3000, 1000)), ("4x4", (3000, 1000, 20)), ("1+3+2", (5000, 3, 2047)), ("9x1", (3000, 100))]
    if not quick:
        cases += [("1", (100,)), ("8", (1000,)), ("7", (6000,)), ("8x1", (3000, 1000, 2048, 5)), ("9", (2040,)), ("8x4", (3000, 1000)), ("16x1", (3000, 10, 2050)), ("24x1", (100, 5000)), ("17+1+3", (1000, 2500))]
    for form, texts in cases:
        one = Drafter(side, m, rows_of(form, texts))
        rooms = ("history", "cache", "input", "ids", "guess0", "guess1", "guess2")
        known, new = (one.run(go, rooms) for go in (one.alone(), one.join()))
        chats = int(one.spots[:, 0].max()) + 1
        words = [np.stack([found[f"guess{level}"] for level in range(3)]) for found in (known, new)]
        # Two of 512 experts may stand so near to each other that another order of the sums before them takes the other one, and with that another word: three rows of a chat, 24 chats. What comes behind
        # another word is another row. How long is a chat the same?
        agree = np.cumprod(words[0] == words[1], 0).sum(0)
        # The rows of the round and the first guess leave keys that no sum of another order has touched.
        ends = [int(np.flatnonzero(one.spots[:, 0] == chat)[0]) + one.right_of(chat) for chat in range(chats)]
        later = [one.lies(chat, one.spots[end][1] + level) for chat, end in enumerate(ends) for level in (1, 2)]
        off = dict(history=differ(new["history"], known["history"]), cache=differ(np.delete(new["cache"], later, 0), np.delete(known["cache"], later, 0)))
        same = (agree >= 2) & (np.sort(new["ids"][:chats], 1) == np.sort(known["ids"][:chats], 1)).all(1)
        far = distance(new["input"][:chats][same], known["input"][:chats][same].astype(np.float64)) if same.any() else (1.0, 1.0)
        keys = distance(new["cache"][later][:, :512], known["cache"][later][:, :512].astype(np.float64))
        # Each guess adds what its own sums differ by, 2^-11 at most where a half goes round.
        said(not any(off.values()) and far[0] < 2e-3 and keys[0] < 2e-3 and (agree < 3).sum() <= chats // 8 and (words[1] >= RANK * OWN).all() and not one.counts.get().any(), f"same {form} behind {','.join(map(str, texts))}",
             ", ".join(f"{name}: {n} bytes differ" for name, n in off.items() if n) + f" the last rows {far[0]:.1e} at most {far[1]:.1e}, later keys {keys[0]:.1e}; {(agree < 3).sum()} chats guessed otherwise; {words[1][:, :3].tolist()}")
        one.free()


def try_alone(said: Said, side: Side, m: Matrices, quick: bool) -> None:
    for form, texts in (("2x4", (3000, 1000)), ("4x4", (3000, 1000, 20))) if quick else (("2x4", (3000, 1000)), ("4x4", (3000, 1000, 20)), ("8x1", (3000, 1000, 2048, 5)), ("8x4", (3000, 1000)), ("24x1", (100, 5000)),
                                                                                          ("7+4+1+8", (2045, 900, 4000))):
        spots = rows_of(form, texts)
        many = Drafter(side, m, spots)
        together = many.run(many.join(), many.WRITTEN)
        size = len(many.start["cache"]) // (int(spots[:, 0].max()) + 1)
        for chat in range(int(spots[:, 0].max()) + 1):
            mine = spots[:, 0] == chat
            one = Drafter(side, m, np.array([[0, number] for _, number in spots[mine]], np.int32), number=chat, like=many)
            got = one.run(one.join(), one.WRITTEN)
            theirs = dict(history=together["history"][chat : chat + 1], cache=together["cache"][chat * size : (chat + 1) * size], input=together["input"][chat : chat + 1])
            off = {name: differ(got[name][:1] if name == "input" else got[name], theirs.get(name, together[name][chat : chat + 1])) for name in one.WRITTEN}
            said(not any(off.values()), f"alone {form}, chat {chat}", ", ".join(f"{name}: {n} bytes differ" for name, n in off.items() if n))
            one.free()
        many.free()


def try_sick(said: Said, side: Side, m: Matrices, quick: bool) -> None:
    for form, texts, sick in (("2x4", (3000, 1000), 0),) if quick else (("2x4", (3000, 1000), 0), ("2x4", (1000, 3000), 1), ("4x4", (1000, 3000), 2), ("24x1", (1000, 3000, 5), 11)):
        spots = rows_of(form, texts)
        one = Drafter(side, m, spots)
        walk, chats, size = one.join(), int(spots[:, 0].max()) + 1, 0
        healthy = one.run(walk, one.WRITTEN)
        size = len(healthy["cache"]) // chats
        for value in (np.nan, np.inf):
            target = one.start["target"].copy()
            target[spots[:, 0] == sick, 5] = value
            got = one.run(walk, one.WRITTEN, dict(target=target))
            others = {name: [np.delete(found[name].reshape(chats, size, -1) if name == "cache" else found[name][:chats], sick, 0) for found in (healthy, got)] for name in one.WRITTEN}
            off = {name: differ(new, known) for name, (known, new) in others.items()}
            said(not any(off.values()) and got["guess0"][sick] == -1, f"sick {form}, chat {sick} with {value}", ", ".join(f"{name}: {n} bytes of others differ" for name, n in off.items() if n))
        one.free()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("present", type=Path)
    parser.add_argument("--round", type=Path)
    parser.add_argument("--card", type=int, default=0)
    parser.add_argument("--only", default="list,same,alone,sick")
    parser.add_argument("--quick", action="store_true")
    given = parser.parse_args()
    side, said = Side(given.card, given.present, given.round), Said()
    side.kinds |= {name: Kind(side.card, given.present, name) for name in ("draft", "head", "norm")}
    print(side.card.name, flush=True)
    m = Matrices(side)
    for part in given.only.split(","):
        if part == "list":
            try_list(said, side, m)
        else:
            dict(same=try_same, alone=try_alone, sick=try_sick)[part](said, side, m, given.quick)
    print(f"{said.bad} cases did not hold" if said.bad else "every case held")
    return 1 if said.bad else 0


if __name__ == "__main__":
    sys.exit(main())
