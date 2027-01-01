# SPDX-License-Identifier: Apache-2.0
"""qwen_heads.py LIBS CAPTURE PACKS [OLDLIBS]: all of a layer of heads before its experts in one launch, on real weights and rows.
qwen_heads.py - CAPTURE PACKS --rows: once, before all others: the rows that went into the projection.
qwen_heads.py - CAPTURE PACKS --times LAYERS NAME=LIBS[:CHATSxROWS[@WORDS]]...: how long, on a V100; 1x8@1000 if nothing is named.

CAPTURE holds what the first layer of heads made of 129 words (crates/qwen4/tests/capture.py), PACKS the four cards' packs. The rows that go into the
projection are not in there: --rows works them out from what came out of it, which has 9,856 numbers for the 2,048 of a row. A chat is this text again and
again, from another word on, each word turned by its own place: so there are chats of any length, and what the program does with a word depends on
its place alone. Its last eight rows are the round. One card plays the four ranks one after the other (links/tests/qwen_letters.py).
What the layer puts out, what it writes into the cache, and what it hands to the next round are held against FP64: they may be off by little more than
one rounding to halves, and the output by no more than the programs before this one, if OLDLIBS has those. Then the rows come in other rounds, alone and
beside other chats, up to sixteen in a launch: a row has the same bits in all of them. Before a launch the cache has no number at all in the
places of the words that come, so a program that looks for them there is found out.
From its word 2,051 on a row chooses 512 groups of four words. The choice is held against FP64's, and the output against FP64 with the card's choice. A trial
launch shows the scores that each card had; from these the whole choice is worked out here once more, and every word that the cards tell each other of
it is compared. An index of keys that are all alike, or 0, or hardly ever for a query, brings scores that are alike and rows with fewer groups than they may read.
--times: over so many layers, recorded as the engine records a round, by turns with other libraries of this program or, for a name that begins
with "old", with the programs before it, which end where the last matrix begins. The card is told its own words as those of the three others."""
from __future__ import annotations

import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

KERNELS = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(KERNELS / p) for p in ("test", "links/tests", "experts/test")]
from card import Card, Kind, Room  # noqa: E402
from qwen_letters import CARDS, FLOAT, HALF, HIDDEN, LETTER, MOST, POST, ROWS, STREAMS, WORK as MIX, Rank, Said, alike, errors, mixed, rounded, same, sigmoid, told  # noqa: E402
from qwen_moe import Pack, mixer, record  # noqa: E402

WORD = np.int32
WIDE, NARROW, ASKS, LEAF, GROUP, CHOSEN, SHARES = 256, 128, 4, 16, 4, 512, 64
FOURS, LEVELS, BINS, CLOSE, PAGES = LEAF // GROUP, 7, 256, 256, 65536  # groups of a page; what the cards tell each other of a choice (links/qwen_choice.cuh)
HEADS, VALUES, COLUMNS = 16 // CARDS, 4096 // CARDS, 3200
PAGE = np.dtype([("lines", FLOAT, (MOST, COLUMNS)), ("output", HALF, (MOST, VALUES))])
CHATS, SLOTS = 8, 9
WORK = np.dtype([("page", np.uint32), ("next", np.uint32), ("through", np.uint32), ("choice", np.uint32), ("counted", np.uint32), ("spare", np.uint32, 59), ("pages", PAGE, 2),
                 ("sums", FLOAT, (MOST, HEADS, SHARES, WIDE)), ("about", FLOAT, (MOST, HEADS, SHARES, 2)), ("counts", np.uint32, (MOST, BINS)), ("close", np.uint32, MOST), ("more", np.uint32, 48),
                 ("scores", FLOAT, (MOST * (PAGES // CARDS + 1), FOURS))])
BALLOT = np.dtype([("counts", np.uint16, (LEVELS, CARDS, MOST, BINS)), ("close", np.uint64, (MOST, CARDS, CLOSE)), ("least", np.uint64, MOST), ("spare", np.uint32, 32)])
CHOICE = np.dtype([("ballots", BALLOT, 2), ("pages", np.uint8, (CHATS * PAGES, ROWS))])
assert WORK.itemsize == 8913664 and CHOICE.itemsize == 4915712
PLACES = [3, 0, 8, 5, 1, 7, 2, 6]  # the chats' slots; the ninth is nobody's
# Where in the text a chat begins, and the first word of its round. From word 2,051 on a row chooses what it reads.
NEAR = [(0, 121), (5, 0), (17, 9), (31, 506), (77, 1000), (90, 1533), (101, 2040), (128, 2043)]
FAR = [(0, 121), (31, 506), (101, 2040), (3, 2044), (40, 2049), (11, 5000), (60, 9001), (100, 20001)]
BENT = [(5, 0), (90, 1533), (9, 2300, "alike"), (50, 12002, "alike"), (70, 7003, "nothing"), (110, 6000, "few"), (20, 30000, "few"), (64, 2051)]
Part = tuple[int, int, int]  # of a launch: a chat, its first row, how many


def own(rank: int, each: int) -> slice:
    return slice(rank * each, (rank + 1) * each)


def weights(pack: Pack, layer: int) -> dict[str, np.ndarray]:
    of = f"layers.{layer}.self_attn."
    matrix = pack.run([of + n + ".weight" for n in ("q_proj", "k_proj", "v_proj", "indexer.index_qk_proj")]).view(HALF).reshape(-1, HIDDEN)
    names = {"qnorm": "q_norm", "knorm": "k_norm", "iqnorm": "indexer.q_layernorm", "iknorm": "indexer.k_layernorm", "last": "o_proj"}
    return {"matrix": matrix, **{k: pack.half(of + n + ".weight") for k, n in names.items()}}


def turns(places: np.ndarray, theta: float) -> np.ndarray:
    """32 cosines and 32 sines for each place, as crates/layers/src/angles.rs has them."""
    angle = places[:, None] / theta ** (np.arange(32) / 32)
    return np.concatenate([np.cos(angle), np.sin(angle)], 1)


def owner(page: np.ndarray) -> np.ndarray:
    """The card that has the scores of a page's groups."""
    return page % CARDS ^ (page // CARDS >> 3 & 3)


@dataclass
class Vote:
    """What the cards tell each other of a row's choice, from its scores: worked out a second time, and in another way than the program does it."""
    scores: np.ndarray  # of all groups that are whole behind the row, FP32
    place: int

    def __post_init__(self) -> None:
        group = np.arange(len(self.scores))
        order = self.scores.view(np.uint32).astype(np.uint64) << np.uint64(20) | (2**20 - 1 - group).astype(np.uint64)
        cards, self.counts = owner(group // FOURS), []
        low, high, above = 0, 2**52, 0
        for level in range(LEVELS):
            if not level:
                inside, bins = np.ones(len(group), bool), np.clip((order >> np.uint64(39)).astype(np.int64) - 1936, 0, BINS - 1)
            else:
                shift = max(0, (high - low - 1).bit_length() - 8)
                inside = (order >= np.uint64(low)) & (order < np.uint64(high))
                bins = (order - np.uint64(low) >> np.uint64(shift)).astype(np.int64)
            table = np.zeros((CARDS, BINS), np.int64)
            np.add.at(table, (cards[inside], bins[inside]), 1)
            self.counts.append((np.minimum(table, 0x7fff) | 0x8000).astype(np.uint16))
            upward = above + np.cumsum(table.sum(0)[::-1])[::-1]
            cut = int(np.nonzero(upward >= CHOSEN)[0].max())
            above = int(upward[cut] - table[:, cut].sum())
            if not level:
                low, high = (1936 + cut) * 2**39 if cut else 0, (1937 + cut) * 2**39 if cut < BINS - 1 else 2**52
            else:
                low, high = low + cut * 2**shift, min(high, low + (cut + 1) * 2**shift)
            if table[:, cut].max() <= CLOSE:
                break
        else:
            raise AssertionError("more levels than there are")
        near = (order >= np.uint64(low)) & (order < np.uint64(high))
        self.close = [np.sort(order[near & (cards == k)]) for k in range(CARDS)]
        best = np.argsort(order)[::-1][:CHOSEN]
        self.least, self.taken = order[best[-1]], np.sort(best)
        self.read = np.zeros(((self.place // LEAF + 1), FOURS), bool)  # the groups that are read, also the one that is not whole yet
        self.read[self.taken // FOURS, self.taken % FOURS] = True
        if (self.place + 1) % GROUP:
            self.read[self.place // LEAF, self.place % LEAF // GROUP] = True


class Text:
    """The captured rows and what FP64 makes of them, whatever their place."""

    def __init__(self, capture: Path, w: dict[str, np.ndarray]) -> None:
        take = lambda name, kind, *shape: np.fromfile(capture / name, kind).reshape(shape)  # noqa: E731
        self.w = {k: np.array(v, np.float64) for k, v in w.items()}
        matrix, seen = self.w["matrix"], take("attention_indexed.projected.in", HALF, -1, 9856)
        self.x = take("attention_indexed.hidden.in", HALF, -1, HIDDEN)
        self.raw = self.x.astype(np.float64) @ matrix.T
        off = errors(self.raw, seen)
        print("the rows give the captured projection with an error of {:.3e} of the whole, largest {:.3e}".format(*off))
        assert off[0] < 5e-4, "this is not the layer of the capture"
        self.wide, self.gains = take("state_inject.wide.in", FLOAT, -1, STREAMS, HIDDEN), take("state_inject.gains.in", FLOAT, -1, STREAMS)
        self.theta, self.said = 0.0, take("attention_indexed.output.out", HALF, -1, 4096)
        angles = take("attention_indexed.angles.in", FLOAT, -1, 2, 64)
        self.theta = next(t for t in (10_000.0, 160_000.0, 500_000.0, 1_000_000.0, 10_000_000.0) if np.abs(turns(np.arange(len(self.x)), t) - angles[:, 0]).max() < 1e-6)
        self.key, self.value = self.normed(self.raw[:, 8192:8704].reshape(-1, 2, WIDE), "knorm"), self.raw[:, 8704:9216].reshape(-1, 2, WIDE)
        self.query, self.gate = self.normed(self.raw[:, :8192].reshape(-1, 16, 2, WIDE)[:, :, 0], "qnorm"), sigmoid(self.raw[:, :8192].reshape(-1, 16, 2, WIDE)[:, :, 1])
        self.asks, self.sign = self.normed(self.raw[:, 9216:9728].reshape(-1, ASKS, NARROW), "iqnorm"), self.raw[:, 9728:]

    def normed(self, a: np.ndarray, weight: str) -> np.ndarray:
        return a / np.sqrt((a**2).mean(-1, keepdims=True) + 1e-6) * (1 + self.w[weight])

    def turned(self, a: np.ndarray, places: np.ndarray) -> np.ndarray:
        t = turns(places, self.theta).reshape(len(places), *(1,) * (a.ndim - 2), 64)
        x, y, a = a[..., :32], a[..., 32:64], a.copy()
        a[..., :32], a[..., 32:64] = t[..., :32] * x - t[..., 32:] * y, t[..., :32] * y + t[..., 32:] * x
        return a


@dataclass
class Chat:
    """The text from one of its words on, as long as the chat is; the last eight rows are the round."""
    text: Text
    begin: int
    first: int
    bent: str = ""  # what is made of its index: see `bend`
    others: Said = field(default_factory=dict)  # what all ranks tell for its rows
    full: list[Said] = field(default_factory=list)  # a rank's own words and results

    def __post_init__(self) -> None:
        self.end = self.first + ROWS
        t, place = self.text, np.arange(self.end)
        line = (self.begin + place) % len(t.x)
        self.lines = line[self.first :]
        self.keys, self.values = t.turned(t.key[line], place), t.value[line]
        self.sign = t.sign[line]
        whole = self.end // GROUP
        groups = self.sign[: whole * GROUP].reshape(whole, GROUP, NARROW).mean(1)
        self.index = t.turned(t.normed(groups, "iknorm"), GROUP * np.arange(whole))
        if self.bent:
            self.bend()
        self.votes: dict[int, Vote] = {}
        for row in range(ROWS):
            if (score := self.score(row)) is not None:
                self.votes[row] = Vote(score.astype(FLOAT), self.first + row)
        self.x, self.wide, self.gains = t.x[self.lines], t.wide[self.lines], t.gains[self.lines]
        self.leaves = np.zeros(0, WORD)  # where its pages are in the cache

    def bend(self) -> None:
        """An index such as a chat hardly ever has, of the groups before the round."""
        old = self.first // GROUP
        if self.bent == "alike":  # all scores are the same: the first 512 groups are read, and it takes all levels to find that
            self.index[:old] = self.index[7]
        elif self.bent == "nothing":  # all scores are 0
            self.index[:old] = 0
        else:  # the best groups are in pages that a few blocks read, more than one of these takes at a time
            ask = self.text.turned(self.text.asks[self.lines[3]], np.full(ASKS, self.first + 3)).sum(0)
            few = np.arange(old) // FOURS % SHARES < 9
            self.index[:old][few] = ask / 4 * (1 + np.arange(few.sum())[:, None] / 4000)

    def score(self, row: int, rounds: bool = False) -> np.ndarray | None:
        """Of a row's groups, if it does not read all, in FP64 (`rounds`: with what a query and a key lose as halves)."""
        place = self.first + row
        whole = (place + 1) // GROUP
        if whole <= CHOSEN:
            return None
        asks, index = self.text.turned(self.text.asks[self.lines[row]][None], np.array([place]))[0], self.index[:whole]
        if rounds:
            asks, index = asks.astype(HALF).astype(np.float64), index.astype(HALF).astype(np.float64)
        return np.maximum(asks @ index.T, 0).sum(0)

    def chosen(self, row: int) -> np.ndarray | None:
        """The groups that a row reads besides the words behind the last whole one, as FP64 has it; all, if it is None."""
        score = self.score(row)
        return None if score is None else np.sort(np.lexsort((np.arange(len(score)), -score))[:CHOSEN])

    def output(self, own: bool = False) -> np.ndarray:
        """What the last matrix takes, in FP64; `own`: of the groups that the program chose."""
        out = []
        for row in range(ROWS):
            place, groups = self.first + row, self.votes[row].taken if own and row in self.votes else self.chosen(row)
            words = np.arange(place + 1)
            if groups is not None:
                words = np.concatenate([(groups[:, None] * GROUP + np.arange(GROUP)).ravel(), np.arange((place + 1) // GROUP * GROUP, place + 1)])
            query = self.text.turned(self.text.query[self.lines[row]][None], np.array([place]))[0]
            for head in range(16):
                score = self.keys[words, head // 8] @ query[head] / 16
                weight = np.exp(score - score.max())
                out.append(weight @ self.values[words, head // 8] / weight.sum() * self.text.gate[self.lines[row], head])
        return np.array(out).reshape(ROWS, 4096)

    def at(self, words: np.ndarray) -> np.ndarray:
        """Where these words are in the cache."""
        return self.leaves[words // LEAF] * LEAF + words % LEAF


class Letters:
    """What the host writes for a slot; between the parts is something else."""

    def __init__(self, pages: int) -> None:
        self.pages, self.first, self.places, self.angles = pages, 32, 64, 128
        self.table = self.angles + ROWS * 512 + 16
        self.stride = (self.table + pages * 4 + 31) // 16 * 16

    def write(self, into: np.ndarray, chat: Chat, first: int, places: np.ndarray, angles: np.ndarray) -> None:
        for at, what in ((self.first, np.array([first], WORD)), (self.places, places.astype(WORD)), (self.angles, angles.astype(FLOAT)), (self.table, chat.leaves)):
            into[at : at + what.nbytes] = what.view(np.uint8).ravel()


class Layer(Rank):
    """A rank with the caches of all chats."""

    def __init__(self, card: Card, kind: Kind, rank: int, chats: list[Chat], w: dict[str, np.ndarray], mix: dict[str, Room], big: dict[str, Room]) -> None:
        super().__init__(card, rank, chats[0].wide, chats[0].gains, "mixed")
        self.kind, self.chats = kind, chats
        self.w = {k: Room(card, np.ascontiguousarray(v)) for k, v in w.items() if k not in ("matrix", "last")} | {f"mix_{k}": v for k, v in mix.items()} | big
        self.hidden = Room(card, np.zeros((MOST, HIDDEN), HALF))
        self.leaves = sum(len(c.leaves) for c in chats) + 3
        none = lambda *shape: np.full(shape, np.nan, HALF)  # noqa: E731
        self.cache = {"keys": none(self.leaves * LEAF, WIDE), "values": none(self.leaves * LEAF, WIDE), "index": none(self.leaves * LEAF // GROUP, NARROW)}
        self.past = [[c.sign[c.first // GROUP * GROUP : c.first].astype(HALF)] for c in chats]  # behind so many rows of the round
        for c in chats:
            words, groups = np.arange(c.end), np.arange(c.end // GROUP)
            self.cache["keys"][c.at(words)], self.cache["values"][c.at(words)] = c.keys[:, rank // 2].astype(HALF), c.values[:, rank // 2].astype(HALF)
            self.cache["index"][c.at(groups * GROUP) // GROUP] = c.index.astype(HALF)
        self.rooms = {k: Room(card, v) for k, v in self.cache.items()}
        self.letter = Letters(max(len(c.leaves) for c in chats))
        self.letters = Room(card, np.zeros((SLOTS, self.letter.stride), np.uint8))
        self.before, self.history = Room(card, np.zeros((SLOTS, 3, NARROW), HALF)), Room(card, np.zeros((SLOTS, ROWS, 3, NARROW), HALF))
        self.between = Room(card, np.zeros(WORK.itemsize // 4, np.uint32))
        self.far = [Room(card, np.zeros(CHOICE.itemsize, np.uint8)) for _ in range(CARDS)]
        self.turn, self.votes, self.new = 0, 0, True  # `new`: the round is the first one, whose words into the cache are kept and not compared
        self.found: dict[tuple[int, int], np.ndarray] = {}  # the scores that this rank's trial had, NaN where another rank has them

    def ballots(self, parts: list[Part]) -> tuple[np.ndarray, int]:
        """What each card tells of the choice of these rows, before anybody reads it, and how many pages the chats have that have such rows."""
        said, at, pages = np.zeros(CARDS, CHOICE), 0, 0
        for c, first, n in parts:
            chat = self.chats[c]
            here = (chat.first + first + n - 1) // LEAF + 1
            votes = {row: chat.votes[first + row] for row in range(n) if first + row in chat.votes}
            if votes:
                words = np.full((here, ROWS), 0x80, np.uint8)
                for row, v in votes.items():
                    words[: len(v.read), row] |= (v.read << np.arange(FOURS)).sum(1).astype(np.uint8)
                    for k in range(CARDS):
                        ballot = said[k]["ballots"][self.votes & 1]
                        for level, table in enumerate(v.counts):
                            ballot["counts"][level, k, at + row] = table[k]
                        ballot["close"][at + row, k, : len(v.close[k])] = v.close[k]
                for k in range(CARDS):
                    said[k]["pages"][pages : pages + here][owner(np.arange(here)) == k] = words[owner(np.arange(here)) == k]
                pages += here
            at += n
        return said, pages

    def free(self) -> None:
        for room in (self.hidden, *self.rooms.values(), self.letters, self.before, self.history, self.between, *self.far, *self.posts, *self.has.values(), self.state, self.work):
            room.free()

    def run(self, parts: list[Part], page: int, kept: int = 0, blank: bool = False, trial: bool = False) -> Said:
        """One launch. `kept`: so many of each chat's first rows are in the cache already, and stay as they are there. `trial`: only the scores
        count, for what the other cards tell of the choice comes from FP64, and may not go together with them."""
        slots, rows = [PLACES[c] for c, *_ in parts], sum(n for *_, n in parts)
        of = lambda take: np.concatenate([take(self.chats[c])[first : first + n] for c, first, n in parts])  # noqa: E731
        self.hidden.put(np.concatenate([of(lambda c: c.x), np.full((MOST - rows, HIDDEN), 9, HALF)]))
        self.start = {"wide": of(lambda c: c.wide), "gains": of(lambda c: c.gains), "mixed": np.full((rows, HIDDEN), 7, HALF)}
        others = {k: np.concatenate([self.chats[c].others[k][:, first : first + n] for c, first, n in parts], 1) for k in self.chats[0].others}
        letters, before, cache = np.full((SLOTS, self.letter.stride), 0x7f, np.uint8), np.full((SLOTS, 3, NARROW), np.nan, HALF), {k: v.copy() for k, v in self.cache.items()}
        words = []  # what the launch writes: the words' places, and those of the groups that end in it
        for c, first, n in parts:
            chat = self.chats[c]
            place = chat.first + first + np.arange(n)
            at = np.where(np.arange(n) < kept, -1, chat.at(place))
            angles = np.stack([turns(place, chat.text.theta), turns(place - place % GROUP, chat.text.theta)], 1)
            if blank:
                self.letter.write(letters[PLACES[c]], chat, 0, np.full(n, -2), np.zeros_like(angles))
                before[PLACES[c]] = 0
                continue
            self.letter.write(letters[PLACES[c]], chat, place[0], at, angles)
            past = self.past[c][first]
            before[PLACES[c], : len(past)] = past
            for k in ("keys", "values"):
                cache[k][chat.at(np.arange(place[kept] if kept < n else place[-1] + 1, chat.end))] = np.nan
            ends = place[(place + 1) % GROUP == 0]
            groups = np.arange(place[0] // GROUP, chat.end // GROUP)
            cache["index"][chat.at(groups * GROUP) // GROUP] = np.where(np.isin(groups * GROUP + 3, ends[ends < place[0] + kept])[:, None], cache["index"][chat.at(groups * GROUP) // GROUP], np.nan)
            words.append((c, first, at[kept:], chat.at(ends[ends >= place[0] + kept]) // GROUP))
        self.letters.put(letters), self.before.put(before), self.history.put(np.full((SLOTS, ROWS, 3, NARROW), 5, HALF))
        for k, v in cache.items():
            self.rooms[k].put(v)
        full = lambda a: tuple(a) + (0,) * (CHATS - len(a))  # noqa: E731
        l = self.letter
        said_, pages = self.ballots(parts)
        far = pages > 0 and not blank
        others_ = np.zeros(1, CHOICE)[0]
        for k in range(CARDS):
            if far and k != self.rank:
                for name in ("counts", "close"):
                    others_["ballots"][name][self.votes & 1] |= said_[k]["ballots"][name][self.votes & 1]
                others_["pages"] |= said_[k]["pages"]
        if far and self.votes:
            others_["ballots"]["counts"][~self.votes & 1], others_["ballots"]["close"][~self.votes & 1], others_["ballots"]["least"][~self.votes & 1] = 9, 9, 9  # what the last choice may have left
        for k, room in enumerate(self.far):
            room.put((np.asarray(others_) if k == self.rank else np.zeros((), CHOICE)).reshape(1).view(np.uint8))
        door = self.kind.door("qwen_heads", rank=self.rank, rows=rows, slots=SLOTS, which=full(slots), counts=full([n for *_, n in parts]), room=self.leaves * LEAF, stride=l.stride,
                              first=l.first, places=l.places, angles=l.angles, table=l.table, state=self.state, hidden=self.hidden, letters=self.letters, past=self.before, history=self.history,
                              mix_work=self.work, work=self.between, **{f"far{k}": f for k, f in enumerate(self.far)}, **self.rooms, **self.names(), **self.has, **self.w)
        said = self.go(door, rows, page, others, True, trial)
        work = self.between.get().view(WORK)[0]
        self.scores(parts, work["scores"], blank, trial)
        if trial:
            self.between.put(np.zeros(WORK.itemsize // 4, np.uint32))
            self.turn = self.votes = 0
            return {}
        self.turn += 1
        self.told_of(parts, said_, far)
        self.votes += far
        assert work["page"] == self.turn and work["choice"] == self.votes and not work["next"] and not work["through"] and not work["counted"], "the counts"
        assert not work["counts"].any() and not work["close"].any(), "what the blocks have counted was left behind"
        here, old = work["pages"][(self.turn - 1) % 2], work["pages"][self.turn % 2]
        assert not np.ascontiguousarray(old).view(np.uint8).any(), "the page of the turn before is not empty"
        assert not work["sums"].any() and not work["about"].any(), "what the shares found was left behind"
        assert not here["lines"][rows:].any() and not here["output"][rows:].any(), "a row that the launch does not have"
        said["output"] = here["output"][:rows].copy()
        history, now = self.history.get(), {k: r.get() for k, r in self.rooms.items()}
        for c, first, at, groups in words:
            for k, where in (("keys", at), ("values", at), ("index", groups)):
                got = now[k][where]
                assert np.isfinite(got).all(), f"nothing was written into the {k}"
                if self.new:
                    self.cache[k][where] = got
                assert same(got, self.cache[k][where]), f"rank {self.rank}, {parts}: chat {c}'s {k} have other bits than in a round of its own"
                cache[k][where] = got
        assert all(same(now[k], cache[k]) for k in cache), "a word was written that is not this round's"
        for c, first, n in parts:
            slot, chat = PLACES[c], self.chats[c]
            for row in range(n):
                open_ = 0 if blank else (chat.first + first + row + 1) % GROUP
                got = history[slot, row]
                assert not got[open_:].any(), "more words behind the last whole group than there are"
                if self.new:
                    self.past[c].append(got[:open_].copy())
                assert blank or same(got[:open_], self.past[c][first + row + 1]), f"rank {self.rank}, {parts}: what chat {c} hands on has other bits than in a round of its own"
            history[slot, :n] = 5
        assert (history == 5).all(), "a history that is not this round's"
        return said

    def scores(self, parts: list[Part], got: np.ndarray, blank: bool, trial: bool) -> None:
        """This card's scores have the same bits in all rounds."""
        base = 0
        for c, first, n in parts:
            chat = self.chats[c]
            rows = [row for row in range(first, first + n) if row in chat.votes and not blank]
            if not rows:
                continue
            here = (chat.first + first + n - 1) // LEAF + 1
            number = np.arange(here // CARDS + 1)
            group = (number * CARDS + (self.rank ^ (number >> 3 & 3)))[:, None] * FOURS + np.arange(FOURS)
            for row in rows:
                whole, had = (chat.first + row + 1) // GROUP, got[base + number * n + row - first]
                assert (had[group >= whole] == -1).all() and (had[group < whole] >= 0).all(), "a score of a group that is not whole, or none of one that is"
                mine = np.full(whole, np.nan, FLOAT)
                mine[group[group < whole]] = had[group < whole]
                if trial:
                    self.found[c, row] = mine
                assert same(mine, self.found[c, row]), f"rank {self.rank}, {parts}: chat {c}'s scores have other bits than in a round of its own"
            base += len(number) * n

    def told_of(self, parts: list[Part], said: np.ndarray, far: bool) -> None:
        """All cards have this one's part of the choice, and nothing else of it is left but what the next launch clears."""
        posts = [f.get().view(CHOICE)[0] for f in self.far]
        here = self.votes & 1
        want = said[self.rank]
        for k, post in enumerate(posts):
            ballot = post["ballots"][here]
            if far:
                assert same(ballot["counts"][:, self.rank], want["ballots"][here]["counts"][:, self.rank]), f"rank {self.rank}, {parts}: post {k} has other counts"
                assert same(np.sort(ballot["close"][:, self.rank], 1), np.sort(want["ballots"][here]["close"][:, self.rank], 1)), f"rank {self.rank}, {parts}: post {k} has other groups near the last one"
            if k == self.rank:
                assert not post["pages"].any(), "a page of the choice was left behind"
                least, at = np.zeros(MOST, np.uint64), 0
                for c, first, n in parts:
                    for row in range(n):
                        if far and first + row in self.chats[c].votes:
                            least[at + row] = self.chats[c].votes[first + row].least
                    at += n
                assert same(ballot["least"], least), f"rank {self.rank}, {parts}: another group is the last one"
            else:
                assert not far or same(post["pages"], want["pages"]), f"rank {self.rank}, {parts}: post {k} has other groups to read"
                for name in ("counts", "close"):
                    ballot[name][:, self.rank] = 0
                assert not ballot["least"].any() and not ballot["counts"].any() and not ballot["close"].any(), "a word where none belongs"
            assert not far or not np.ascontiguousarray(post["ballots"][1 - here]).view(np.uint8).any(), "the last choice is still there"

    def check(self, parts: list[Part], got: Said) -> None:
        at = 0
        for chat, first, n in parts:
            for key, value in got.items():
                want = self.chats[chat].full[self.rank][key][first : first + n]
                assert same(value[at : at + n], want), f"rank {self.rank}, {parts}: rows of chat {chat} have other bits in {key} than in a round of its own"
            at += n


def alone(ranks: list[Layer], number: int, want: Said) -> None:
    """The chat's eight rows by themselves, until all that the ranks tell each other is what they say themselves."""
    chat = ranks[0].chats[number]
    if chat.votes:
        for r in ranks:
            chat.others = {"sums": np.zeros((CARDS, ROWS, HIDDEN), HALF), "inner": np.zeros((CARDS, ROWS, 256 // CARDS), HALF), "gains": np.zeros((CARDS, ROWS), FLOAT),
                           "hidden": np.zeros((CARDS, ROWS, HIDDEN // CARDS), HALF)}
            r.run([(number, 0, ROWS)], 0, trial=True)
        for row in chat.votes:
            ours = np.stack([r.found[number, row] for r in ranks])
            assert (np.isfinite(ours).sum(0) == 1).all(), "a group whose score two cards have, or none"
            chat.votes[row] = Vote(np.nansum(ours, 0), chat.first + row)
    chat.others = {**told(mixed(chat.wide, chat.gains, want["parts"].sum(0), {k[4:]: v.get() for k, v in ranks[0].w.items() if k.startswith("mix_")})), "sums": want["parts"].astype(HALF)}
    for lap in range(4):
        said = []
        for r in ranks:
            r.new = not lap
            said.append(r.run([(number, 0, ROWS)], lap % 3))
        chat.others = {k: np.stack([s[k] for s in said]) for k in ("sums", "inner", "gains", "hidden")}
    alike(said)
    chat.full = said


def one_by_one(r: Layer, number: int) -> None:
    """The chat's rows in other rounds."""
    for rows in range(ROWS, 0, -1):  # from the same beginning
        r.check([(number, 0, rows)], r.run([(number, 0, rows)], rows % 3))
    for first in range(ROWS):  # one row at a time
        r.check([(number, first, 1)], r.run([(number, first, 1)], first % 3))
    for kept in (1, 3, ROWS):  # a round that begins with words the cache has
        r.check([(number, 0, ROWS)], r.run([(number, 0, ROWS)], kept % 3, kept))


def company(r: Layer, launches: int) -> set[tuple[int, int]]:
    """Any chats, with one to eight rows each and sixteen together, from any of their rows on."""
    dice, met = np.random.default_rng(7 + r.rank), set()
    for launch in range(launches):
        most, parts = int(dice.choice([ROWS, MOST])), []
        for c in dice.permutation(len(r.chats))[: int(dice.integers(1, len(r.chats) + 1))].tolist():
            first = int(dice.integers(0, ROWS))
            room = min(ROWS - first, most - sum(p[2] for p in parts))
            if room:
                parts.append((c, first, int(dice.integers(1, room + 1))))
        r.check(parts, r.run(parts, launch % 3))
        met.add((len(parts), sum(p[2] for p in parts)))
        if launch % 8 == 0:
            r.run(parts, launch % 3, blank=True)
    return met


def today(card: Card, old: Kind, r: Layer, number: int, matrix: Room) -> np.ndarray:
    """What the programs before this one make of a chat's round, from the same cache."""
    chat, place = r.chats[number], r.chats[number].first + np.arange(ROWS)
    room = lambda *shape, kind=HALF: Room(card, np.zeros(shape, kind))  # noqa: E731
    put = lambda a: Room(card, np.ascontiguousarray(a))  # noqa: E731
    projected, output, places = room(ROWS, COLUMNS), room(ROWS, VALUES), r.leaves * LEAF
    old.door("indexed_project", rank=r.rank, cards=CARDS, rows=ROWS, hidden=put(chat.x), matrix=matrix, projected=projected)()
    past = np.zeros((3, NARROW), HALF)
    past[: len(r.past[number][0])] = r.past[number][0]
    old.door("indexed_part", cards=CARDS, rows=ROWS, keep=ROWS, pages=len(chat.leaves), slots=places, first=put(np.array([chat.first], WORD)), places=put(chat.at(place).astype(WORD)), table=put(chat.leaves),
             projected=projected, **{k: r.w[k] for k in ("qnorm", "knorm", "iqnorm", "iknorm")},
             angles=put(np.stack([turns(place, chat.text.theta), turns(place - place % GROUP, chat.text.theta)], 1).astype(FLOAT)), past=put(past), history=room(ROWS, 3, NARROW),
             **{k: put(v) for k, v in r.cache.items()}, scores=room(ROWS, places // GROUP, kind=FLOAT), chosen=room(ROWS, CHOSEN, kind=WORD), sums=room(ROWS, 4608, kind=FLOAT), output=output)()
    card.wait()
    return output.get()


def main(libs: Path, capture: Path, folder: Path, oldlibs: Path | None) -> None:
    pack = Pack(folder / "rank0.hpk")
    w, mix = weights(pack, 3), mixer(pack, "layers.3.mlp_hyper_connection")
    text, card = Text(capture, w), Card(0)
    print(card.name, flush=True)
    kind, old = Kind(card, libs, "attention"), Kind(card, oldlibs, "attention") if oldlibs else None
    big = {k: Room(card, np.ascontiguousarray(w[k])) for k in ("matrix", "last")}
    rooms = {k: Room(card, v) for k, v in mix.items()}
    met: set[tuple[int, int]] = set()
    for few in (NEAR, FAR, BENT):
        chats = [Chat(text, *c) for c in few]
        leaves = np.random.default_rng(3).permutation(sum(-(-c.end // LEAF) for c in chats) + 3).astype(WORD)
        for c in chats:
            c.leaves, leaves = np.split(leaves, [-(-c.end // LEAF)])
        ranks = [Layer(card, kind, r, chats, w, rooms, big) for r in range(CARDS)]
        met |= suite(ranks, text, mix, big, old, card)
        for r in ranks:
            r.free()
    assert {n for n, _ in met} == set(range(1, CHATS + 1)) and {n for _, n in met} >= {1, ROWS, ROWS + 1, MOST}, "the dice left something out"
    print(f"PASS; {len(met)} different pairs of chats and rows stood side by side")


def suite(ranks: list[Layer], text: Text, mix: dict[str, np.ndarray], big: dict[str, Room], old: Kind | None, card: Card) -> set[tuple[int, int]]:
    chats = ranks[0].chats
    outputs = [c.output() for c in chats]
    if len(chats[0].lines) and chats[0].end == len(text.x):
        off = errors(outputs[0], text.said[-ROWS:])
        print("FP64 against Transformers' own: {:.3e} of the whole, largest {:.3e}".format(*off))
        assert off[0] < 5e-3, "FP64 has something else than Transformers"
    parts = lambda o: np.stack([o[:, own(r, VALUES)].astype(np.float64) @ text.w["last"][:, own(r, VALUES)].T for r in range(CARDS)])  # noqa: E731
    wants = [{"output": o, "parts": parts(o)} for o in outputs]
    given = [{k: v.copy() for k, v in r.cache.items()} for r in ranks]
    for c in range(len(chats)):
        alone(ranks, c, wants[c])
    print("four ranks alike", flush=True)
    for r in ranks:
        for c in range(len(chats)):
            one_by_one(r, c)
    print("a row has the same bits in every round of its chat", flush=True)
    met = set().union(*(company(r, 60) for r in ranks))
    print("and beside other chats", flush=True)
    for number, (chat, want) in enumerate(zip(chats, wants)):
        ours, line = np.concatenate([s["output"] for s in chat.full], 1), f"words {chat.first:6} to {chat.end - 1:6}{' ' * bool(chat.bent)}{chat.bent}:"
        if chat.votes:  # the groups that the program chose: are its scores right, and does it make of those groups what FP64 does?
            exact, had, may = (np.concatenate([of(row) for row in chat.votes]) for of in (chat.score, lambda row: chat.votes[row].scores, lambda row: chat.score(row, True)))
            assert errors(had, exact)[0] <= max(1.5 * errors(may, exact)[0], 2**-12), f"the scores are too far off: {errors(had, exact)[0]:.3e}"  # some have a handful of scores
            others = sum(CHOSEN - len(np.intersect1d(vote.taken, chat.chosen(row))) for row, vote in chat.votes.items()) / len(chat.votes)
            line += f" {others:.1f} of {CHOSEN} groups are not FP64's, {errors(ours, want['output'])[0]:.3e} with its own;"
            before, want["output"] = want["output"], chat.output(True)
            want["parts"] = parts(want["output"])
        a = errors(ours, want["output"])
        line += f" output error {a[0]:.3e} of the whole, largest {a[1]:.3e}"
        if old:
            theirs = np.concatenate([today(card, old, r, number, big["matrix"]) for r in ranks], 1)
            b, c = errors(theirs, before if chat.votes else want["output"]), errors(ours, before if chat.votes else want["output"])
            line += f" (the programs before: {b[0]:.3e}, {b[1]:.3e})"
            assert chat.bent or c[0] <= b[0] * 1.02, "the programs before this one are nearer"
        sums, after = np.stack([s["sums"] for s in chat.full]).astype(np.float64).sum(0), mixed(chat.wide, chat.gains, want["parts"].sum(0), mix)
        c, d = errors(sums, want["parts"].sum(0)), errors(chat.full[0]["all"], after["hidden"])
        print(f"{line}; sums {c[0]:.3e}, hidden rows {d[0]:.3e}", flush=True)
        assert a[0] <= rounded(want["output"]), "the output is too far off"
        # The cards' sums partly cancel: so what rounding costs is taken from FP64 with the same roundings, in front of the last matrix, behind it, and
        # behind the mixer.
        halved = parts(want["output"].astype(HALF)).astype(HALF).astype(np.float64).sum(0)
        most = 1.5 * errors(halved, want["parts"].sum(0))[0], 1.5 * errors(mixed(chat.wide, chat.gains, halved, mix)["hidden"].astype(HALF), after["hidden"])[0]
        assert c[0] <= most[0] and d[0] <= most[1], f"the sums or the next rows are too far off: they may be by {most[0]:.3e}, {most[1]:.3e}"
    for r, first in zip(ranks, given):  # what FP64 has, rounded once, was there before the rounds wrote
        for k, exact in (("keys", lambda c: c.keys[:, r.rank // 2]), ("values", lambda c: c.values[:, r.rank // 2]), ("index", lambda c: c.index)):
            where = [c.at(np.arange(c.first, c.end)) if k != "index" else c.at(np.arange(c.first // GROUP, c.end // GROUP) * GROUP) // GROUP for c in chats]
            want = np.concatenate([exact(c)[c.first :] if k != "index" else exact(c)[c.first // GROUP :] for c in chats])
            off = errors(r.cache[k][np.concatenate(where)], want)[0]
            assert off <= rounded(want), f"rank {r.rank}: the {k} are too far off: {off:.3e}"
        for room in (*r.w.values(), r.before, r.letters):
            room.get()
    return met


def times(capture: Path, folder: Path, layers: int, specs: list[str]) -> None:
    card, pack = Card(0), Pack(folder / "rank0.hpk")
    text = Text(capture, weights(pack, 3))
    room = lambda *shape, kind=FLOAT: Room(card, np.zeros(shape, kind))  # noqa: E731
    put = lambda a: Room(card, np.ascontiguousarray(a))  # noqa: E731
    numbers = range(3, 4 * layers, 4)
    each = [{k: put(v) for k, v in weights(pack, i).items()} for i in numbers]
    mixes = [{f"mix_{k}": Room(card, v) for k, v in mixer(pack, f"layers.{i}.mlp_hyper_connection").items()} for i in numbers]
    forms = [(n, Path(libs), *(int(v) for v in form.replace("@", "x").split("x"))) for n, libs, form in ((n, *(rest + ":1x8@1000").split(":")[:2]) for n, _, rest in (spec.partition("=") for spec in specs))]
    # Every form has chats of its own length, all of them in one cache a layer.
    chats = {(c, first): Chat(text, 13 * c, first) for _, _, many, _, first in forms for c in range(many)}
    leaves = np.random.default_rng(3).permutation(sum(-(-c.end // LEAF) for c in chats.values())).astype(WORD)
    for c in chats.values():
        c.leaves, leaves = np.split(leaves, [-(-c.end // LEAF)])
    size = max(int(c.leaves.max()) + 1 for c in chats.values()) * LEAF
    cache = {"keys": np.zeros((size, WIDE), HALF), "values": np.zeros((size, WIDE), HALF), "index": np.zeros((size // GROUP, NARROW), HALF)}
    for c in chats.values():
        words, groups = np.arange(c.end), np.arange(c.end // GROUP)
        cache["keys"][c.at(words)], cache["values"][c.at(words)], cache["index"][c.at(groups * GROUP) // GROUP] = c.keys[:, 0], c.values[:, 0], c.index
    caches = [{k: Room(card, v) for k, v in cache.items()} for _ in numbers]
    letter, x = Letters(max(len(c.leaves) for c in chats.values())), np.concatenate([text.x] * 2)[:MOST]
    hidden, mixed_, state, post = put(x), room(MOST, HIDDEN, kind=HALF), room(256, kind=np.uint8), room(POST.itemsize, kind=np.uint8)
    posts, wide, gains = {f"post{k}": post.at + k * LETTER.itemsize for k in range(CARDS)}, room(MOST, STREAMS, HIDDEN), room(MOST, STREAMS)
    far = {f"far{k}": room(CHOICE.itemsize, kind=np.uint8) for k in range(CARDS)}
    mix_work, work, before, history = room(MIX.itemsize // 4), room(WORK.itemsize // 4, kind=np.uint32), room(SLOTS, 3, NARROW, kind=HALF), room(SLOTS, ROWS, 3, NARROW, kind=HALF)
    old = {"projected": room(ROWS, COLUMNS, kind=HALF), "output": room(ROWS, VALUES, kind=HALF), "scores": room(ROWS, size // GROUP), "chosen": room(ROWS, CHOSEN, kind=WORD), "sums": room(ROWS, 4608)}
    labels, rounds, laps, held = [], [], [], []
    for name, libs, many, n, first in forms:
        kind, line, these = Kind(card, libs, "attention"), [], [chats[c, first] for c in range(many)]
        letters = np.zeros((SLOTS, letter.stride), np.uint8)
        for slot, c in enumerate(these):
            place = c.first + np.arange(n)
            letter.write(letters[slot], c, c.first, c.at(place), np.stack([turns(place, text.theta), turns(place - place % GROUP, text.theta)], 1))
        held.append(Room(card, letters))
        for w, m, there in zip(each, mixes, caches):
            if name.startswith("old"):
                line.append(kind.door("indexed_project", rank=0, cards=CARDS, rows=n, hidden=hidden, matrix=w["matrix"], projected=old["projected"]))
                for slot, c in enumerate(these):
                    at = held[-1].at + slot * letter.stride
                    line.append(kind.door("indexed_part", cards=CARDS, rows=n, keep=n, pages=len(c.leaves), slots=size, first=at + letter.first, places=at + letter.places, table=at + letter.table, angles=at + letter.angles,
                                          past=before, history=history, **{k: w[k] for k in ("qnorm", "knorm", "iqnorm", "iknorm")}, **there, **old))
                continue
            most = ROWS if n * many <= ROWS else MOST
            for begin in range(0, many, most // n):
                slots = list(range(begin, min(begin + most // n, many)))
                full = lambda a: tuple(a) + (0,) * (CHATS - len(a))  # noqa: E731
                line.append(kind.door("qwen_heads", rank=0, rows=n * len(slots), slots=SLOTS, which=full(slots), counts=full([n] * len(slots)), room=size, stride=letter.stride, first=letter.first, places=letter.places,
                                      angles=letter.angles, table=letter.table, state=state, hidden=hidden, letters=held[-1], past=before, history=history, wide=wide, gains=gains, mixed=mixed_, mix_work=mix_work, work=work,
                                      **there, **posts, **far, **w, **m))
        labels.append(f"{name} {many}x{n}@{first}"), rounds.append(record(card, line))
    for turn in range(17):
        row = []
        for go in rounds:
            card.wait()
            time.sleep(0.008)  # as in a round of the engine the card rests between two launches of this part
            row.append(card.microseconds(go, 1) / layers)
        laps.append(row)
    laps = np.array(laps[1:])
    for i, name in enumerate(labels):
        off = laps[:, i] - laps[:, 0]
        print(f"{name:24} {np.median(laps[:, i]):7.2f} us a layer" + (f"   {np.median(laps[:, i]) - np.median(laps[:, 0]):+.2f} (laps {off.min():+.2f} to {off.max():+.2f})" if i else ""), flush=True)
    assert not state.get().any(), "a fault"


def rows(capture: Path, folder: Path) -> None:
    matrix = np.array(weights(Pack(folder / "rank0.hpk"), 3)["matrix"], np.float64)
    seen = np.fromfile(capture / "attention_indexed.projected.in", HALF).reshape(-1, 9856).astype(np.float64)
    np.linalg.solve(matrix.T @ matrix, matrix.T @ seen.T).T.astype(HALF).tofile(capture / "attention_indexed.hidden.in")


if __name__ == "__main__":
    if sys.argv[4:5] == ["--rows"]:
        rows(Path(sys.argv[2]), Path(sys.argv[3]))
        sys.exit()
    if sys.argv[4:5] == ["--times"]:
        times(Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[5]), sys.argv[6:])
        sys.exit()
    main(*(Path(p) for p in sys.argv[1:4]), Path(sys.argv[4]) if len(sys.argv) > 4 else None)
