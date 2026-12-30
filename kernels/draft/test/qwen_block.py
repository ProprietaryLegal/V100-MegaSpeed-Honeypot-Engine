# SPDX-License-Identifier: Apache-2.0
"""qwen_block.py LIBS STATES PACKS [--planes DIR | --fp16]: the five layers of Qwen4's drafter in one launch on each of four cards, on real weights and real chats.
qwen_block.py - STATES PACKS --times NAME=LIBS[:CHATSxROWS]...: how long, on a V100; one chat of eight rows if nothing is said.
The block gets L4_16 weights, prepared here or by qwen_narrow.py --prepare. Use --fp16 for the earlier launch, or names beginning with old for it in a mixed timing.

STATES is what incoai_replay.py --states writes: for eight places in recorded chats of 7 to 1,482 words the last word, the keys and values of all words before it, and what the
launches before this one made of the eight rows. PACKS holds the four cards' packs with the drafter in them.
One card plays the four ranks one after the other. What the others tell a rank is there before it starts: at first nothing but zeros, then what they said the last time, until nobody says
anything new. That takes as many laps as there are sums that go from card to card, and what is left is what four cards would have said at once.
The rows are held against FP64 worked out here from the packs' planes: they may be off by no more than those of the launches before. All cards get the same bits. A chat's rows have the same bits
alone, beside other chats, in every slot, and with fewer rows behind them. A chat that is longer than its ring gets the words of a shorter one again, turned to where they stand now. What no row
may see is no number: other words of the ring, the slots of other chats, the table of the words. Nothing else is written, and every letter is made empty again."""
from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass, replace
from functools import cache
from pathlib import Path

import numpy as np

KERNELS = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(KERNELS / p) for p in ("test", "links/tests", "experts/test")]
from card import Card, Kind, Room  # noqa: E402
from qwen_letters import CARDS, FLOAT, HALF, HIDDEN, MOST, errors, same  # noqa: E402
from qwen_moe import Pack, record  # noqa: E402

LAYERS, HALVES, SLOTS, WINDOW, NARROW, MASK, WORDS = 5, 10, 2056, 2048, 128, 248077, 248320
SHARES, TEAM = 64, 64
PAGE = 985088  # bytes for every eight rows
FOUND = np.dtype([("sums", FLOAT, (MOST, 4, SHARES + 1, NARROW)), ("about", FLOAT, (MOST, 4, SHARES + 1, 2))])
WORK = np.dtype([("turn", np.uint32), ("through", np.uint32), ("left", np.uint32, 2), ("spare", np.uint32, 60), ("pages", np.uint8, (2, 2 * PAGE)), ("found", FOUND)])
SUMS = (HALVES, CARDS, MOST, HIDDEN)
assert WORK.itemsize == 6103808
# A sheet as the door may find one: its places are its caller's.
ROOT, EXTRA, ANCHOR, TURNS, RING, STRIDE = 16, 4, 32, 256, 8192, 8192 + LAYERS * 2 * SLOTS * 2 * NARROW * 2
ANSWERED = 48  # bytes of a slot's answer


@dataclass(frozen=True)
class Drafter:
    """The planes of all four cards together, as halves."""

    packs: tuple[Pack, ...]

    @classmethod
    def read(cls, folder: Path) -> Drafter:
        packs = tuple(Pack(folder / f"rank{r}.hpk") for r in range(CARDS))
        assert [(p.rank, p.cards) for p in packs] == [(r, CARDS) for r in range(CARDS)]
        return cls(packs)

    def whole(self, layer: int, name: str) -> np.ndarray:
        name = f"dflash2.layers.{layer}.{name}"
        parts = [p.half(name) for p in self.packs]
        return np.concatenate(parts) if name.split(".")[-2] in ("q_proj", "o_proj", "gate_proj", "up_proj", "down_proj") else parts[0]

    def norm(self, half: int) -> np.ndarray:
        """In front of this half layer, or behind the last."""
        if half == HALVES:
            return self.packs[0].half("dflash2.norm.weight")
        return self.whole(half // 2, ("input_layernorm.weight", "post_attention_layernorm.weight")[half % 2])

    def plane(self, rank: int) -> np.ndarray:
        """What the launch gets: the pack's own planes one behind the other, but the output and the down matrix by this card's columns."""
        names = [n for n in self.packs[rank].tensors if n.startswith("dflash2.layers.")] + ["dflash2.norm.weight"]
        plane = self.packs[rank].run(names).copy()
        start = self.packs[rank].tensors[names[0]]["offset"]
        for layer in range(LAYERS):
            for name in ("self_attn.o_proj.weight", "mlp.down_proj.weight"):
                t = self.packs[rank].tensors[f"dflash2.layers.{layer}.{name}"]
                matrix = np.split(self.whole(layer, name), CARDS, 1)[rank]
                assert matrix.nbytes == t["bytes"]
                plane[t["offset"] - start :][: t["bytes"]] = np.ascontiguousarray(matrix).view(np.uint8).reshape(-1)
        return plane


@dataclass(frozen=True)
class Packed(Drafter):
    folder: Path | None = None

    @cache
    def whole(self, layer: int, name: str) -> np.ndarray:
        """For FP64, quantize whole matrices independently of the four packed planes."""
        from incoai_narrow import Format, pack_matrix, restore
        from qwen_narrow import GATE, UP

        weight = super().whole(layer, name)
        if name.removesuffix(".weight") in GATE + UP:
            return restore(pack_matrix(weight, Format.L4_16))
        return weight

    def plane(self, rank: int) -> np.ndarray:
        from qwen_narrow import read

        # Turn the original columns before quantizing, exactly once.
        return read(Drafter(self.packs), rank, self.folder)[1]


def turns(at: np.ndarray) -> np.ndarray:
    phase = at[:, None] / 1e7 ** (np.arange(NARROW // 2) / (NARROW // 2))
    return np.stack((np.cos(phase), np.sin(phase)), 1)  # [place][2][64]


def turned(x: np.ndarray, by: np.ndarray) -> np.ndarray:
    """`x`: [word][head][128]."""
    a, b = np.split(x, 2, -1)
    cosine, sine = by[:, None, 0], by[:, None, 1]
    return np.concatenate((a * cosine - b * sine, b * cosine + a * sine), -1)


@dataclass(frozen=True)
class Chat:
    end: int  # words before the block
    word: int
    row: np.ndarray  # of the table
    first: int  # word whose keys and values come first
    keys: np.ndarray  # [layer][word][256]
    values: np.ndarray

    def longer(self, end: int) -> Chat:
        """The same words again and again, up to there."""
        first = max(0, end - WINDOW)
        at = np.arange(first, end)
        of = self.end - 1 - (end - 1 - at) % self.end
        by = turns((at - of).astype(np.float64))
        keys = np.stack([turned(k[of].reshape(-1, 2, NARROW).astype(np.float64), by).reshape(-1, 2 * NARROW).astype(HALF) for k in self.keys])
        return replace(self, end=end, first=first, keys=keys, values=self.values[:, of])

    def sheet(self, extra: int | None) -> np.ndarray:
        """As the round before has left it, with `extra` of its guesses right; None if there were none."""
        out = np.full(STRIDE // 2, np.nan, HALF)
        said, extra = extra is not None, extra or 0
        for at, value in ((ROOT, self.end - extra), (EXTRA, extra if said else 3), (ANCHOR, self.word if said else 77)):
            out[at // 2 :][:2] = np.array([value], np.int32).view(HALF)
        out[TURNS // 2 :][: 15 * NARROW * 2] = turns(np.arange(self.end - extra, self.end - extra + 15).astype(np.float64)).astype(FLOAT).view(HALF).reshape(-1)
        ring = out[RING // 2 :].reshape(LAYERS, 2, SLOTS, 2 * NARROW)
        at = np.arange(max(self.first, self.end - WINDOW), self.end)
        for which, of in enumerate((self.keys, self.values)):
            ring[:, which, at % SLOTS] = of[:, at - self.first]
        return out


def unit(x: np.ndarray) -> np.ndarray:
    return x / np.sqrt((x**2).mean(-1, keepdims=True) + 1e-6)


def exact(w: Drafter, chat: Chat, mask: np.ndarray, rows: int = 8) -> dict[str, np.ndarray]:
    """The block in FP64: its rows as they come out, and the streams in front of every half layer."""
    f = lambda *name: w.whole(*name).astype(np.float64)  # noqa: E731
    past = np.stack([chat.row] + [mask] * (rows - 1)).astype(np.float64)
    x, streams = unit(past) * w.norm(0), [past]
    own = turns(np.arange(chat.end, chat.end + rows).astype(np.float64))
    at = np.arange(chat.first, chat.end)
    sees = np.concatenate((at[None] > chat.end + np.arange(rows)[:, None] - WINDOW, np.tri(rows, dtype=bool)), 1)
    for half in range(HALVES):
        layer, kind = half // 2, ("attention", "mlp")[half % 2]
        base = f(layer, f"{kind}_conv.base_kernel").reshape(4, HIDDEN)
        delta = (x @ f(layer, f"{kind}_conv.kernel_projection.weight").T).reshape(rows, 4, 128).repeat(16, -1)

        def filtered(x: np.ndarray, tap: int) -> np.ndarray:
            y = (base[tap] + delta[:, tap]) * x
            y[1:] += (base[tap + 1] + delta[1:, tap + 1]) * x[:-1]
            return y

        x = filtered(x, 0)
        if half % 2:
            gate = x @ f(layer, "mlp.gate_proj.weight").T
            x = gate / (1 + np.exp(-gate)) * (x @ f(layer, "mlp.up_proj.weight").T) @ f(layer, "mlp.down_proj.weight").T
        else:
            q, k, v = ((x @ f(layer, f"self_attn.{n}_proj.weight").T).reshape(rows, -1, NARROW) for n in "qkv")
            q, k = (turned(unit(a) * f(layer, f"self_attn.{n}_norm.weight"), own) for a, n in ((q, "q"), (k, "k")))
            keys, values = (np.concatenate((ring[layer].reshape(-1, 2, NARROW).astype(np.float64), new)) for ring, new in ((chat.keys, k), (chat.values, v)))
            scores = np.einsum("rhc,whc->rhw", q, keys.repeat(8, 1)) / np.sqrt(NARROW)
            scores = np.where(sees[:, None], scores, -np.inf)
            share = np.exp(scores - scores.max(-1, keepdims=True))
            x = np.einsum("rhw,whc->rhc", share / share.sum(-1, keepdims=True), values.repeat(8, 1)).reshape(rows, HIDDEN) @ f(layer, "self_attn.o_proj.weight").T
        past = past + filtered(x, 2)
        streams.append(past)
        x = unit(past) * w.norm(half + 1)
    return {"rows": x, "streams": np.stack(streams)}


class Rank:
    def __init__(self, card: Card, kind: Kind, rank: int, plane: np.ndarray, table: Room, slots: int) -> None:
        self.card, self.kind, self.rank, self.table, self.slots = card, kind, rank, table, slots
        self.plane, self.sheets, self.answers = Room(card, plane), Room(card, np.zeros((slots, STRIDE), np.uint8)), Room(card, np.zeros((slots, ANSWERED // 4), np.int32))
        self.posts = [Room(card, np.zeros(SUMS, HALF)) for _ in range(CARDS)]
        self.work, self.state = Room(card, np.zeros(WORK.itemsize, np.uint8)), Room(card, np.zeros(256, np.uint8))

    def go(self, which: list[int], guessed: list[int], block: int, said: np.ndarray, turn: int) -> tuple[np.ndarray, np.ndarray]:
        """One launch. `said`: the shares of all sums as all ranks said them. Gives this one's, and the rows."""
        rows = len(which) * block
        mine = np.zeros(SUMS, HALF)
        mine[:, :, :rows] = said[:, :, :rows]
        mine[:, self.rank] = 0
        for k, post in enumerate(self.posts):
            post.put(mine if k == self.rank else np.zeros(SUMS, HALF))
        work = np.zeros(1, WORK)
        work["turn"] = turn
        left = PAGE * (1 + (turn + rows) % 3 % 2)  # what the turn before has left, of eight rows or of sixteen
        work["pages"][0, 1 - turn % 2, :left], work["left"][0, 1 - turn % 2] = 3, left
        self.work.put(work.view(np.uint8))
        out = Room(self.card, np.full((rows, HIDDEN), 7, HALF))
        eight = lambda some: tuple(some + [0] * (8 - len(some)))  # noqa: E731
        self.kind.door("qwen_block", rank=self.rank, rows=rows, block=block, slots=self.slots, which=eight(which), guessed=eight(guessed), answered=ANSWERED, stride=STRIDE, root=ROOT, extra=EXTRA,
                       anchor=ANCHOR, turns=TURNS, ring=RING, state=self.state, work=self.work, embed=self.table, layers=self.plane, sheets=self.sheets, answers=self.answers, output=out,
                       **{f"post{k}": p for k, p in enumerate(self.posts)})()
        self.card.wait()
        assert not self.state.get().any(), f"rank {self.rank}: a fault {self.state.get()[:4]}"
        posts, work = [p.get() for p in self.posts], self.work.get().view(WORK)[0]
        told = posts[(self.rank + 1) % CARDS][:, self.rank]
        for k, post in enumerate(posts):
            want = np.zeros(SUMS, HALF)
            if k != self.rank:
                want[:, self.rank] = told
            assert same(post, want), f"rank {self.rank}: the post of card {k}"
        assert not told[:, rows:].any() and told[:, :rows].view(np.uint32).all(), "a word is missing"
        assert (work["turn"], work["through"]) == (turn + 1, 0) and not work["spare"].any(), "the counts"
        assert (work["left"][turn % 2], work["left"][1 - turn % 2]) == (PAGE * (1 + (rows > 8)), 0) and not work["pages"][turn % 2, PAGE * (1 + (rows > 8)) :].any(), "what this turn leaves"
        assert not work["pages"][1 - turn % 2].tobytes().strip(b"\0") and not work["found"].tobytes().strip(b"\0"), "a letter of an earlier turn or a share of the words is still there"
        rows_out = out.get()
        out.free()
        return told, rows_out


def deal(ranks: list[Rank], chats: list[Chat], slots: list[int], extras: list[int | None]) -> np.ndarray:
    """Give every rank the same sheets and answers."""
    sheets, answers = np.full((ranks[0].slots, STRIDE // 2), np.nan, HALF), np.full((ranks[0].slots, ANSWERED // 4), 99, np.int32)
    for chat, slot, extra in zip(chats, slots, extras, strict=True):
        sheets[slot] = chat.sheet(extra)
        if extra is None:
            answers[slot, 0] = chat.word
    for r in ranks:
        r.sheets.put(sheets.view(np.uint8))
        r.answers.put(answers)
    return sheets


def settled(ranks: list[Rank], chats: list[Chat], block: int, slots: list[int], extras: list[int | None]) -> tuple[np.ndarray, np.ndarray]:
    """The final rows and the ten half layers' shares as each rank sent them."""
    sheets = deal(ranks, chats, slots, extras)
    said = np.zeros(SUMS, HALF)
    said.view(np.uint32)[:] = 0x80008000
    for lap in range(HALVES + 1):  # each settles one sum more
        new, rows = zip(*(r.go(slots, [int(e is not None) for e in extras], block, said, 6 + lap) for r in ranks))
        new = np.stack(new, 1)
        new[:, :, len(chats) * block :] = said[:, :, len(chats) * block :]
        if same(new, said):
            break
        said = new
    else:
        raise AssertionError("more laps than sums, and still somebody says something new")
    assert all(same(r, rows[0]) for r in rows), "the four cards do not have the same"
    assert same(ranks[0].sheets.get(), sheets), "a sheet was written"
    return rows[0], said


def played(ranks: list[Rank], chats: list[Chat], block: int, slots: list[int], extras: list[int | None]) -> np.ndarray:
    """The rows that all four cards get."""
    return settled(ranks, chats, block, slots, extras)[0]


def fresh(card: Card, libs: Path, w: Drafter, chats: list[Chat], mask: np.ndarray) -> list[Rank]:
    table = np.full((WORDS, HIDDEN), np.nan, HALF)
    table[MASK] = mask
    for chat in chats:
        if chat.word >= 0:
            table[chat.word] = chat.row
    kind, table = Kind(card, libs, "draft"), Room(card, table)
    return [Rank(card, kind, r, w.plane(r), table, 9) for r in range(CARDS)]


def edged(chat: Chat) -> Chat:
    """The words that only the first rows still see are the ones that all rows look for."""
    keys, values = chat.keys.copy(), chat.values.copy()
    first = max(0, chat.end - WINDOW) - chat.first
    keys[:, first : first + 9] = 4 * chat.keys[:, -1:]
    values[:, first : first + 9] = 3 * chat.values[:, first : first + 9][:, ::-1]
    return replace(chat, keys=keys, values=values)


def main(libs: Path, states: Path, packs: Path, fp16: bool = False, folder: Path | None = None) -> None:
    original, s = Drafter.read(packs), np.load(states)
    w = original if fp16 else Packed(original.packs, folder)
    mask = s["mask"]
    chats = [Chat(int(e), int(n), row, 0, k[:, :e], v[:, :e]) for e, n, row, k, v in zip(s["ends"], s["words"], s["rows"], s["keys"], s["values"])]
    card = Card(0)
    print(card.name, "FP16" if fp16 else "L4_16", flush=True)
    ranks = fresh(card, libs, w, chats, mask)

    def alone(chat: Chat, slot: int, extra: int | None, what: str) -> tuple[np.ndarray, np.ndarray, float]:
        rows = played(ranks, [chat], 8, [slot], [extra])
        want = exact(w, chat, mask)
        assert np.isfinite(rows).all(), f"{what}: not a number"
        return rows, want["rows"], errors(rows, want["rows"])[0]

    known, mine, single = [], [], []
    for i, chat in enumerate(chats):
        rows, want, off = alone(chat, i % 9, (None, *range(8))[i], f"{chat.end} words")
        # The recorded single launches used the original FP16 weights.
        recorded = want if fp16 else exact(original, chat, mask)["rows"]
        known.append((chat, rows)), mine.append(off), single.append(errors(s["hidden"][i], recorded)[0])
        print(f"{chat.end} words before the block: off by {off:.3e} of the whole, the single launches {single[-1]:.3e}", flush=True)
    whole = np.array(single) < .05  # in one of these chats a sum of the single launches is more than a half can hold
    a, b = (float(np.sqrt((np.array(x)[whole] ** 2).mean())) for x in (mine, single))
    print(f"all together, without the {int((~whole).sum())} that the single launches cannot hold: {a:.3e}, theirs {b:.3e}")
    assert a <= 1.02 * b and max(mine) < 1.2 * max(np.array(single)[whole]), "larger errors than the single launches"

    # Chats at whose ends the ring is just full, begins again, and has begun again many times; some of one and two words; some whose words at the edge of what a row may see weigh most; and one
    # whose last word is none.
    long = [chats[4 + i % 4].longer(end) for i, end in enumerate((2048, 2049, 2055, 2056, 2057, 4103, 100_003, 1_000_000))]
    more = [*long, edged(long[1]), edged(long[5]), edged(chats[2].longer(2047)), replace(chats[5], word=-1, row=np.zeros_like(mask)), *(chats[1].longer(n) for n in (2, 1))]
    for i, chat in enumerate(more):
        rows, _, off = alone(chat, (3 * i + 1) % 9, min((5 * i + 2) % 8, chat.end) if i % 6 else None, f"{chat.end} words")
        known.append((chat, rows))
        # Of keys four times as long the scores are off by four times as much; a word that a row must not see, or misses, would be the most of it. Behind a single word one channel grows to
        # 2.8 million, and of what it has to lose again the rounding of the streams leaves a part.
        assert off < (.3 if chat.end == 1 else .02 if len(long) <= i < len(long) + 3 else 1.3 * max(mine)), f"{chat.end} words: off by {off:.3e}"
    print(f"right: {len(more)} chats of 1 to 1,000,000 words", flush=True)

    seen = 0
    for count, block in ((1, 2), (1, 3), (1, 4), (1, 5), (1, 6), (1, 7), (2, 8), (2, 8), (2, 8), (2, 7), (2, 5), (3, 5), (3, 4), (4, 4), (4, 4), (5, 3), (4, 2), (8, 2), (8, 2)):
        some = [known[(seen + 5 * i) % len(known)] for i in range(count)]
        slots = [(seen + 7 * i) % 9 for i in range(count)]
        rows = played(ranks, [chat for chat, _ in some], block, slots, [min((seen + 3 * i) % 8, chat.end) if (seen + i) % 5 else None for i, (chat, _) in enumerate(some)])
        for i, (chat, want) in enumerate(some):
            assert same(rows[i * block :][:block], want[:block]), f"{count} chats of {block} rows: the chat of {chat.end} words has other bits than alone"
        seen += count
    print("right: a chat's rows have the same bits in company and with fewer rows behind them")
    print("PASS")


def times(states: Path, packs: Path, specs: list[str], fp16: bool = False, folder: Path | None = None) -> None:
    """The card is told its own words as those of the three others: so nobody is late, and what is missing is the way from card to card."""
    card, w, s = Card(0), Drafter.read(packs), np.load(states)
    chats = [Chat(int(e), int(n), row, 0, k[:, :e], v[:, :e]).longer(3000) for e, n, row, k, v in zip(s["ends"], s["words"], s["rows"], s["keys"], s["values"])]
    table = np.zeros((WORDS, HIDDEN), HALF)
    table[MASK] = s["mask"]
    for chat in chats:
        table[chat.word] = chat.row
    has = {"embed": Room(card, table), "sheets": Room(card, np.stack([c.sheet(3) for c in chats]).view(np.uint8)), "state": Room(card, np.zeros(256, np.uint8)),
           "answers": Room(card, np.zeros((len(chats), ANSWERED), np.uint8)), "work": Room(card, np.zeros(WORK.itemsize, np.uint8)), "output": Room(card, np.zeros((MOST, HIDDEN), HALF))}
    one = MOST * HIDDEN * 2
    post = Room(card, np.zeros((HALVES * CARDS + CARDS) * one, np.uint8))
    labels, goes = [], []
    layers: dict[bool, Room] = {}
    for spec in specs:
        name, _, rest = spec.partition("=")
        original = fp16 or name.startswith("old")
        if original not in layers:
            layers[original] = Room(card, (w if original else Packed(w.packs, folder)).plane(0))
        libs, _, shape = rest.partition(":")
        count, block = (int(v) for v in (shape or "1x8").split("x"))
        kind = Kind(card, Path(libs), "draft")
        line = [kind.door("qwen_block", rank=0, rows=count * block, block=block, slots=len(chats), which=tuple(range(count)) + (0,) * (8 - count), guessed=(1,) * 8, answered=ANSWERED, stride=STRIDE, root=ROOT, extra=EXTRA, anchor=ANCHOR,
                          turns=TURNS, ring=RING, layers=layers[original], **has, **{f"post{k}": post.at + k * one for k in range(CARDS)})]
        labels.append(f"{name} {'FP16' if original else 'L4_16'} {count}x{block}"), goes.append(record(card, line))
    laps = []
    for _ in range(17):
        row = []
        for go in goes:
            card.wait()
            time.sleep(0.008)
            row.append(card.microseconds(go, 1))
        laps.append(row)
    laps = np.array(laps[1:])
    for i, name in enumerate(labels):
        print(f"{name:20} {np.median(laps[:, i]):7.1f} us ({laps[:, i].min():.1f} to {laps[:, i].max():.1f})", flush=True)
    assert not has["state"].get().any(), "a fault"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("libs", type=Path)
    parser.add_argument("states", type=Path)
    parser.add_argument("packs", type=Path)
    parser.add_argument("--times", nargs="+", metavar="NAME=LIBS[:CHATSxROWS]")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--fp16", action="store_true")
    mode.add_argument("--planes", type=Path, metavar="DIR")
    args = parser.parse_args()
    if args.times:
        times(args.states, args.packs, args.times, args.fp16, args.planes)
    else:
        main(args.libs, args.states, args.packs, args.fp16, args.planes)
