# SPDX-License-Identifier: Apache-2.0
"""qwen_delta_test.py LIBS CAPTURE PACKS [OLDLIBS]: all of a state layer before its experts in one launch, on real weights, rows and real states.
qwen_delta_test.py - CAPTURE PACKS --times LAYERS NAME=LIBS[:ROUND]...: how long, on a V100. ROUND: chats x rows of each, 1x8 if not named.

CAPTURE holds the Transformers states of layer 1 behind 129 words (crates/qwen4/tests/capture.py), PACKS the four cards' packs. Each eight rows
of them, with the state that all before them make in FP64, stand for a chat: the last eight for the first. One card plays the four ranks one
after the other (links/tests/qwen_letters.py). What the layer puts out for the first chat and the state behind every row are held against FP64:
they may be off by little more than one rounding to halves, and by no more than the programs before this one, if OLDLIBS has those. Then the
rows come in other rounds, alone and beside other chats, up to sixteen in a launch: a row has the same bits in all of them, and so has the
state, whether a launch brings in one row, some or all, or the program that settles the states before a pass that reads; and no launch touches
a chat that has no row in it.
--times: over so many layers, recorded as the engine records a round, by turns with other libraries of this program or, for a name that begins
with "old", with the programs before it, which end where the last matrix begins. The card is told its own words as those of the three others."""
from __future__ import annotations

import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

KERNELS = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(KERNELS / p) for p in ("test", "links/tests", "experts/test")]
from card import Card, Kind, Room  # noqa: E402
from qwen_letters import CARDS, FLOAT, HALF, HIDDEN, LETTER, MOST, POST, ROWS, STREAMS, WORK as MIX, Rank, Said, alike, errors, mixed, rounded, same, sigmoid, told  # noqa: E402
from qwen_moe import Pack, mixer, record, silu  # noqa: E402

WIDE, PAST = 128, 3
HEADS, VALUES, KEYS, MIXED = 32 // CARDS, 4096 // CARDS, 2048 // CARDS, 8192 // CARDS
TAPE = np.dtype([("window", HALF, (PAST + ROWS, MIXED)), ("keys", FLOAT, (ROWS, KEYS)), ("rises", FLOAT, (ROWS, VALUES)), ("stays", FLOAT, (ROWS, HEADS))])
PAGE = np.dtype([("mixed", FLOAT, (MOST, MIXED)), ("gates", FLOAT, (2, MOST, HEADS)), ("opened", FLOAT, (MOST, VALUES)), ("squares", FLOAT, (MOST, HEADS, 32)), ("output", HALF, (MOST, VALUES))])
WORK = np.dtype([("page", np.uint32), ("next", np.uint32), ("through", np.uint32), ("spare", np.uint32, 61), ("pages", PAGE, 2)])
assert TAPE.itemsize == 94464 and WORK.itemsize == 493824
FRESH, CHATS, SLOTS = 32, 8, 9
STRIDE = 2 * TAPE.itemsize + 4096  # from a slot's tapes to the next one's; between them something else
PLACES = [3, 0, 8, 5, 1, 7, 2, 6]  # the chats' slots; the ninth is nobody's
Part = tuple[int, int, int, int]  # of a launch: a chat, its first row, how many, and the word that says how it begins


def weights(pack: Pack, layer: int) -> dict[str, np.ndarray]:
    of, p = f"layers.{layer}.linear_attn.", pack
    matrix = p.run([f"{of}in_proj_{n}.weight" for n in ("qkv", "z", "b", "a")]).view(HALF).reshape(-1, HIDDEN)
    return {"matrix": matrix, "last": p.half(of + "out_proj.weight"), "conv": p.half(of + "conv1d.weight").reshape(-1, PAST + 1), "decay": p.half(of + "A_log"),
            "bias": p.half(of + "dt_bias"), "norm": p.half(of + "norm.weight")}


def whole(x: np.ndarray, past: np.ndarray, state: np.ndarray, weigh: dict[str, np.ndarray], behind: range | None = None) -> dict[str, np.ndarray]:
    """The layer in FP64, all heads. `behind`: how many rows the states given back have seen; all counts, if none are named."""
    w = {k: v.astype(np.float64) for k, v in weigh.items()}
    raw = x.astype(np.float64) @ w["matrix"].T
    window = np.concatenate([past.astype(np.float64), raw[:, :8192]])
    seen = silu(np.stack([(window[r : r + PAST + 1] * w["conv"].T).sum(0) for r in range(len(x))]))
    of_heads = lambda a: a.reshape(len(x), -1, WIDE)  # noqa: E731
    normed = lambda a: a / np.sqrt((a**2).sum(-1, keepdims=True) + 1e-6)  # noqa: E731
    query, key, value, gate = normed(of_heads(seen[:, :2048])), normed(of_heads(seen[:, 2048:4096])), of_heads(seen[:, 4096:]), sigmoid(of_heads(raw[:, 8192:12288]))
    comes, stays = sigmoid(raw[:, 12288:12320]), np.exp(-np.exp(w["decay"]) * np.logaddexp(0, raw[:, 12320:] + w["bias"]))
    state, states, output = state.astype(np.float64), {0: state.astype(np.float64)}, []
    for r in range(len(x)):
        k, q = np.repeat(key[r], 2, 0), np.repeat(query[r], 2, 0)
        rise = (value[r] - stays[r][:, None] * np.einsum("hk,hkv->hv", k, state)) * comes[r][:, None]
        state = stays[r][:, None, None] * state + k[:, :, None] * rise[:, None]
        if behind is None or r + 1 in behind:
            states[r + 1] = state
        found = np.einsum("hk,hkv->hv", q, state) / np.sqrt(WIDE)
        output.append(found / np.sqrt((found**2).mean(-1, keepdims=True) + 1e-6) * w["norm"] * gate[r])
    output = np.stack(output).reshape(len(x), -1)
    parts = np.stack([output[:, own(r, VALUES)] @ w["last"][:, own(r, VALUES)].T for r in range(CARDS)])
    return {"raw": raw, "window": window, "states": states, "output": output, "parts": parts}


def own(rank: int, each: int) -> slice:
    return slice(rank * each, (rank + 1) * each)


def of_rank(rank: int, a: np.ndarray) -> np.ndarray:
    """A card's queries, keys and values out of the projected rows."""
    return np.ascontiguousarray(np.concatenate([a[:, 2048 * b :][:, own(rank, w)] for b, w in ((0, KEYS), (1, KEYS), (2, VALUES))], 1))


@dataclass
class Chat:
    """Eight rows of the text, what comes before them, and what was seen of them in a launch of their own."""
    x: np.ndarray
    wide: np.ndarray
    gains: np.ndarray
    past: np.ndarray
    state: np.ndarray
    others: Said = field(default_factory=dict)  # what all ranks tell for its rows
    full: list[Said] = field(default_factory=list)  # a rank's own words and results
    behind: list[list[np.ndarray]] = field(default_factory=list)  # a rank's state behind 0 to 8 rows


class Layer(Rank):
    """A rank with the states of all chats."""

    def __init__(self, card: Card, kind: Kind, rank: int, chats: list[Chat], w: dict[str, np.ndarray], mix: dict[str, Room], big: dict[str, Room]) -> None:
        super().__init__(card, rank, chats[0].wide, chats[0].gains, "mixed")
        heads = own(rank, HEADS)
        self.kind, self.chats = kind, chats
        self.w = {k: Room(card, np.ascontiguousarray(v[heads] if k in ("decay", "bias") else v)) for k, v in w.items() if k not in ("matrix", "last")}
        self.w |= {f"mix_{k}": v for k, v in mix.items()} | big
        self.hidden = Room(card, np.zeros((MOST, HIDDEN), HALF))
        begin, tails = np.full((SLOTS, HEADS, WIDE, WIDE), 5, FLOAT), np.full((SLOTS, PAST, MIXED), 3, HALF)
        for c, slot in zip(chats, PLACES):
            begin[slot], tails[slot] = c.state[heads], of_rank(rank, c.past)
        self.begin = begin
        self.before, self.tail, self.pending = Room(card, begin), Room(card, tails), Room(card, np.zeros((SLOTS, 4), np.uint32))
        self.tapes, self.between = Room(card, np.full((SLOTS, STRIDE), 77, np.uint8)), Room(card, np.zeros(WORK.itemsize // 4, np.uint32))
        self.turn = 0

    def run(self, parts: list[Part], page: int) -> Said:
        """One launch."""
        slots = [PLACES[c] for c, *_ in parts]
        rows = sum(n for _, _, n, _ in parts)
        of = lambda take: np.concatenate([take(self.chats[c])[..., first : first + n, :] for c, first, n, _ in parts], -2)  # noqa: E731
        words = np.full((SLOTS, 4), 15, np.uint32)  # a chat without rows here: eight and more rows that nobody may bring in
        words[slots, 0] = [word for *_, word in parts]
        self.pending.put(words)
        self.hidden.put(np.concatenate([of(lambda c: c.x), np.full((MOST - rows, HIDDEN), 9, HALF)]))
        self.start = {"wide": np.concatenate([self.chats[c].wide[first : first + n] for c, first, n, _ in parts]), "gains": of(lambda c: c.gains), "mixed": np.full((rows, HIDDEN), 7, HALF)}
        others = {k: np.concatenate([self.chats[c].others[k][:, first : first + n] for c, first, n, _ in parts], 1) for k in self.chats[0].others}
        full = lambda a: tuple(a) + (0,) * (CHATS - len(a))  # noqa: E731
        was, tapes = self.before.get(), self.tapes.get()
        door = self.kind.door("qwen_delta", rank=self.rank, rows=rows, slots=SLOTS, which=full(slots), counts=full([n for _, _, n, _ in parts]), stride=STRIDE, state=self.state, hidden=self.hidden,
                              pending=self.pending, before=self.before, tail=self.tail, tapes=self.tapes, mix_work=self.work, work=self.between, **self.names(), **self.has, **self.w)
        said = self.go(door, rows, page, others, True)
        self.turn += 1
        away = [s for s in range(SLOTS) if s not in slots]
        now = self.tapes.get()
        assert same(self.before.get()[away], was[away]) and same(now[away], tapes[away]), "a chat that has no row here was touched"
        assert (now[:, 2 * TAPE.itemsize :] == 77).all(), "something behind the tapes was written"
        work = self.between.get().view(WORK)[0]
        assert work["page"] == self.turn and not work["next"] and not work["through"], "the counts"
        here, old = work["pages"][(self.turn - 1) % 2], work["pages"][self.turn % 2]
        assert not np.ascontiguousarray(old).view(np.uint8).any(), "the page of the turn before is not empty"
        said["output"] = here["output"][:rows].copy()
        assert not any(here[k][rows:].any() for k in ("mixed", "opened", "squares", "output")) and not here["gates"][:, rows:].any(), "a row that the launch does not have"
        return said

    def again(self, chat: int) -> None:
        """The chat's state as it was before its first row."""
        now = self.before.get()
        now[PLACES[chat]] = self.begin[PLACES[chat]]
        self.before.put(now)

    def state_of(self, chat: int) -> np.ndarray:
        return self.before.get()[PLACES[chat]]

    def check(self, parts: list[Part], got: Said) -> None:
        at = 0
        for chat, first, n, _ in parts:
            for key, value in got.items():
                want = self.chats[chat].full[self.rank][key][first : first + n]
                assert same(value[at : at + n], want), f"rank {self.rank}, {parts}: rows of chat {chat} have other bits in {key} than in a round of its own"
            at += n


def alone(ranks: list[Layer], number: int, want: Said) -> None:
    """The chat's eight rows by themselves, until all that the ranks tell each other is what they say themselves; then the state behind each."""
    chat = ranks[0].chats[number]
    chat.others = {**told(mixed(chat.wide, chat.gains, want["parts"].sum(0), {k[4:]: v.get() for k, v in ranks[0].w.items() if k.startswith("mix_")})), "sums": want["parts"].astype(HALF)}
    for lap in range(4):
        said = [r.run([(number, 0, ROWS, FRESH + 16 * (lap % 2))], lap % 3) for r in ranks]
        chat.others = {k: np.stack([s[k] for s in said]) for k in ("sums", "inner", "gains", "hidden")}
    alike(said)
    chat.full = said
    for r in ranks:
        assert same(r.state_of(number), r.begin[PLACES[number]]), "a fresh state was written"
        states = [r.begin[PLACES[number]]]
        for stay in range(1, ROWS + 1):  # the tape of the last lap is number 0; what comes behind the rows that stayed is of no interest here
            r.again(number)
            r.run([(number, 0, 1, stay)], 1)
            states.append(r.state_of(number))
            r.again(number)
            r.run([(number, 0, ROWS, FRESH + 16)], 0)
        chat.behind.append(states)


def one_by_one(r: Layer) -> None:
    """The first chat's rows in other rounds."""
    for rows in range(ROWS, 0, -1):  # from the same beginning
        parts = [(0, 0, rows, FRESH + 16 * (rows % 2))]
        r.check(parts, r.run(parts, rows % 3))
    for first in range(ROWS):  # one row at a time
        parts = [(0, first, 1, 16 * (first % 2 ^ 1) + 1 if first else FRESH + 16)]
        r.check(parts, r.run(parts, first % 3))
        assert same(r.state_of(0), r.chats[0].behind[r.rank][first]), f"rank {r.rank}: the state behind {first} rows depends on the rounds they came in"
    r.again(0)


def company(r: Layer, launches: int) -> set[tuple[int, int]]:
    """Chats come and go, with one to eight rows each and sixteen together, and none to all of a round's rows stay."""
    dice = np.random.default_rng(7 + r.rank)
    at, word = [0] * CHATS, [FRESH + 16] * CHATS
    for c in range(CHATS):
        r.again(c)
    met = set()
    for launch in range(launches):
        most, parts = int(dice.choice([ROWS, MOST])), []
        for c in dice.permutation(CHATS)[: int(dice.integers(1, CHATS + 1))].tolist():
            room = min(ROWS - at[c], most - sum(p[2] for p in parts))
            if room:
                parts.append((c, at[c], int(dice.integers(1, room + 1)), word[c]))
        r.check(parts, r.run(parts, launch % 3))
        met.add((len(parts), sum(p[2] for p in parts)))
        for c, first, n, was in parts:
            assert same(r.state_of(c), r.chats[c].behind[r.rank][first]), f"rank {r.rank}: chat {c}'s state behind {first} rows depends on the rounds they came in"
            stay = int(dice.integers(0, n + 1))
            at[c], word[c] = first + stay, stay + 16 * (1 - (was >> 4 & 1))
            if at[c] == ROWS:
                r.again(c)
                at[c], word[c] = 0, FRESH + 16
    return met


def settled(r: Layer, window: np.ndarray) -> None:
    """The program for all layers, here two: this one is the second. It settles the first chat."""
    r.again(0)
    r.run([(0, 0, ROWS, FRESH + 16)], 0)
    slot, tape, states = PLACES[0], r.tapes.get(), r.chats[0].behind[r.rank]
    tapes, pending = Room(r.card, np.stack([np.full_like(tape, 9), tape])), Room(r.card, np.zeros((SLOTS, 4), np.uint32))
    now = r.before.get()
    for stay in (*range(ROWS + 1), FRESH):
        first = np.stack([np.full_like(now, 5), now]), np.full((2, SLOTS, PAST, MIXED), 3, HALF)
        before, tail = (Room(r.card, a) for a in first)
        words = np.full((SLOTS, 4), 15, np.uint32)
        words[slot, 0] = stay
        pending.put(words)
        r.kind.door("qwen_settle", layers=2, slots=SLOTS, slot=slot, stride=STRIDE, pending=pending, tapes=tapes, before=before, tail=tail)()
        r.card.wait()
        got, past = before.get(), tail.get()
        away = [s for s in range(SLOTS) if s != slot]
        assert same(got[:, away], first[0][:, away]) and same(past[:, away], first[1][:, away]), "another chat was touched"
        if stay == FRESH:
            assert same(got, first[0]) and same(past, first[1]), "a fresh state was written"
            continue
        assert same(got[1, slot], states[stay]), f"rank {r.rank}: {stay} settled rows give another state than a round"
        lines = tape[slot, : TAPE.itemsize].view(TAPE)[0]["window"][stay : stay + PAST]
        assert same(past[1, slot], lines) and errors(past[1, slot], window[stay : stay + PAST])[0] < 5e-4, "the past"
    tapes.get()


def today(card: Card, old: Kind, rank: int, c: Chat, w: dict[str, np.ndarray], matrix: Room) -> tuple[np.ndarray, np.ndarray]:
    room = lambda *shape, kind=HALF: Room(card, np.zeros(shape, kind))  # noqa: E731
    heads, projected = own(rank, HEADS), room(ROWS, 12352 // CARDS)
    old.door("delta_project", rank=rank, cards=CARDS, rows=ROWS, hidden=Room(card, c.x), matrix=matrix, projected=projected)()
    output, matrices = room(ROWS, VALUES), room(ROWS, HEADS, WIDE, WIDE, kind=FLOAT)
    old.door("delta_part", rank=rank, cards=CARDS, rows=ROWS, keep=ROWS, projected=projected, conv=Room(card, np.ascontiguousarray(w["conv"])), decay=Room(card, np.ascontiguousarray(w["decay"][heads])),
             bias=Room(card, np.ascontiguousarray(w["bias"][heads])), norm=Room(card, np.ascontiguousarray(w["norm"])), past=Room(card, of_rank(rank, c.past)),
             before=Room(card, np.ascontiguousarray(c.state[heads])), history=room(ROWS, PAST, MIXED), matrices=matrices, output=output, scratch=room(ROWS, MIXED, kind=FLOAT))()
    card.wait()
    return output.get(), matrices.get()


def times(capture: Path, folder: Path, layers: int, specs: list[str]) -> None:
    text = np.fromfile(capture / "multiply_half_rows.input.in", HALF).reshape(-1, HIDDEN)[-MOST:]
    card, pack = Card(0), Pack(folder / "rank0.hpk")
    room = lambda *shape, kind=FLOAT: Room(card, np.zeros(shape, kind))  # noqa: E731
    small = lambda a: Room(card, np.ascontiguousarray(a))  # noqa: E731
    numbers = [i for i in range(1, 2 * layers) if i % 4 != 3][:layers]
    each = [{k: small(v[:HEADS] if k in ("decay", "bias") else v) for k, v in weights(pack, i).items()} for i in numbers]
    mixes = [{f"mix_{k}": Room(card, v) for k, v in mixer(pack, f"layers.{i}.mlp_hyper_connection").items()} for i in numbers]
    states, tails = [room(SLOTS, HEADS, WIDE, WIDE) for _ in numbers], [room(SLOTS, PAST, MIXED, kind=HALF) for _ in numbers]
    tapes = [room(SLOTS, STRIDE, kind=np.uint8) for _ in numbers]
    hidden, mixed_, state, post = small(text), room(MOST, HIDDEN, kind=HALF), room(256, kind=np.uint8), room(POST.itemsize, kind=np.uint8)
    posts, wide, gains = {f"post{k}": post.at + k * LETTER.itemsize for k in range(CARDS)}, room(MOST, STREAMS, HIDDEN), room(MOST, STREAMS)
    mix_work, work, pending = room(MIX.itemsize // 4), room(WORK.itemsize // 4, kind=np.uint32), small(np.tile(np.array([5, 0, 0, 0], np.uint32), (SLOTS, 1)))
    old = {"projected": room(ROWS, 12352 // CARDS, kind=HALF), "output": room(ROWS, VALUES, kind=HALF), "matrices": room(ROWS, HEADS, WIDE, WIDE), "history": room(ROWS, PAST, MIXED, kind=HALF),
           "scratch": room(ROWS, MIXED)}
    labels, rounds, laps = [], [], []
    for spec in specs:
        name, _, libs = spec.partition("=")
        libs, _, form = libs.partition(":")
        chats, n = (int(v) for v in (form or "1x8").split("x"))
        kind, line = Kind(card, Path(libs), "state"), []
        for w, m, s, t, p in zip(each, mixes, states, tails, tapes):
            if name.startswith("old"):
                line += [door for c in range(chats) for door in (
                    kind.door("delta_project", rank=0, cards=CARDS, rows=n, hidden=hidden, matrix=w["matrix"], projected=old["projected"]),
                    kind.door("delta_part", rank=0, cards=CARDS, rows=n, keep=n, past=t, before=s.at + c * HEADS * WIDE * WIDE * 4, **{k: w[k] for k in ("conv", "decay", "bias", "norm")}, **old))]
                continue
            most = ROWS if n * chats <= ROWS or name.startswith("eights") else MOST
            for first in range(0, chats, most // n):
                these = list(range(first, min(first + most // n, chats)))
                full = lambda a: tuple(a) + (0,) * (CHATS - len(a))  # noqa: E731
                line.append(kind.door("qwen_delta", rank=0, rows=n * len(these), slots=SLOTS, which=full(these), counts=full([n] * len(these)), stride=STRIDE, state=state, hidden=hidden, pending=pending,
                                      before=s, tail=t, tapes=p, wide=wide, gains=gains, mixed=mixed_, mix_work=mix_work, work=work, **posts, **w, **m))
        labels.append(f"{name} {form or '1x8'}"), rounds.append(record(card, line))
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


def main(libs: Path, capture: Path, folder: Path, oldlibs: Path | None) -> None:
    take = lambda name, kind, *shape: np.fromfile(capture / name, kind).reshape(shape)  # noqa: E731
    text, wide, gains = take("multiply_half_rows.input.in", HALF, -1, HIDDEN), take("state_inject.wide.in", FLOAT, -1, STREAMS, HIDDEN), take("state_inject.gains.in", FLOAT, -1, STREAMS)
    pack = Pack(folder / "rank0.hpk")
    w, mix = weights(pack, 1), mixer(pack, "layers.1.mlp_hyper_connection")
    starts = [len(text) - ROWS * (c + 1) for c in range(CHATS)]
    assert min(starts) > PAST, "a round at the beginning of a text shows nothing"
    first = whole(text, take("state_delta.past.in", HALF, PAST, 8192), take("state_delta.before.in", FLOAT, 32, WIDE, WIDE), w, range(starts[-1], starts[0] + 1, ROWS))
    assert errors(first["raw"], take("multiply_half_rows.output.out", HALF, -1, 12352))[0] < 1e-3, "this is not the layer of the capture"
    off = errors(first["output"][-ROWS:], take("state_delta.output.out", HALF, -1, 4096)[-ROWS:])
    print("FP64 against Transformers' own: {:.3e} of the whole, largest {:.3e}".format(*off))
    assert off[0] < 5e-3, "FP64 has something else than Transformers"
    chats = [Chat(text[s : s + ROWS], wide[s : s + ROWS], gains[s : s + ROWS], first["window"][s : s + PAST].astype(HALF), first["states"][s].astype(FLOAT)) for s in starts]
    card = Card(0)
    print(card.name, flush=True)
    kind, old = Kind(card, libs, "state"), Kind(card, oldlibs, "state") if oldlibs else None
    big = {k: Room(card, np.ascontiguousarray(w[k])) for k in ("matrix", "last")}
    rooms = {k: Room(card, v) for k, v in mix.items()}
    ranks = [Layer(card, kind, r, chats, w, rooms, big) for r in range(CARDS)]
    wants = [whole(c.x, c.past, c.state, w) for c in chats]
    alone(ranks, 0, wants[0])
    print("four ranks alike", flush=True)
    for r in ranks:
        one_by_one(r)
        settled(r, of_rank(r.rank, wants[0]["window"]))
    print("a row has the same bits in every round of its chat, and so has the state", flush=True)
    for c in range(1, CHATS):
        alone(ranks, c, wants[c])
    met = set().union(*(company(r, 60) for r in ranks))
    assert {n for n, _ in met} == set(range(1, CHATS + 1)) and {n for _, n in met} >= {1, ROWS, ROWS + 1, MOST}, "the dice left something out"
    print(f"and beside other chats: {len(met)} different pairs of chats and rows", flush=True)

    want, said = wants[0], chats[0].full
    ours, theirs = np.concatenate([s["output"] for s in said], 1), None
    states = np.concatenate([chats[0].behind[r][ROWS] for r in range(CARDS)])
    if old:
        parts = [today(card, old, r, chats[0], w, big["matrix"]) for r in range(CARDS)]
        theirs, their_states = np.concatenate([p[0] for p in parts], 1), np.concatenate([p[1][-1] for p in parts])
    for name, got, was, wanted in (("output", ours, theirs, want["output"]), ("state", states, their_states if old else None, want["states"][ROWS])):
        a = errors(got, wanted)
        b = errors(was, wanted) if old else a
        print(f"{name:7} error {a[0]:.3e} of the whole, largest {a[1]:.3e}" + (f"; the programs before: {b[0]:.3e}, {b[1]:.3e}" if old else ""), flush=True)
        assert a[0] <= min(b[0] * 1.02, rounded(wanted)), f"{name}: an error of {a[0]:.3e}"
    after = mixed(chats[0].wide, chats[0].gains, want["parts"].sum(0), mix)
    sums = np.stack([s["sums"] for s in said]).astype(np.float64).sum(0)
    off, rows = errors(sums, want["parts"].sum(0))[0], errors(said[0]["all"], after["hidden"])
    print(f"sums    error {off:.3e} of the whole; hidden rows {rows[0]:.3e}, largest {rows[1]:.3e}")
    assert off <= rounded(want["parts"].sum(0)) and rows[0] <= rounded(after["hidden"]), "the sums or the next rows are too far off"
    for r in ranks:
        for room in (*r.w.values(), r.tail):
            room.get()
    print("PASS")


if __name__ == "__main__":
    if sys.argv[4:5] == ["--times"]:
        times(Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[5]), sys.argv[6:])
        sys.exit()
    main(*(Path(p) for p in sys.argv[1:4]), Path(sys.argv[4]) if len(sys.argv) > 4 else None)
