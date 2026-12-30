# SPDX-License-Identifier: Apache-2.0
"""qwen_layers.py LIBS CAPTURE PACKS [--round FOLDER]: a walk through half layers of a written round of Qwen4 beside the launches that it stands for, on real weights.
FOLDER: where the walk's library is, if not beside the launches'.
qwen_layers.py - CAPTURE PACKS --times NAME=LIBS[:ROUND]...: how long, on a V100. ROUND: chats x rows of each, 1x8 if not named.

LIBS holds our own libraries of the kinds state, experts, draft and round, CAPTURE the Transformers states of a layer behind 129 words
(crates/qwen4/tests/capture.py), PACKS the four cards' packs. The launches have tests of their own, against FP64 (state/qwen_delta_test.py,
experts/test/qwen_moe.py). A walk is to leave what they leave one by one: every byte of the card's memory that both write, the counts and letters among
them. For that the card is told its own words as those of the three others: numbers of no model, but as good as any for what a walk adds.
Rounds of one to sixteen rows of one to eight chats follow each other, whose rows stay or not; walks begin with either kind, are long and short, and give the
drafter its rows. In every second round two companies of chats go beside each other, each with rows, letters and places of its own. What the list takes and what not is
tried as well.
--times: over eight layers, recorded as the engine records a round, launches and walk by turns. 2+1x8: two companies of one chat of eight rows each."""
from __future__ import annotations

import ctypes as C
import sys
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

KERNELS = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(KERNELS / p) for p in ("test", "links/tests", "experts/test", "state")]
import qwen_delta_test as delta  # noqa: E402
import qwen_moe as moe  # noqa: E402
from card import Card, Kind, Room  # noqa: E402
from qwen_letters import CARDS, FLOAT, HALF, HIDDEN, LETTER, MOST, POST, ROWS, STREAMS, WORK as MIX, same  # noqa: E402

LAYERS = (1, 2, 4, 5, 6)  # with a state; every fourth has heads instead
CHATS, SLOTS, PLACES, STRIDE, FRESH, KINDS = delta.CHATS, delta.SLOTS, delta.PLACES, delta.STRIDE, delta.FRESH, ("state", "experts", "draft")
NUMBER = {"state_qwen_delta": 1, "experts_qwen_moe": 2, "draft_sized_tap": 3}  # as crates/doors/src/walk.rs has them
Call = tuple[str, C.Structure]
Fields = dict[str, object]


class Launch(C.Structure):
    _fields_ = [("kind", C.c_int32), ("door", C.c_void_p)]


class Taken(C.Structure):
    _fields_ = [(name, C.c_int32) for name in ("launches", "steps", "heads", "cards", "several", "rows")]


class Libraries:
    def __init__(self, card: Card, folder: Path, walk: Path | None = None) -> None:
        self.card, self.kinds, self.walk = card, {k: Kind(card, folder, k) for k in KINDS}, Kind(card, walk or folder, "round")
        self.list = self.walk.lib.round_qwen_layers_list
        self.list.argtypes, self.list.restype = (C.c_void_p, C.c_int32, C.c_void_p, C.c_int32), Taken

    def form(self, name: str, **fields: object) -> Call:
        form = self.kinds[name.split("_")[0]].forms[name]
        missing = {field for field, _ in form._fields_} ^ set(fields)
        assert not missing, (name, missing)
        given = form()
        for field, kind in form._fields_:
            value = fields[field]
            setattr(given, field, value.at if isinstance(value, Room) else kind(*value) if isinstance(value, tuple) else value)
        return name, given

    def go(self, call: Call) -> None:
        kind = self.kinds[call[0].split("_")[0]]
        door = getattr(kind.lib, call[0])
        door.argtypes = [C.c_void_p, C.c_void_p]
        kind.said(door(C.byref(call[1]), self.card.queue))

    def join(self, calls: list[Call], room: int | None = None) -> tuple[Taken, np.ndarray]:
        """How many of these a walk does, and its list."""
        plan, room = (Launch * len(calls))(*(Launch(NUMBER[name], C.addressof(given)) for name, given in calls)), 4 * len(calls) if room is None else room
        steps = np.zeros((room + 5, 48), np.uint32)[1:]
        steps = steps.reshape(-1)[-steps.ctypes.data % 16 // 4 :][: (room + 1) * 48].reshape(-1, 48)
        steps[room:] = 0xA5A5A5A5
        taken = self.list(plan, len(calls), steps.ctypes.data, room)
        assert taken.steps <= room and (steps[room:] == 0xA5A5A5A5).all(), "the list wrote behind its room"
        return taken, steps[: taken.steps].copy()


class Weights:
    def __init__(self, card: Card, pack: moe.Pack, layers: tuple[int, ...] = LAYERS, router: int | None = None) -> None:
        small = lambda v: Room(card, np.ascontiguousarray(v))  # noqa: E731
        mixed = lambda name: {f"mix_{k}": Room(card, v) for k, v in moe.mixer(pack, name).items()}  # noqa: E731
        heads = delta.own(pack.rank, delta.HEADS)
        self.rank, self.of = pack.rank, {}
        for i in layers:
            state = {k: small(v[heads] if k in ("decay", "bias") else v) for k, v in delta.weights(pack, i).items()}
            self.of["state", i] = state | mixed(f"layers.{i}.mlp_hyper_connection")
            self.of["experts", i] = moe.weights(card, pack, i, router) | mixed(f"layers.{i + 1}.attn_hyper_connection")


COMPANIES = 2


class World:
    """All of a rank's memory that rounds write, but for the caches of the layers of heads."""

    def __init__(self, card: Card, weights: Weights, start: dict[str, np.ndarray]) -> None:
        self.card, self.weights = card, weights
        room = lambda *shape, kind=FLOAT: Room(card, np.zeros(shape, kind))  # noqa: E731
        self.state, self.pending = room(256, kind=np.uint8), room(SLOTS, 4, kind=np.uint32)
        # The rows of all companies, one behind the other; the rest each has for itself.
        self.rows = {"wide": room(COMPANIES * MOST, STREAMS, HIDDEN), "gains": room(COMPANIES * MOST, STREAMS), "hidden": room(COMPANIES * MOST, HIDDEN, kind=HALF)}
        self.taps = room(COMPANIES * MOST, 5, HIDDEN, kind=HALF)
        self.own = [{"post": room(POST.itemsize, kind=np.uint8), "mix_work": room(MIX.itemsize // 4), "states": room(delta.WORK.itemsize // 4, kind=np.uint32), "work": room(352, kind=np.uint32),
                     "scores": room(MOST, 3, 32, 4), "middle": room(129, 16, 16, 8, kind=HALF)} for _ in range(COMPANIES)]
        self.of = {i: {"before": Room(card, start["before"]), "tail": Room(card, start["tail"]), "tapes": room(SLOTS, STRIDE, kind=np.uint8)} for kind, i in weights.of if kind == "state"}
        self.list, self.counts = room(256, 48, kind=np.uint32), room(256, kind=np.uint32)

    def rooms(self) -> dict[str, Room]:
        """What launches and walks leave alike."""
        layers = {f"{k} of layer {i}": v for i, of in self.of.items() for k, v in of.items()}
        return {"the faults": self.state, **self.rows, "the taps": self.taps, **{f"{k} of company {i}": v for i, own in enumerate(self.own) for k, v in own.items()}, **layers}

    def posts(self, company: int) -> dict[str, int]:
        """The card is told its own words as those of the others."""
        return {f"post{k}": self.own[company]["post"].at + (k - self.weights.rank) * LETTER.itemsize for k in range(CARDS)}

    def begin(self, rows: np.ndarray, wide: np.ndarray, gains: np.ndarray, pending: np.ndarray) -> None:
        for room, value in ((self.rows["hidden"], rows), (self.rows["wide"], wide), (self.rows["gains"], gains), (self.pending, pending)):
            room.put(np.ascontiguousarray(value))

    def place(self, name: str, company: int) -> int:
        """Where a company's rows begin."""
        room = {**self.rows, "taps": self.taps}[name]
        return room.at + company * MOST * {"wide": STREAMS * HIDDEN * 4, "gains": STREAMS * 4, "hidden": HIDDEN * 2, "taps": 5 * HIDDEN * 2}[name]

    def call(self, libs: Libraries, kind: str, layer: int, chats: list[tuple[int, int]], company: int = 0, bare: bool = False) -> Call:
        """`chats`: each one's slot and how many rows. `bare`: experts without the mixer behind them."""
        rows, own = sum(n for _, n in chats), self.own[company]
        common = {"rank": self.weights.rank, "rows": rows, "state": self.state, "mix_work": own["mix_work"], **{k: self.place(k, company) for k in self.rows}, **self.posts(company), "mixed": None,
                  **self.weights.of[kind, layer]}
        if kind == "experts":
            common |= {k: None for k in common if bare and k.startswith("mix_") and k != "mix_work"}
            return libs.form("experts_qwen_moe", **common, **{k: own[k] for k in ("work", "scores", "middle")})
        full = lambda a: tuple(a) + (0,) * (CHATS - len(a))  # noqa: E731
        assert rows <= MOST
        return libs.form("state_qwen_delta", **common, **self.of[layer], work=own["states"], pending=self.pending, slots=SLOTS, which=full([s for s, _ in chats]), counts=full([n for _, n in chats]), stride=STRIDE)

    def mixer(self, libs: Libraries, layer: int, rows: int, company: int = 0) -> Call:
        """The one that belongs behind a layer's bare experts, as a launch of its own."""
        of = self.weights.of["experts", layer]
        return libs.form("state_qwen_mixer", rank=self.weights.rank, rows=rows, incoming=1, seen=None, matrix=None, state=self.state, work=self.own[company]["mix_work"],
                         **{k: self.place(k, company) for k in self.rows}, **self.posts(company), **{k: of[f"mix_{k}"] for k in ("norm", "down", "up", "block")})

    def tap(self, libs: Libraries, number: int, rows: int, company: int = 0) -> Call:
        return libs.form("draft_sized_tap", hidden=HIDDEN, rows=rows, tap=number, input=self.place("hidden", company), taps=self.place("taps", company))

    def walk(self, libs: Libraries, calls: list[Call]) -> int:
        """Goes through all of them in walks; how many walks that were."""
        many = 0
        while calls:
            taken, steps = libs.join(calls)
            assert taken.launches, libs.walk.why().decode()
            whole = np.zeros((256, 48), np.uint32)
            whole[: len(steps)] = steps
            self.card.wait()
            self.list.put(whole)
            libs.walk.door("qwen_layers", steps=taken.steps, second=taken.heads, rows=taken.rows, list=self.list, counts=self.counts)()
            calls, many = calls[taken.launches :], many + 1
        self.card.wait()
        assert not self.counts.get().any(), "the walk's counts were left behind"
        return many


def alike(one: World, other: World, what: str) -> None:
    assert not one.state.get().any(), f"{what}: a fault in the launches"
    assert not other.state.get().any(), f"{what}: a fault in the walk"
    for (name, a), b in zip(one.rooms().items(), other.rooms().values()):
        x, y = a.get(), b.get()
        if not same(x, y):
            at = np.flatnonzero(np.ascontiguousarray(x).view(np.uint32).ravel() != np.ascontiguousarray(y).view(np.uint32).ravel())
            raise AssertionError(f"{what}: {name} differs, {len(at)} words of {x.nbytes // 4}, the first at {at[:4]}")


def rounds(card: Card, libs: Libraries, weights: Weights, start: dict[str, np.ndarray], text: np.ndarray, wide: np.ndarray, gains: np.ndarray, many: int) -> None:
    dice = np.random.default_rng(11 + weights.rank)
    worlds = [World(card, weights, start) for _ in range(2)]
    halves = [(kind, i) for i in LAYERS for kind in ("state", "experts")]
    words, met, without = {s: FRESH + 16 for s in PLACES}, set(), set()
    for number in range(many):
        # Each company: whose rows it has, the half layers that it goes through, and after which of them the drafter takes its rows.
        free, companies = dice.permutation(CHATS).tolist(), []
        for company in range(1 + number % 2):
            most, chats = int(dice.choice([1, ROWS, ROWS, MOST])), []
            for c in free[: int(dice.integers(1, CHATS + 1)) if number % 2 == 0 else int(dice.integers(1, CHATS // 2 + 1))]:
                left = min(ROWS, most - sum(n for _, n in chats))
                if left:
                    chats.append((PLACES[c], int(dice.integers(1, left + 1)) if len(chats) < 5 else left))
            if number < 4:  # first the usual ones: a chat of eight rows a company, then two
                chats = [(PLACES[2 * company + k], ROWS) for k in range(1 + number // 2)]
            elif number == 5:
                chats = [(PLACES[company], 1)]
            free = [c for c in free if PLACES[c] not in dict(chats)]
            first = int(dice.integers(0, 2)) if number else 0
            cut = halves[first : int(dice.integers(first + 1, len(halves) + 1)) if number > 3 else None]
            taps = {int(t): k for k, t in enumerate(dice.permutation(len(cut))[: int(dice.integers(0, 4))].tolist())}
            companies.append((chats, cut, taps))
        pending = np.full((SLOTS, 4), 15, np.uint32)
        for slot, _ in (chat for chats, *_ in companies for chat in chats):
            pending[slot, 0] = words[slot]
        pick = dice.permutation(len(text))[: COMPANIES * MOST]
        # The last experts of a company may leave their mixer to a launch behind them: in one of the two worlds, so that this is as good as with it.
        bare = {company: int(dice.integers(0, 2)) for company, (_, cut, taps) in enumerate(companies) if cut[-1][0] == "experts" and len(cut) - 1 not in taps and dice.integers(0, 2)}
        for k, w in enumerate(worlds):
            w.begin(text[pick], wide[pick % len(wide)], gains[pick % len(gains)], pending)
            calls = []
            for company, (chats, cut, taps) in enumerate(companies):
                for at, (kind, layer) in enumerate(cut):
                    calls.append(w.call(libs, kind, layer, chats, company, at == len(cut) - 1 and bare.get(company) == k))
                    if at in taps:
                        calls.append(w.tap(libs, taps[at], sum(n for _, n in chats), company))
            if w is worlds[0]:
                for call in calls:
                    libs.go(call)
                card.wait()
            else:
                assert w.walk(libs, calls) == 1, "what follows each other is one walk"
            for company, world in bare.items():
                chats, cut, _ = companies[company]
                if world == k:
                    libs.go(w.mixer(libs, cut[-1][1], sum(n for _, n in chats), company))
            card.wait()
        alike(*worlds, f"rank {weights.rank}, round {number}: " + ", and ".join(f"chats {chats}, {len(cut)} half layers from {cut[0]} on, taps {sorted(taps)}" for chats, cut, taps in companies))
        met |= {(len(chats), sum(n for _, n in chats), cut[0][0], len(taps), len(companies)) for chats, cut, taps in companies}
        without |= set(bare.values())
        # So many of the rows stay, and those of a chat that has gone on are in the other tape. A chat whose layers were not all in the round begins afresh.
        for chats, cut, _ in companies:
            for slot, n in chats:
                words[slot] = int(dice.integers(0, n + 1)) + 16 * (1 - (words[slot] >> 4 & 1)) if len(cut) == len(halves) else FRESH + 16
    for some in range(1, COMPANIES + 1):
        of = {m for m in met if m[-1] == some}
        assert {r for _, r, *_ in of} >= {1, ROWS, MOST} and {k for _, _, k, *_ in of} == {"state", "experts"} and {t for *_, t, _ in of} >= {0, 1, 2}, "the dice left something out"
    assert without == {0, 1}, "the dice left something out"
    print(f"rank {weights.rank}: {many} rounds leave what the launches leave, to the last bit", flush=True)
    for w in worlds:
        for r in (*w.rooms().values(), w.list, w.counts, w.pending):
            r.free()


def lists(card: Card, libs: Libraries, weights: Weights, start: dict[str, np.ndarray]) -> None:
    """What a walk takes and where it ends."""
    w = World(card, weights, start)
    one, two = [(PLACES[0], 8)], [(PLACES[0], 8), (PLACES[1], 3)]
    s, e = (lambda layer, chats=one, company=0: w.call(libs, "state", layer, chats, company)), (lambda layer, chats=one, company=0: w.call(libs, "experts", layer, chats, company))

    def other(call: Call, **fields: int) -> Call:
        name, given = call[0], type(call[1]).from_buffer_copy(call[1])
        for key, value in fields.items():
            setattr(given, key, value)
        return name, given

    tap, wide, hidden = w.tap(libs, 2, 8), w.rows["wide"].at, w.rows["hidden"].at
    for what, calls, launches, rows in (("two half layers", [s(1), e(1)], 2, 8), ("eleven rows", [s(1, two), e(1, two)], 2, 16), ("two states behind each other", [s(1), s(2)], 1, 8),
                                        ("experts first", [e(1), s(2), e(2)], 3, 8), ("other rows", [s(1), e(1, two)], 1, 8), ("other streams", [s(1), other(e(1), wide=wide + 32768)], 1, 8),
                                        ("other rows before", [s(1), other(e(1), hidden=hidden + 4096)], 1, 8), ("rows to another place", [other(s(1), mixed=hidden + 4096), e(1)], 0, 8),
                                        ("the same place named", [other(s(1), mixed=hidden), e(1)], 2, 8), ("a tap", [s(1), tap, e(1)], 3, 8), ("two taps", [s(1), tap, tap, e(1)], 2, 8),
                                        ("a tap first", [tap, s(1)], 0, 8), ("a tap of fewer rows", [s(1), w.tap(libs, 2, 7), e(1)], 1, 8), ("another model's tap", [s(1), other(tap, hidden=4096)], 1, 8),
                                        ("a chat twice", [other(s(1, two), which=(C.c_int32 * 8)(3, 3, 0, 0, 0, 0, 0, 0)), e(1, two)], 0, 8)):
        taken, _ = libs.join(calls)
        assert (taken.launches, taken.rows, taken.heads) == (launches, rows, 0) and taken.steps == 2 * sum(c[0] != "draft_sized_tap" for c in calls[:launches]), (what, taken.launches, taken.steps, taken.rows)
    bare = w.call(libs, "experts", 1, one, 0, True)
    for what, calls, launches in (("experts without a mixer end it", [s(1), bare, s(2)], 2), ("alone", [bare], 1), ("a tap behind them", [s(1), bare, tap], 2)):
        taken, _ = libs.join(calls)
        assert (taken.launches, taken.steps, taken.heads) == (launches, 2 * launches, 0), (what, taken.launches, taken.steps)
    taken, _ = libs.join([s(1), e(1), s(2)], 5)
    assert (taken.launches, taken.steps) == (2, 4), "a list with room for two half layers"
    # Two companies. What one of them has of the other's ends the walk, and so does a third one.
    a, b = [s(1), e(1), s(2)], [s(1, [(PLACES[2], 5), (PLACES[3], 6)], 1), e(1, [(PLACES[2], 5), (PLACES[3], 6)], 1)]
    near = {k: w.own[0][k].at for k in w.own[0]}
    for what, calls, launches, second, rows in (("two companies", a + b, 5, 6, 16), ("the second one's rows", b + a, 5, 4, 16), ("the drafter takes the second one's", [*a, b[0], w.tap(libs, 1, 11, 1), b[1]], 6, 6, 16),
                                                ("three companies", a + b + a, 5, 6, 16), ("of a chat of the first one", [*a, s(1, one, 1)], 3, 0, 8), ("the other one's letters", [*a, other(b[0], **w.posts(0))], 3, 0, 8),
                                                ("the other one's mixer", [*a, other(b[0], mix_work=near["mix_work"])], 3, 0, 8), ("the other one's state layer", [*a, other(b[0], work=near["states"])], 3, 0, 8),
                                                ("the other one's plan", [*a, b[0], other(b[1], work=near["work"])], 4, 6, 16), ("the other one's middle", [*a, b[0], other(b[1], middle=near["middle"])], 4, 6, 16),
                                                ("rows of the first one", [*a, other(b[0], hidden=hidden + 7 * 4096)], 3, 0, 8), ("rows right behind them", [*a, other(b[0], hidden=hidden + 8 * 4096)], 4, 6, 16),
                                                ("streams of the first one", [*a, other(b[0], wide=wide + 7 * 32768)], 3, 0, 8)):
        taken, _ = libs.join(calls)
        assert (taken.launches, taken.heads, taken.rows) == (launches, second, rows), (what, taken.launches, taken.heads, taken.rows)
    print("the list takes what a walk can do, and nothing else", flush=True)


def times(capture: Path, folder: Path, specs: list[str]) -> None:
    card, pack = Card(0), moe.Pack(folder / "rank0.hpk")
    text, wide, gains = inputs(capture)
    layers = tuple(i for i in range(1, 12) if i % 4 != 3)
    weights = Weights(card, pack, layers, 1)  # one router for all: so every layer has as many experts
    start = {"before": np.zeros((SLOTS, delta.HEADS, delta.WIDE, delta.WIDE), FLOAT), "tail": np.zeros((SLOTS, delta.PAST, delta.MIXED), HALF)}
    lines, labels, keep = [], [], []
    for spec in specs:
        name, _, libs = spec.partition("=")
        libs, _, form = libs.partition(":")
        many, _, each = (form or "1x8").rpartition("+")
        chats, n = (int(v) for v in each.split("x"))
        library, w = Libraries(card, Path(libs)), World(card, weights, start)
        w.begin(*(np.concatenate([v[-MOST:]] * COMPANIES) for v in (text, wide, gains)), np.tile(np.array([5, 0, 0, 0], np.uint32), (SLOTS, 1)))
        calls = [w.call(library, kind, i, [(company * chats + c, n) for c in range(chats)], company) for company in range(int(many or 1)) for i in layers for kind in ("state", "experts")]
        if name.startswith("walk"):
            taken, steps = library.join(calls)
            assert taken.launches == len(calls)
            whole = np.zeros((256, 48), np.uint32)
            whole[: len(steps)] = steps
            w.list.put(whole)
            line = [library.walk.door("qwen_layers", steps=taken.steps, second=taken.heads, rows=taken.rows, list=w.list, counts=w.counts)]
        else:
            line = [lambda call=call, library=library: library.go(call) for call in calls]
        keep.append((library, w)), labels.append(f"{name} {form or '1x8'}"), lines.append(moe.record(card, line))
    laps = []
    for _ in range(17):
        row = []
        for go in lines:
            card.wait()
            time.sleep(0.008)  # as in a round of the engine the card rests between two launches of this part
            row.append(card.microseconds(go, 1) / len(layers))
        laps.append(row)
    laps = np.array(laps[1:])
    for i, name in enumerate(labels):
        off = laps[:, i] - laps[:, 0]
        print(f"{name:24} {np.median(laps[:, i]):7.2f} us a layer" + (f"   {np.median(off):+.2f} (laps {off.min():+.2f} to {off.max():+.2f})" if i else ""), flush=True)
    assert not any(w.state.get().any() for _, w in keep), "a fault"


def inputs(capture: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    take: Callable[..., np.ndarray] = lambda name, kind, *shape: np.fromfile(capture / name, kind).reshape(-1, *shape)
    return take("multiply_half_rows.input.in", HALF, HIDDEN), take("state_inject.wide.in", FLOAT, STREAMS, HIDDEN), take("state_inject.gains.in", FLOAT, STREAMS)


def main(libs: Path, capture: Path, folder: Path, walk: Path | None) -> None:
    text, wide, gains = inputs(capture)
    card = Card(0)
    print(card.name, flush=True)
    library = Libraries(card, libs, walk)
    dice = np.random.default_rng(3)
    start = {"before": dice.standard_normal((SLOTS, delta.HEADS, delta.WIDE, delta.WIDE), FLOAT) / 8, "tail": dice.standard_normal((SLOTS, delta.PAST, delta.MIXED), FLOAT).astype(HALF)}
    for rank in range(CARDS):
        weights = Weights(card, moe.Pack(folder / f"rank{rank}.hpk"))
        if not rank:
            lists(card, library, weights, start)
        rounds(card, library, weights, start, text, wide, gains, 40)
        for of in weights.of.values():
            for room in of.values():
                room.get(), room.free()
    print("PASS")


if __name__ == "__main__":
    if sys.argv[4:5] == ["--times"]:
        times(Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[5:])
    else:
        main(*(Path(p) for p in sys.argv[1:4]), Path(sys.argv[5]) if sys.argv[4:5] == ["--round"] else None)
