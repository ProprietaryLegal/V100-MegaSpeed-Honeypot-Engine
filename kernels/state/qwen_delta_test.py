# SPDX-License-Identifier: Apache-2.0
"""qwen_delta_test.py LIBS CAPTURE PACKS [OLDLIBS]: all of a state layer before its experts in one launch, on real weights, rows and a real state.
qwen_delta_test.py - CAPTURE PACKS --times LAYERS NAME=LIBS...: how long, on a V100.

CAPTURE holds the Transformers states of layer 1 behind more than eight words (crates/qwen4/tests/capture.py), PACKS the four cards' packs.
The last eight rows are the round; all before them make the state it begins with, in FP64. One card plays the four ranks one after the other
(links/tests/qwen_letters.py). What the layer puts out and the state behind every row are held against FP64; the
programs before this one are held against the same numbers, and the new error may not be larger. Then the eight rows come once more in
other rounds: a row has the same bits in all of them, and so has the state, whether a launch brings in one row, some or all, or the program
that settles the states before a pass that reads.
--times: over so many layers, recorded as the engine records a round, by turns with other libraries of this program or, for a name that begins
with "old", with the programs before it, which end where the last matrix begins. The card is told its own words as those of the three others."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

KERNELS = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(KERNELS / p) for p in ("test", "links/tests", "experts/test")]
from card import Card, Kind, Room  # noqa: E402
from qwen_letters import CARDS, FLOAT, HALF, HIDDEN, LETTER, POST, ROWS, STREAMS, Rank, Said, alike, errors, mixed, same, sigmoid, told  # noqa: E402
from qwen_moe import Pack, mixer, record, silu  # noqa: E402

WIDE, PAST = 128, 3
HEADS, VALUES, KEYS, MIXED = 32 // CARDS, 4096 // CARDS, 2048 // CARDS, 8192 // CARDS
TAPE = np.dtype([("window", HALF, (PAST + ROWS, MIXED)), ("keys", FLOAT, (ROWS, KEYS)), ("rises", FLOAT, (ROWS, VALUES)), ("stays", FLOAT, (ROWS, HEADS))])
PAGE = np.dtype([("mixed", FLOAT, (ROWS, MIXED)), ("gates", FLOAT, (2, ROWS, HEADS)), ("found", FLOAT, (ROWS, VALUES)), ("output", HALF, (ROWS, VALUES))])
WORK = np.dtype([("page", np.uint32), ("next", np.uint32), ("through", np.uint32), ("spare", np.uint32, 61), ("pages", PAGE, 2)])
assert TAPE.itemsize == 94464 and WORK.itemsize == 230656
FRESH = 32


def weights(pack: Pack, layer: int) -> dict[str, np.ndarray]:
    of, p = f"layers.{layer}.linear_attn.", pack
    matrix = p.run([f"{of}in_proj_{n}.weight" for n in ("qkv", "z", "b", "a")]).view(HALF).reshape(-1, HIDDEN)
    return {"matrix": matrix, "last": p.half(of + "out_proj.weight"), "conv": p.half(of + "conv1d.weight").reshape(-1, PAST + 1), "decay": p.half(of + "A_log"),
            "bias": p.half(of + "dt_bias"), "norm": p.half(of + "norm.weight")}


def whole(x: np.ndarray, past: np.ndarray, state: np.ndarray, weigh: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """The layer in FP64, all heads."""
    w = {k: v.astype(np.float64) for k, v in weigh.items()}
    raw = x.astype(np.float64) @ w["matrix"].T
    window = np.concatenate([past.astype(np.float64), raw[:, :8192]])
    seen = silu(np.stack([(window[r : r + PAST + 1] * w["conv"].T).sum(0) for r in range(len(x))]))
    of_heads = lambda a: a.reshape(len(x), -1, WIDE)  # noqa: E731
    normed = lambda a: a / np.sqrt((a**2).sum(-1, keepdims=True) + 1e-6)  # noqa: E731
    query, key, value, gate = normed(of_heads(seen[:, :2048])), normed(of_heads(seen[:, 2048:4096])), of_heads(seen[:, 4096:]), sigmoid(of_heads(raw[:, 8192:12288]))
    comes, stays = sigmoid(raw[:, 12288:12320]), np.exp(-np.exp(w["decay"]) * np.logaddexp(0, raw[:, 12320:] + w["bias"]))
    state, states, output = state.astype(np.float64), [], []  # states: behind the last eight rows
    for r in range(len(x)):
        k, q = np.repeat(key[r], 2, 0), np.repeat(query[r], 2, 0)
        rise = (value[r] - stays[r][:, None] * np.einsum("hk,hkv->hv", k, state)) * comes[r][:, None]
        state = stays[r][:, None, None] * state + k[:, :, None] * rise[:, None]
        states = [*states[1 - ROWS :], state]
        found = np.einsum("hk,hkv->hv", q, state) / np.sqrt(WIDE)
        output.append(found / np.sqrt((found**2).mean(-1, keepdims=True) + 1e-6) * w["norm"] * gate[r])
    output = np.stack(output).reshape(len(x), -1)
    parts = np.stack([output[:, own(r, VALUES)] @ w["last"][:, own(r, VALUES)].T for r in range(CARDS)])
    return {"raw": raw, "states": np.stack(states), "output": output, "parts": parts}


def own(rank: int, each: int) -> slice:
    return slice(rank * each, (rank + 1) * each)


def of_rank(rank: int, a: np.ndarray) -> np.ndarray:
    """A card's queries, keys and values out of the projected rows."""
    return np.ascontiguousarray(np.concatenate([a[:, 2048 * b :][:, own(rank, w)] for b, w in ((0, KEYS), (1, KEYS), (2, VALUES))], 1))


class Layer(Rank):
    def __init__(self, card: Card, kind: Kind, rank: int, x: np.ndarray, past: np.ndarray, state: np.ndarray, wide: np.ndarray, gains: np.ndarray, w: dict[str, np.ndarray], mix: dict[str, Room]) -> None:
        super().__init__(card, rank, wide, gains, "mixed")
        heads = own(rank, HEADS)
        self.kind, self.x, self.begin = kind, x, np.ascontiguousarray(state[heads])
        self.w = {k: Room(card, np.ascontiguousarray(v[heads] if k in ("decay", "bias") else v)) for k, v in w.items() if k not in ("matrix", "last")}
        self.w |= {f"mix_{k}": v for k, v in mix.items()}
        self.hidden, self.tail = Room(card, x), Room(card, of_rank(rank, past))
        self.before, self.pending = Room(card, self.begin), Room(card, np.zeros(4, np.uint32))
        self.tapes, self.between = Room(card, np.full(2 * TAPE.itemsize, 77, np.uint8)), Room(card, np.zeros(WORK.itemsize // 4, np.uint32))
        self.turn = 0

    def run(self, first: int, rows: int, page: int, others: Said, pending: int, big: dict[str, Room]) -> Said:
        """The rows from `first` on, as a round of so many."""
        self.pending.put(np.array([pending, 0, 0, 0], np.uint32))
        of = np.roll(np.arange(ROWS), -first)
        self.hidden.put(self.x[of])
        start = self.start
        self.start = {k: v[of] for k, v in start.items()}
        door = self.kind.door("qwen_delta", rank=self.rank, rows=rows, state=self.state, hidden=self.hidden, pending=self.pending, before=self.before, tail=self.tail,
                              tapes=self.tapes, mix_work=self.work, work=self.between, **self.names(), **self.has, **self.w, **big)
        said = self.go(door, rows, page, {k: v[:, first:] for k, v in others.items()}, True)
        self.start, self.turn = start, self.turn + 1
        work = self.between.get().view(WORK)[0]
        assert work["page"] == self.turn and not work["next"] and not work["through"], "the counts"
        here, old = work["pages"][(self.turn - 1) % 2], work["pages"][self.turn % 2]
        assert not np.ascontiguousarray(old).view(np.uint8).any(), "the page of the turn before is not empty"
        said["output"] = here["output"][:rows].copy()
        assert not here["output"][rows:].any() and not here["found"][rows:].any() and not here["mixed"][rows:].any(), "a row that the round does not have"
        return said


def settled(kind: Kind, r: Layer, behind: list[np.ndarray], window: np.ndarray, big: dict[str, Room], others: Said) -> None:
    """The program for all layers, here two: this one is the second."""
    r.before.put(r.begin)
    r.run(0, ROWS, 0, others, FRESH + 16, big)
    tape = r.tapes.get()
    tapes, pending = Room(r.card, np.concatenate([np.full_like(tape, 9), tape])), Room(r.card, np.zeros(4, np.uint32))
    for stay in (*range(ROWS + 1), FRESH):
        first = np.stack([np.full_like(r.begin, 5), r.begin]), np.full((2, PAST, MIXED), 3, HALF)
        before, tail = (Room(r.card, a) for a in first)
        pending.put(np.array([stay, 0, 0, 0], np.uint32))
        kind.door("qwen_settle", layers=2, pending=pending, tapes=tapes, before=before, tail=tail)()
        r.card.wait()
        if stay == FRESH:
            assert same(before.get(), first[0]) and same(tail.get(), first[1]), "a fresh state was written"
            continue
        assert same(before.get()[1], behind[stay]), f"rank {r.rank}: {stay} settled rows give another state than a round"
        assert same(tail.get()[1], tape.view(TAPE)[0]["window"][stay : stay + PAST]) and errors(tail.get()[1], window[stay : stay + PAST])[0] < 5e-4, "the past"
    tapes.get()


def today(card: Card, old: Kind, rank: int, x: np.ndarray, past: np.ndarray, state: np.ndarray, w: dict[str, np.ndarray], matrix: Room) -> tuple[np.ndarray, np.ndarray]:
    room = lambda *shape, kind=HALF: Room(card, np.zeros(shape, kind))  # noqa: E731
    heads, projected = own(rank, HEADS), room(ROWS, 12352 // CARDS)
    old.door("delta_project", rank=rank, cards=CARDS, rows=ROWS, hidden=Room(card, x), matrix=matrix, projected=projected)()
    output, matrices = room(ROWS, VALUES), room(ROWS, HEADS, WIDE, WIDE, kind=FLOAT)
    old.door("delta_part", rank=rank, cards=CARDS, rows=ROWS, keep=ROWS, projected=projected, conv=Room(card, np.ascontiguousarray(w["conv"])), decay=Room(card, np.ascontiguousarray(w["decay"][heads])),
             bias=Room(card, np.ascontiguousarray(w["bias"][heads])), norm=Room(card, np.ascontiguousarray(w["norm"])), past=Room(card, of_rank(rank, past)),
             before=Room(card, np.ascontiguousarray(state[heads])), history=room(ROWS, PAST, MIXED), matrices=matrices, output=output, scratch=room(ROWS, MIXED, kind=FLOAT))()
    card.wait()
    return output.get(), matrices.get()


def times(capture: Path, folder: Path, layers: int, specs: list[str]) -> None:
    text = np.fromfile(capture / "multiply_half_rows.input.in", HALF).reshape(-1, HIDDEN)[-ROWS:]
    card, pack = Card(0), Pack(folder / "rank0.hpk")
    room = lambda *shape, kind=FLOAT: Room(card, np.zeros(shape, kind))  # noqa: E731
    small = lambda a: Room(card, np.ascontiguousarray(a))  # noqa: E731
    numbers = [i for i in range(1, 2 * layers) if i % 4 != 3][:layers]
    each = [{k: small(v[:HEADS] if k in ("decay", "bias") else v) for k, v in weights(pack, i).items()} for i in numbers]
    mixes = [{f"mix_{k}": Room(card, v) for k, v in mixer(pack, f"layers.{i}.mlp_hyper_connection").items()} for i in numbers]
    states, tails, tapes = [room(HEADS, WIDE, WIDE) for _ in numbers], [room(PAST, MIXED, kind=HALF) for _ in numbers], [room(2 * TAPE.itemsize, kind=np.uint8) for _ in numbers]
    hidden, mixed_, state, post = small(text), room(ROWS, HIDDEN, kind=HALF), room(256, kind=np.uint8), room(POST.itemsize, kind=np.uint8)
    posts, wide, gains = {f"post{k}": post.at + k * LETTER.itemsize for k in range(CARDS)}, room(ROWS, STREAMS, HIDDEN), room(ROWS, STREAMS)
    mix_work, work, pending = room(36960), room(WORK.itemsize // 4, kind=np.uint32), small(np.array([5, 0, 0, 0], np.uint32))
    old = {"projected": room(ROWS, 12352 // CARDS, kind=HALF), "output": room(ROWS, VALUES, kind=HALF), "matrices": room(ROWS, HEADS, WIDE, WIDE), "history": room(ROWS, PAST, MIXED, kind=HALF),
           "scratch": room(ROWS, MIXED)}
    labels, rounds, laps = [], [], []
    for spec in specs:
        name, libs = spec.split("=")
        kind, line = Kind(card, Path(libs), "state"), []
        for w, m, s, t, p in zip(each, mixes, states, tails, tapes):
            if name.startswith("old"):
                line += [kind.door("delta_project", rank=0, cards=CARDS, rows=ROWS, hidden=hidden, matrix=w["matrix"], projected=old["projected"]),
                         kind.door("delta_part", rank=0, cards=CARDS, rows=ROWS, keep=ROWS, past=t, before=s, **{k: w[k] for k in ("conv", "decay", "bias", "norm")}, **old)]
            else:
                line.append(kind.door("qwen_delta", rank=0, rows=ROWS, state=state, hidden=hidden, pending=pending, before=s, tail=t, tapes=p, wide=wide, gains=gains, mixed=mixed_,
                                      mix_work=mix_work, work=work, **posts, **w, **m))
        labels.append(name), rounds.append(record(card, line))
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
    text = take("multiply_half_rows.input.in", HALF, -1, HIDDEN)
    x, wide, gains = text[-ROWS:], take("state_inject.wide.in", FLOAT, -1, STREAMS, HIDDEN)[-ROWS:], take("state_inject.gains.in", FLOAT, -1, STREAMS)[-ROWS:]
    pack = Pack(folder / "rank0.hpk")
    w, mix = weights(pack, 1), mixer(pack, "layers.1.mlp_hyper_connection")
    first = whole(text[:-ROWS], take("state_delta.past.in", HALF, PAST, 8192), take("state_delta.before.in", FLOAT, 32, WIDE, WIDE), w)
    past, state = first["raw"][-PAST:, :8192].astype(HALF), first["states"][-1].astype(FLOAT)
    assert past.any() and state.any(), "a round at the beginning of a text shows nothing"
    want = whole(x, past, state, w)
    assert errors(want["raw"], take("multiply_half_rows.output.out", HALF, -1, 12352)[-ROWS:])[0] < 1e-3, "this is not the layer of the capture"
    off = errors(want["output"], take("state_delta.output.out", HALF, -1, 4096)[-ROWS:])
    print("FP64 against Transformers' own: {:.3e} of the whole, largest {:.3e}".format(*off))
    assert off[0] < 5e-3, "FP64 has something else than Transformers"
    after = mixed(wide, gains, want["parts"].sum(0), mix)
    card = Card(0)
    print(card.name, flush=True)
    kind, old = Kind(card, libs, "state"), Kind(card, oldlibs, "state") if oldlibs else None
    big = {k: Room(card, np.ascontiguousarray(w[k])) for k in ("matrix", "last")}
    rooms = {k: Room(card, v) for k, v in mix.items()}
    ranks = [Layer(card, kind, r, x, past, state, wide, gains, w, rooms) for r in range(CARDS)]
    others = {**told(after), "sums": want["parts"].astype(HALF)}
    for lap in range(4):  # until all that the ranks tell each other is what they say themselves
        said = [r.run(0, ROWS, lap % 3, others, FRESH + 16 * (lap % 2), big) for r in ranks]
        others = {k: np.stack([s[k] for s in said]) for k in ("sums", "inner", "gains", "hidden")}
    alike(said)
    assert all(same(r.before.get(), r.begin) for r in ranks), "a fresh state was written"
    print("four ranks alike", flush=True)

    # The same rows in other rounds. The tape of the last lap is number 0.
    behind = [[r.begin] + [None] * ROWS for r in ranks]
    for k, r in enumerate(ranks):
        full = said[r.rank]

        def check(got: Said, first: int, rows: int) -> None:
            for key, value in got.items():
                assert same(value, full[key][first : first + rows]), f"rank {r.rank}: rows {first} to {first + rows - 1} have other bits in {key} than in a round of eight"

        for rows in range(ROWS, 0, -1):  # from the same beginning
            check(r.run(0, rows, rows % 3, others, FRESH + 16 * (rows % 2), big), 0, rows)
        for first in range(ROWS):  # one row at a time
            check(r.run(first, 1, first % 3, others, 16 * (first % 2 ^ 1) + 1 if first else FRESH + 16, big), first, 1)
            now = r.before.get()
            assert behind[k][first] is None or same(now, behind[k][first])
            behind[k][first] = now
        for stay in range(ROWS):  # eight at once, some stay, then the rest
            r.before.put(r.begin)
            r.run(0, ROWS, 0, others, FRESH + 16, big)
            check(r.run(stay, ROWS - stay, 1, others, stay, big), stay, ROWS - stay)
            assert same(r.before.get(), behind[k][stay]), f"rank {r.rank}: the state behind {stay} rows depends on the rounds they came in"
            if stay:  # the rounds after that take their past from the tape of this one
                more = min(2, ROWS - stay)
                check(r.run(stay + more, ROWS - stay - more, 2, others, 16 + more, big), stay + more, ROWS - stay - more) if stay + more < ROWS else None
        r.before.put(r.begin)
        r.run(0, ROWS, 0, others, FRESH + 16, big)
        r.run(0, 1, 1, others, ROWS, big)  # all eight stayed; what comes behind them is of no interest
        behind[k][ROWS] = r.before.get()
        settled(kind, r, behind[k], of_rank(r.rank, np.concatenate([past, want["raw"][:, :8192]])), big, others)
    print("a row has the same bits in every round, and so has the state", flush=True)

    ours, theirs = np.concatenate([s["output"] for s in said], 1), None
    states = np.concatenate([b[ROWS] for b in behind])
    if old:
        parts = [today(card, old, r, x, past, state, w, big["matrix"]) for r in range(CARDS)]
        theirs, their_states = np.concatenate([p[0] for p in parts], 1), np.concatenate([p[1][-1] for p in parts])
    for name, got, was, wanted in (("output", ours, theirs, want["output"]), ("state", states, their_states if old else None, want["states"][-1])):
        a = errors(got, wanted)
        b = errors(was, wanted) if old else a
        print(f"{name:7} error {a[0]:.3e} of the whole, largest {a[1]:.3e}" + (f"; today's {b[0]:.3e}, {b[1]:.3e}" if old else ""), flush=True)
        assert a[0] <= b[0] * 1.02, f"{name}: a larger error than today's"
    sums = np.stack([s["sums"] for s in said]).astype(np.float64).sum(0)
    print("sums    error {:.3e} of the whole; hidden rows {:.3e}, largest {:.3e}".format(errors(sums, want["parts"].sum(0))[0], *errors(said[0]["all"], after["hidden"])))
    for r in ranks:
        for room in (*r.w.values(), r.tail, *big.values()):
            room.get()
    print("PASS")


if __name__ == "__main__":
    if sys.argv[4:5] == ["--times"]:
        times(Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[5]), sys.argv[6:])
        sys.exit()
    main(*(Path(p) for p in sys.argv[1:4]), Path(sys.argv[4]) if len(sys.argv) > 4 else None)
