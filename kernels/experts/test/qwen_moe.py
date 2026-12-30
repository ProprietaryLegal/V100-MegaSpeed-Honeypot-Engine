# SPDX-License-Identifier: Apache-2.0
"""qwen_moe.py LIBS CAPTURE PACKS [OLDLIBS]: a Qwen4 round's experts and the mixer behind them in one launch, on real weights and a real round's rows.
qwen_moe.py - CAPTURE PACKS --times LAYERS NAME=LIBS[:ROWS]...: how long, on a V100; eight rows if none are named.

LIBS holds libhoneypot_experts.so, CAPTURE the Transformers states of layer 1 (crates/qwen4/tests/capture.py; its last sixteen rows are taken),
PACKS the four cards' packs.
One card plays the four ranks one after the other, each with its own pack; the others' words are there before it starts, in the last lap as
the other ranks really said them (links/tests/qwen_letters.py). What the experts come to is held against FP64 worked out here from the packs'
codes; the three programs before it, which take eight rows, are held against the same numbers, and the new error of these rows may not be
larger; that of the second eight has a bound of its own. A row has the same bits with one row and with sixteen, whatever its neighbours
choose; all four cards get the same; nothing else is written.
--times: over so many layers with experts of their own, recorded as the engine records a round, by turns with other libraries of these
programs, or, for a name that begins with "old", with the three programs before it, which end where the mixer begins. The card is told its own
words as those of the three others: so nobody is late, and what is missing is the way from card to card."""
from __future__ import annotations

import ctypes as C
import json
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np

KERNELS = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(KERNELS / p) for p in ("test", "links/tests")]
from card import Card, Kind, Room  # noqa: E402
from qwen_letters import CARDS, FLOAT, HALF, HIDDEN, LETTER, MOST as LINES, POST, ROWS, STREAMS, WORK, Rank, Said, alike, errors, mixed, rounded, same, told  # noqa: E402

EXPERTS, WIDTH, MOST, WORD = 256, 128, 512, np.int32
COLUMN = np.array([lane % 4 + 4 * (lane // 8) + 16 * (lane // 4 % 2) for lane in range(32)])  # docs/formats.md: where a logical row lies
ORDER = [0, 2, 4, 6, 1, 3, 5, 7, 8, 10, 12, 14, 9, 11, 13, 15]
STEPS = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6])


class Pack:
    def __init__(self, path: Path) -> None:
        with path.open("rb") as file:
            file.seek(12)
            size = int.from_bytes(file.read(4), "little")
            file.seek(24)
            head = json.loads(file.read(size))
        self.rank, self.cards = head["rank"], head["cards"]
        self.tensors = {t["name"]: t for t in head["tensors"]}
        self.data = np.memmap(path, np.uint8, "r", (24 + size + 2097151) // 2097152 * 2097152)

    def raw(self, name: str) -> np.ndarray:
        t = self.tensors[name]
        return self.data[t["offset"] : t["offset"] + t["bytes"]]

    def half(self, name: str) -> np.ndarray:
        return self.raw(name).view(HALF).reshape(self.tensors[name]["shape"])

    def run(self, names: list[str]) -> np.ndarray:
        """Tensors that lie one behind the other."""
        parts = [self.tensors[n] for n in names]
        end = parts[-1]["offset"] + parts[-1]["bytes"]
        assert end - parts[0]["offset"] == sum(p["bytes"] for p in parts)
        return self.data[parts[0]["offset"] : end]

    def dense(self, name: str) -> np.ndarray:
        """A matrix of four-bit codes as FP64."""
        t = self.tensors[name]
        rows, width = t["shape"]
        lay = lambda a, *more: a.reshape(rows // 32, width // 16, 32, *more)[:, :, COLUMN]  # noqa: E731
        code = lay(self.raw(name), 8)
        nibble = np.stack((code & 15, code >> 4), -1).reshape(*code.shape[:3], 16)
        value = np.empty(nibble.shape)
        value[..., ORDER] = STEPS[nibble]
        scale = lay(self.raw(name + "_scale")).astype(np.int64)
        small = scale >> 3 & 15
        by = np.where(small > 0, (8 + (scale & 7)) * 2.0 ** (small - 10), (scale & 7) * 2.0**-9)
        return (value * by[..., None] * t["global_scale"]).transpose(0, 2, 1, 3).reshape(rows, width)


def names(layer: int, *kinds: str) -> list[str]:
    return [f"layers.{layer}.mlp.experts.{e}.{k}_proj.weight" for e in range(EXPERTS) for k in kinds]


def weights(card: Card, pack: Pack, layer: int, router_of: int | None = None) -> dict[str, Room]:
    """What the doors take of a layer. `router_of`: whose router decides, so that every layer of a timing has the same number of experts."""
    base, own = f"layers.{layer}.mlp.", slice(pack.rank * WIDTH, (pack.rank + 1) * WIDTH)
    data = {"router": pack.half(f"layers.{layer if router_of is None else router_of}.mlp.gate.weight"), "bypass": pack.half(base + "shared_expert_gate.weight"),
            "gate": pack.half(base + "shared_expert.gate_proj.weight")[own], "up": pack.half(base + "shared_expert.up_proj.weight")[own],
            "down": pack.half(base + "shared_expert.down_proj.weight")}
    for key, kinds in (("13", ("gate", "up")), ("2", ("down",))):
        many = names(layer, *kinds)
        data["w" + key], data["s" + key] = pack.run(many), pack.run([n + "_scale" for n in many])
        data["g" + key] = np.array([pack.tensors[n]["global_scale"] for n in many[:: len(kinds)]], FLOAT)
    return {k: Room(card, np.ascontiguousarray(v)) for k, v in data.items()}


def silu(x: np.ndarray) -> np.ndarray:
    return x / (1 + np.exp(-x))


def expected(packs: list[Pack], layer: int, x: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
    """The choice, and each card's share of the sum, in FP64 from the codes."""
    x, base = x.astype(np.float64), f"layers.{layer}.mlp."
    wide = lambda p, n: p.half(base + n + ".weight").astype(np.float64)  # noqa: E731
    score = x @ wide(packs[0], "gate").T
    ids = np.argsort(-score, 1, kind="stable")[:, :8]
    best = np.take_along_axis(score, ids, 1)
    share = np.exp(best - best[:, :1])
    share /= share.sum(1, keepdims=True)
    gain = 1 / (1 + np.exp(-x @ wide(packs[0], "shared_expert_gate")[0]))
    parts = []
    for p in packs:
        own = slice(p.rank * WIDTH, (p.rank + 1) * WIDTH)
        middle = silu(x @ wide(p, "shared_expert.gate_proj")[own].T) * (x @ wide(p, "shared_expert.up_proj")[own].T)
        total = gain[:, None] * (middle @ wide(p, "shared_expert.down_proj")[:, own].T)
        for e in np.unique(ids):
            gate, up, down = (p.dense(f"{base}experts.{e}.{k}_proj.weight") for k in ("gate", "up", "down"))
            for r, j in np.argwhere(ids == e):
                total[r] += share[r, j] * (down @ (silu(gate @ x[r]) * (up @ x[r])))
        parts.append(total)
    return ids, parts


def mixer(pack: Pack, name: str) -> dict[str, np.ndarray]:
    of = {"norm": ("hc_norm", 4, 2048), "down": ("input_mix_weight_down", 256, 8192), "up": ("input_mix_weight_up", 8192, 256), "block": ("block_inject_weight", 4, 8192)}
    return {k: np.ascontiguousarray(pack.half(f"{name}.{v}.weight")).reshape(shape) for k, (v, *shape) in of.items()}


class Moe(Rank):
    """A rank with what the one launch takes."""

    def __init__(self, card: Card, experts: Kind, rank: int, x: np.ndarray, wide: np.ndarray, gains: np.ndarray, w: dict[str, Room], mix: dict[str, Room]) -> None:
        super().__init__(card, rank, wide, gains, "mixed")
        self.hidden = Room(card, np.concatenate([x, np.full((LINES - len(x), HIDDEN), 5, HALF)]))
        room = lambda *shape, kind=FLOAT: Room(card, np.full(shape, 77, kind))  # noqa: E731
        self.kind, self.w, self.mix = experts, w, {f"mix_{k}": v for k, v in mix.items()}
        self.counts, self.sums = Room(card, np.zeros(352, np.uint32)), Room(card, np.zeros((64, 16, 32, 2), np.uint32))
        self.between = {"scores": room(16, 3, 32, 4), "jobs": room(129, 16), "middle": room(129, 16, 16, 8, kind=HALF)}

    def door(self, rows: int, posts: dict[str, object], w: dict[str, Room] | None = None) -> Callable[[], None]:
        return self.kind.door("qwen_moe", rank=self.rank, rows=rows, state=self.state, hidden=self.hidden, work=self.counts, sums=self.sums, mix_work=self.work, **posts, **self.has, **self.between,
                              **{**self.w, **self.mix, **(w or {})})

    def run(self, rows: int, page: int, others: Said) -> Said:
        said = self.go(self.door(rows, self.names()), rows, page, others, True)
        assert not self.counts.get().any() and not self.sums.get().any(), "the counts or the sums were left behind"
        return said


class Three:
    """One rank's memory for the programs before it, with its own mail and its neighbours'."""

    def __init__(self, card: Card, x: np.ndarray, peers: bool) -> None:
        self.card, room = card, lambda *shape, kind=FLOAT: Room(card, np.full(shape, 77, kind))  # noqa: E731
        self.hidden = Room(card, x)
        self.state = Room(card, np.zeros(256, np.uint8))
        self.mails = [Room(card, np.zeros(MOST * (768 + CARDS * 4096), np.uint8)) for _ in range(CARDS if peers else 1)]
        slots = ROWS * 8
        self.old = {"middle": room(ROWS, WIDTH, kind=HALF), "gain": room(ROWS), "weights": room(ROWS, 8), "perm": room(slots, kind=WORD), "ids": room(slots, kind=WORD),
                    "offsets": room(slots + 1, kind=WORD), "scores": room(ROWS, EXPERTS)}
        self.skinny = {"middle": room(slots, WIDTH, kind=HALF), "partial": room(slots, HIDDEN), "routed": room(ROWS, HIDDEN)}

    def doors(self, experts: Kind, rank: int, rows: int, w: dict[str, Room]) -> list[Callable[[], None]]:
        o, s = self.old, self.skinny
        # Without peers this card's own memory takes what goes to the others, each at a place of its own.
        at = [m.at for m in self.mails] if len(self.mails) == CARDS else [self.mails[0].at + (k - rank) * MOST * 2048 for k in range(CARDS)]
        mail = {"rank": rank, "cards": CARDS, "most": MOST, "columns": 1024, "state": self.state, **{f"mail{k}": a for k, a in enumerate(at)}}
        return [experts.door("qwen_route", rank=rank, cards=CARDS, rows=rows, hidden=self.hidden, **{k: w[k] for k in ("router", "gate", "up", "bypass")}, **o),
                experts.door("skinny", rows=rows, width=WIDTH, hidden=self.hidden, **{k: o[k] for k in ("weights", "perm", "ids", "offsets")},
                             **{k: w[k] for k in ("w13", "s13", "g13", "w2", "s2", "g2")}, **s),
                experts.door("qwen_send", **mail, rows=rows, routed=s["routed"], middle=o["middle"], gain=o["gain"], down=w["down"])]

    def posted(self, rank: int, rows: int) -> np.ndarray:
        self.card.wait()
        assert not self.state.get().any(), "a fault"
        words = self.mails[rank].get()[MOST * 768 :].view(np.uint32).reshape(2, CARDS, MOST, 256, 2)
        for m in self.mails:
            m.put(np.zeros(m.bytes, np.uint8))
        return words[0, rank, : rows * 8, :, 0].copy().view(FLOAT).reshape(rows, HIDDEN)


def right(card: Card, experts: Kind, old: Kind, x: np.ndarray, wide: np.ndarray, gains: np.ndarray, packs: list[Pack], ids: np.ndarray, parts: list[np.ndarray]) -> None:
    each = [weights(card, p, 1) for p in packs]
    # First the programs before it, which take eight rows.
    three, before = Three(card, x[:ROWS], True), np.zeros((ROWS, HIDDEN), FLOAT)
    for rank, w in enumerate(each):
        for go in three.doors(old, rank, ROWS, w):
            go()
        before += three.posted(rank, ROWS)
    exact, mix = np.array(parts), mixer(packs[0], "layers.2.attn_hyper_connection")
    want = mixed(wide, gains, exact.sum(0), mix)
    rooms = {k: Room(card, v) for k, v in mix.items()}
    ranks = [Moe(card, experts, r, x, wide, gains, w, rooms) for r, w in enumerate(each)]
    others = {**told(want), "sums": exact.astype(HALF)}
    for lap in range(4):  # the sums are known behind the first lap, the narrow side behind the second, the rows behind the third
        said = [r.run(len(x), lap % 3, others) for r in ranks]
        others = {k: np.stack([s[k] for s in said]) for k in others}
    alike(said)
    for r in ranks:
        for rows in range(len(x), 0, -1):
            few = r.run(rows, rows % 3, others)
            for k, v in few.items():
                assert same(v, said[r.rank][k][:rows]), f"rank {r.rank}, {rows} rows: other bits in {k} than with {len(x)}"
            chosen, lines = np.unique(ids[:rows]), ROWS if rows <= ROWS else LINES
            counts = r.between["jobs"].get().ravel()[: len(chosen) * lines].reshape(-1, lines)[:, :rows] != 0
            assert (counts == (ids[:rows] == chosen[:, None, None]).any(2)).all(), "the choice"
        print(f"rank {r.rank}: rows {len(x)} to 1 with the same bits, {len(np.unique(ids))} experts, share's error {errors(said[r.rank]['sums'], exact[r.rank])[0]:.3e}", flush=True)
    for held in (*each, rooms):
        for v in held.values():
            v.get()
    total = exact.sum(0)
    got = others["sums"].astype(np.float64).sum(0)
    ours, today, rows = errors(got[:ROWS], total[:ROWS]), errors(before.astype(HALF), total[:ROWS]), errors(said[0]["all"], want["hidden"])
    print("what the mixers add: error {:.3e} of the whole, largest {:.3e}; the programs before: {:.3e}, {:.3e}".format(*ours, *today))
    assert ours[0] <= today[0] * 1.02, "a larger error than the programs before"
    then = errors(got[ROWS:], total[ROWS:])
    print("the second eight rows: error {:.3e} of the whole, largest {:.3e}; the next hidden rows {:.3e}, {:.3e}".format(*then, *rows))
    assert then[0] <= rounded(total[ROWS:]) and rows[0] <= rounded(want["hidden"]), "the second eight rows or the next hidden ones are too far off"


class Making(C.Structure):
    _fields_ = [("flags", C.c_uint64), ("upload", C.c_void_p), ("culprit", C.c_void_p), ("result", C.c_int)]


def record(card: Card, line: list[Callable[[], None]]) -> Callable[[], None]:
    graph, exe, how = C.c_void_p(), C.c_void_p(), Making()
    card("cuStreamBeginCapture_v2", card.queue, 2)
    for go in line:
        go()
    card("cuStreamEndCapture", card.queue, C.byref(graph))
    card("cuGraphInstantiateWithParams", C.byref(exe), graph, C.byref(how))
    return lambda: card("cuGraphLaunch", exe, card.queue)


def times(card: Card, x: np.ndarray, wide: np.ndarray, gains: np.ndarray, pack: Pack, layers: int, specs: list[str]) -> None:
    import time

    each = [weights(card, pack, i, 1) for i in range(1, layers + 1)]
    rooms = [{k: Room(card, v) for k, v in mixer(pack, f"layers.{i + 1}.attn_hyper_connection").items()} for i in range(1, layers + 1)]
    three, laps, labels, rounds, keep = Three(card, x, False), [], [], [], []
    post = Room(card, np.zeros(POST.itemsize, np.uint8))
    posts = {f"post{k}": post.at + (k - pack.rank) * LETTER.itemsize for k in range(CARDS)}
    for spec in specs:
        name, folder = spec.split("=")
        folder, _, many = folder.partition(":")
        rows, kind, line = int(many or ROWS), Kind(card, Path(folder), "experts"), []
        for w, m in zip(each, rooms):
            if name.startswith("old"):
                line += three.doors(kind, pack.rank, rows, w)
                continue
            one = Moe(card, kind, pack.rank, x, wide, gains, w, m) if not keep or keep[-1].kind is not kind else keep[-1]
            keep.append(one)
            # Every layer gets the same rows, so that all choose as many experts.
            line.append(one.door(rows, posts, {**w, **{f"mix_{k}": v for k, v in m.items()}}))
        labels.append(f"{name} {rows} rows"), rounds.append((record(card, line), keep[-1] if keep else None))
    for turn in range(17):
        row = []
        for go, one in rounds:
            if one:
                one.afresh()
            card.wait()
            time.sleep(0.008)  # as in a round of the engine the card rests between two launches of this part
            row.append(card.microseconds(go, 1) / layers)
        laps.append(row)
    laps = np.array(laps[1:])
    med = np.median(laps, 0)
    for i, name in enumerate(labels):
        print(f"{name:24} {med[i]:7.2f} us a layer" + (f"   {med[i] - med[0]:+.2f} (laps {(laps[:, i] - laps[:, 0]).min():+.2f} to {(laps[:, i] - laps[:, 0]).max():+.2f})" if i else ""), flush=True)
    assert not three.state.get().any() and not any(k.state.get().any() for k in keep), "a fault"


if __name__ == "__main__":
    capture, folder = Path(sys.argv[2]), Path(sys.argv[3])
    x = np.fromfile(capture / "experts_route.hidden.in", HALF).reshape(-1, HIDDEN)[-LINES:]
    wide = np.fromfile(capture / "state_inject.wide.in", FLOAT).reshape(-1, STREAMS, HIDDEN)[-LINES:]
    gains = np.fromfile(capture / "state_inject.gains.in", FLOAT).reshape(-1, STREAMS)[-LINES:]
    if sys.argv[4:5] == ["--times"]:
        times(Card(0), x, wide, gains, Pack(folder / "rank0.hpk"), int(sys.argv[5]), sys.argv[6:])
    else:
        packs = [Pack(folder / f"rank{r}.hpk") for r in range(CARDS)]
        numbers = expected(packs, 1, x)  # before anything is on the card
        card = Card(0)
        print(card.name, flush=True)
        ours = Kind(card, Path(sys.argv[1]), "experts")
        right(card, ours, Kind(card, Path(sys.argv[4]), "experts") if len(sys.argv) > 4 else ours, x, wide, gains, packs, *numbers)
