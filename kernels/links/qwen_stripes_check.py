# SPDX-License-Identifier: Apache-2.0
"""qwen_stripes_check.py LIB QWEN_TEST_ROOT [--cards 0,0,0,0] [--rows ...] [--times]: between two halves of a layer, for a prompt of 64 rows and more.

Four ranks, each with a queue of its own, on as many cards as named. Real rows, weights and streams of a layer; everything is held
against FP64: a share may be off by what rounding it to a half costs, the streams by what four such shares cost (and once more by
a rounding, where they are kept as halves), the finished rows and the gains by little more than one rounding. All four cards end with the same rows, and a row has the same bits in every
prompt of 512 rows and more that it stands in, and the same in every shorter one. From 2,048 rows on the heads' rows can also come to their own card before they are multiplied
(own heads): then one share is the whole. --times: microseconds of the doors, all four cards at once."""
from __future__ import annotations

import argparse
import ctypes as C
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "test"))
from card import Card, Gate, Kind, Room  # noqa: E402
from qwen_check import matrix, read_weights  # noqa: E402

CARDS, WIDTH, STREAMS = 4, 2048, 4
LOW = 16  # the streams as halves: a sixteenth of them
HALF, FLOAT = np.float16, np.float32
MIXTURE = np.array([.5, -.2, .4, .3])  # how the routed experts' part is spread over the cards
EXPERTS = np.array([.5, .4, -.3, .1, .35, -.2, .25, -.1])  # and over a row's eight experts: no four of them add up to nothing


def off(got: np.ndarray, want: np.ndarray) -> float:
    """The norm of the error against the norm of what is wanted, for the worst row."""
    a, b = (x.astype(np.float64).reshape(len(want), -1) for x in (got, want))
    assert np.isfinite(a).all(), "not a number"
    return float((np.linalg.norm(a - b, axis=1) / np.linalg.norm(b, axis=1)).max())


class Layer:
    """The recorded rows, and what comes of them in FP64."""

    def __init__(self, root: Path) -> None:
        folder, image = root / "capture-129", root / "cut/rank0.hpk"

        def load(name: str, width: int, kind: type) -> np.ndarray:
            return np.fromfile(folder / name, kind).reshape(-1, width)

        self.projection = matrix(image, "layers.1.linear_attn.out_proj.weight", (WIDTH, 4096))
        self.input = load("state_delta.output.out", 4096, HALF)
        before = load("experts_shared.hidden.in", WIDTH, HALF).astype(np.float64)
        shared = read_weights(image, json.loads((folder / "experts_shared.json").read_text()))
        gate, up = (before @ shared[k].reshape(512, WIDTH).astype(np.float64).T for k in ("gate", "up"))
        self.shared_down = shared["down"].reshape(WIDTH, 512)
        self.middle = (gate / (1 + np.exp(-gate)) * up).astype(HALF)
        self.gain = (1 / (1 + np.exp(-(before @ shared["bypass"].astype(np.float64))))).astype(FLOAT)
        routed = load("experts_shared.routed.in", WIDTH, FLOAT)
        self.parts = (MIXTURE[:, None, None, None] * EXPERTS[:, None] * routed[:, None]).astype(HALF)  # [card][row][expert][column]
        self.wide = load("state_inject.wide.in", STREAMS * WIDTH, FLOAT)
        self.gains = load("state_inject.gains.in", STREAMS, FLOAT)
        self.weights = read_weights(image, json.loads((folder / "state_mix.json").read_text()))
        self.rows = len(self.input)

    def shares(self, experts: bool) -> np.ndarray:
        """What each card adds to every row."""
        whole = (self.middle, self.shared_down) if experts else (self.input, self.projection)
        x, w = (np.stack(np.split(m.astype(np.float64), CARDS, 1)) for m in whole)
        part = np.einsum("krc,kwc->krw", x, w)
        return self.parts.astype(np.float64).sum(2) + self.gain[:, None] * part if experts else part

    def finished(self, total: np.ndarray, block: bool, exact: bool) -> dict[str, np.ndarray]:
        w = {k: v.astype(np.float64) for k, v in self.weights.items()}
        start = self.wide if exact else (self.wide / LOW).astype(HALF).astype(np.float64) * LOW
        wide = start.reshape(-1, STREAMS, WIDTH) + self.gains.astype(np.float64)[..., None] * total[:, None]
        even = wide / np.sqrt((wide**2).mean(-1, keepdims=True) + 1e-6) * (1 + w["norm"].reshape(STREAMS, WIDTH))
        flat = even.reshape(len(even), -1)
        silu = .25 * flat @ w["down"].reshape(256, -1).T
        silu /= 1 + np.exp(-silu)
        masks = 1 / (1 + np.exp(-silu @ w["up"].reshape(-1, 256).T))
        votes = 2 / (1 + np.exp(-.25 * flat @ w["block"].reshape(STREAMS, -1).T)) if block else np.zeros((len(even), STREAMS))
        return {"wide": wide.reshape(len(even), -1), "hidden": .25 * (even * masks.reshape(even.shape)).sum(1), "gains": votes}


class Rank:
    def __init__(self, number: int, rank: int, lib: Path, layer: Layer) -> None:
        self.card, self.rank = Card(number), rank
        self.context = C.c_void_p()
        self.card("cuCtxGetCurrent", C.byref(self.context))
        self.links, self.gate = Kind(self.card, lib, "links"), Gate(self.card)
        self.box, self.mail = Room(self.card, np.zeros(256, np.uint8)), Room(self.card, np.zeros(768, np.uint8))
        self.weights = {k: Room(self.card, v) for k, v in layer.weights.items()}
        self.matrix, self.down = Room(self.card, layer.projection), Room(self.card, layer.shared_down)

    def here(self) -> None:
        self.card("cuCtxSetCurrent", self.context)

    def hold(self, layer: Layer, n: int) -> None:
        """This card's part of `n` rows, the recorded ones again and again."""
        self.here()
        self.n, self.stripe = n, (n + CARDS - 1) // CARDS
        self.first = self.rank * self.stripe
        self.owned = min(self.stripe, n - self.first)
        all_rows = np.arange(n) % layer.rows
        mine = all_rows[self.first:self.first + self.owned]
        k = self.rank
        self.rooms = {name: Room(self.card, np.ascontiguousarray(v)) for name, v in dict(
            input=np.split(layer.input, CARDS, 1)[k][all_rows], middle=np.split(layer.middle, CARDS, 1)[k][all_rows], gain=layer.gain[all_rows],
            parts=layer.parts[k][all_rows], share=np.full((CARDS, self.stripe, WIDTH), np.nan, HALF), wide=layer.wide[mine], gains=layer.gains[mine],
            inner=np.concatenate([layer.input[mine], np.full((self.stripe - self.owned, 2 * WIDTH), np.nan, HALF)]),
            slim=(layer.wide[mine] / LOW).astype(HALF), hidden=np.full((n, WIDTH), np.nan, HALF), scratch=np.full((self.owned, 8448), np.nan, FLOAT)).items()}

    def doors(self, ranks: list[Rank], experts: bool, block: bool, exact: bool, own: bool = False) -> None:
        self.here()
        mail = {f"mail{i}": p.mail for i, p in enumerate(ranks)}
        r = self.rooms
        common = dict(rank=self.rank, cards=CARDS, rows=self.n, stripe=self.stripe, state=self.box)
        to = common | {f"share{i}": p.rooms["share"] for i, p in enumerate(ranks)}
        if experts:
            self.send = self.links.door("qwen_share_experts", **to, parts=r["parts"], middle=r["middle"], gain=r["gain"], down=self.down)
        elif own:
            self.send = self.links.door("qwen_own_heads", **common, **mail, owned=self.owned, inner=r["inner"], matrix=self.matrix, share=r["share"])
        else:
            self.send = self.links.door("qwen_share_heads", **to, input=r["input"], matrix=self.matrix)
        line = self.first * WIDTH * 2
        others = [p.rooms["hidden"].at + line for p in ranks if p is not self]
        self.mix = self.links.door("qwen_first_mix" if exact else "qwen_long_mix", **common, **({"wide": r["wide"]} if exact else {}), owned=self.owned, **mail, given=1 if own else CARDS, share=r["share"],
                                   **self.weights | ({} if block else {"block": None}), slim=r["slim"], gains=r["gains"], scratch=r["scratch"],
                                   hidden=r["hidden"].at + line, **{f"peer{i}": at for i, at in enumerate(others)})

    def results(self) -> dict[str, np.ndarray]:
        self.here()
        self.card.wait()
        fault = self.box.get().view(np.uint32)[0]
        assert not fault, f"card {self.rank} ended with fault {fault}"
        got = {k: v.get() for k, v in self.rooms.items()}
        self.mail.get()
        return got

    def free(self) -> None:
        self.here()
        for room in self.rooms.values():
            room.free()


def together(ranks: list[Rank], doors: list[str]) -> float:
    """All cards begin at once; the milliseconds of the last one."""
    for r in ranks:
        r.here()
        r.gate.close()
        r.card("cuEventRecord", r.card.start, r.card.queue)
        for name in doors:
            getattr(r, name)()
        r.card("cuEventRecord", r.card.stop, r.card.queue)
    for r in ranks:
        r.gate.open()
    spans = []
    for r in ranks:
        r.here()
        r.card.wait()
        ms = C.c_float()
        r.card("cuEventElapsedTime", C.byref(ms), r.card.start, r.card.stop)
        spans.append(ms.value)
    return max(spans)


def right(layer: Layer, ranks: list[Rank], n: int, experts: bool, block: bool, exact: bool, seen: dict[tuple[bool, ...], dict[str, np.ndarray]], own: bool = False) -> None:
    for r in ranks:
        r.hold(layer, n)
    for r in ranks:
        r.doors(ranks, experts, block, exact, own)
    together(ranks, ["send", "mix"])
    got = [r.results() for r in ranks]
    parts = layer.shares(experts)
    if own:
        parts = parts.sum(0, keepdims=True)
        assert all(np.isnan(g["share"].reshape(-1)[r.owned * WIDTH:]).all() for r, g in zip(ranks, got)), "own heads: numbers behind the card's last row"
    # The best that halves can do.
    halves = parts.astype(HALF)
    want, best = (layer.finished(p.astype(np.float64).sum(0), block, exact) for p in (parts, halves))
    ids = np.arange(n) % layer.rows
    share = np.stack([np.concatenate([g["share"][k][:r.owned] for r, g in zip(ranks, got)]) for k in range(len(parts))])
    whole = {k: np.concatenate([g[k] for g in got]) for k in ("wide", "slim", "gains")} | {"hidden": got[0]["hidden"]}
    for of in (want, best):
        of["slim"] = of["wide"] / LOW
    best["slim"] = best["slim"].astype(HALF)
    for r, g in zip(ranks, got):
        assert np.array_equal(g["hidden"].view(np.uint16), whole["hidden"].view(np.uint16)), f"card {r.rank} has other finished rows than card 0"
    once = np.isin(np.arange(n), np.unique(ids, return_index=True)[1])
    for k, v in ({"share": share.swapaxes(0, 1)} | whole).items():
        assert np.array_equal(v, v[once][ids]), f"{k}: a row does not have the same bits everywhere"
        known = seen.setdefault((experts, block, exact, own, n < 512), {})
        assert k not in known or np.array_equal(known[k][:min(n, layer.rows)], v[once]), f"{k}: other bits than in another prompt"
        known.setdefault(k, v[once])
    few = slice(0, min(n, layer.rows))
    streams = ("wide", "slim") if exact else ("slim",)
    if not exact:
        assert np.array_equal(whole["wide"], layer.wide[ids]), "the streams in FP32 are not this read's"
    errors = {"share": max(off(share[k][once], parts[k][few]) for k in range(len(parts)))} | {k: off(whole[k][once], want[k][few]) for k in streams} | {
        "hidden": off(whole["hidden"][once], want["hidden"][few]), "gains": float(np.abs(whole["gains"][once] - want["gains"][few]).max())}
    bars = {"share": 1.05 * max(off(halves[k][few], parts[k][few]) for k in range(len(parts)))} | {k: 1.05 * off(best[k][few], want[k][few]) for k in streams} | {
            "hidden": 2.5 * off(want["hidden"][few].astype(HALF), want["hidden"][few]), "gains": 2.0**-11}
    line = ", ".join(f"{k} {errors[k]:.2e} (bar {bars[k]:.2e})" for k in errors)
    print(f"{n:5} rows, {'experts' if experts else 'own heads' if own else 'heads'}{', first layer' if exact else ''}{'' if block else ', no gains'}: {line}", flush=True)
    assert all(errors[k] <= bars[k] for k in errors), "over the bar"
    if not block:
        assert not whole["gains"].any()
    for r in ranks:
        r.free()


def times(layer: Layer, ranks: list[Rank], rows: list[int]) -> None:
    for n in rows:
        for r in ranks:
            r.hold(layer, n)
        for of in ("heads", "own heads", "experts"):
            if of == "own heads" and n < 2048:
                continue
            for r in ranks:
                r.doors(ranks, of == "experts", True, False, of == "own heads")
            for name in ("send", "mix"):
                laps = sorted(together(ranks, [name] * 20) * 1000 / 20 for _ in range(7))
                print(f"{n:5} rows, {of}, {name}: {laps[3]:.1f} us ({laps[0]:.1f} to {laps[-1]:.1f})", flush=True)
        for r in ranks:
            r.results()
            r.free()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("lib", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("--cards", default="0,0,0,0")
    parser.add_argument("--rows", default="512,513,900,1023,1024,1025,1027,2048,3001,4095,4096,511,384,64,65,115,128,129,255,256")
    parser.add_argument("--times", action="store_true")
    given = parser.parse_args()
    layer = Layer(given.root)
    ranks = [Rank(int(c), i, given.lib, layer) for i, c in enumerate(given.cards.split(","))]
    for r in ranks:
        r.here()
        for p in ranks:
            if p.context.value != r.context.value:
                r.card("cuCtxEnablePeerAccess", p.context, 0)
    rows = [int(n) for n in given.rows.split(",")]
    if given.times:
        times(layer, ranks, rows)
    else:
        seen: dict = {}
        for n in rows:
            right(layer, ranks, n, False, True, True, seen)
            right(layer, ranks, n, False, True, False, seen)
            right(layer, ranks, n, True, n % 2 == 0, False, seen)
            if n >= 2048:
                right(layer, ranks, n, False, True, True, seen, own=True)
                right(layer, ranks, n, False, True, False, seen, own=True)
        print("all right")
