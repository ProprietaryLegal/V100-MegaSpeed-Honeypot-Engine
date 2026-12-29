# SPDX-License-Identifier: Apache-2.0
"""six.py OURS OLD DATA [--times]: a DeepSeek round's router, choice, plan and experts in one launch beside the twelve-card build's seven programs.

OURS holds libhoneypot_experts.so, OLD the libraries of that build named below, which are not in here, DATA layerN.npz (six_inputs.py), sharedN.npz (shared_inputs.py) and halfN.npz
(streams_inputs.py): one served round's states, the router, the native records of the experts it chose, the shared expert's weights. All that
the round leaves must be equal, from six rows to one: the choice, its weights, the coefficients, every expert's result. Rows that are not
there leave no trace. --times: old and new by turns, only on a V100."""
from __future__ import annotations

import ctypes as C
import statistics
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[2] / "test"))
from card import Card, Kind, Room  # noqa: E402

HIDDEN, MIDDLE, EXPERTS, ROWS, ROUTES = 5120, 576, 384, 6, 36
HALF, WORD = np.float16, np.int32
# Lane l of a panel holds this column, and the codes of its sixteen values lie in this order.
COLUMN = np.array([8 * (lane >> 2 & 3) + (lane & 3) + 4 * (lane >> 4) for lane in range(32)])
ORDER = np.array([0, 2, 4, 6, 1, 3, 5, 7, 8, 10, 12, 14, 9, 11, 13, 15])
JOB = np.dtype([("expert", np.int16), ("first", np.uint8), ("rows", np.uint8), ("row", np.uint32), ("pick", np.uint32), ("jobs", WORD)])
PLANES = ("codes0", "high0", "scale0", "codes1", "high1", "scale1", "low", "step", "top")


def panels(codes: np.ndarray, scales: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """[N, K / 2] codes, the lower half byte first, and [N, K / 32] scales as docs/formats.md lays them for the tensor cores."""
    n, k = len(codes), codes.shape[1] * 2
    nibble = np.stack((codes & 15, codes >> 4), -1).reshape(n // 32, 32, k // 16, 16)[:, COLUMN][..., ORDER]
    packed = nibble[..., 0::2] | nibble[..., 1::2] << 4
    return packed.transpose(0, 2, 1, 3).reshape(-1), scales.reshape(n // 32, 32, -1)[:, COLUMN].transpose(0, 2, 1).reshape(-1)


class Bank:
    """Both matrices of all 384 experts, as ours has them and as the reference does: that shifts an expert's scales and keeps the shift."""

    def __init__(self, card: Card, data: dict[str, np.ndarray]) -> None:
        self.new, self.old = {}, {}
        records, chosen = data["records"], data["chosen"]
        at = np.cumsum([0] + [MIDDLE * HIDDEN // 2, MIDDLE * HIDDEN // 32] * 2 + [HIDDEN * MIDDLE // 2, HIDDEN * MIDDLE // 32])
        for name, columns, width, codes, scales in (("up", 2 * MIDDLE, HIDDEN, (0, 2), (1, 3)), ("down", HIDDEN, MIDDLE, (4,), (5,))):
            c, s = np.zeros((EXPERTS, columns * width // 2), np.uint8), np.full((EXPERTS, columns * width // 32), 127, np.uint8)
            moved, own = s.copy(), np.ones(EXPERTS, np.float32)
            for e, r in zip(chosen, records):
                parts = [np.concatenate([r[at[i] : at[i + 1]] for i in which]) for which in (codes, scales)]
                c[e], s[e] = panels(parts[0].reshape(columns, -1), parts[1].reshape(columns, -1))
                shift = max(113 - int(s[e].min()), -1)
                assert int(s[e].max()) + shift <= 142
                moved[e], own[e] = (s[e].astype(np.int32) + shift).astype(np.uint8), 2.0**-shift
            assert s[chosen].min() >= 99 and s[chosen].max() <= 128
            self.new[name] = (Room(card, c), Room(card, s))
            self.old[name] = (self.new[name][0], Room(card, moved), Room(card, own))


def pointers(*rooms: Room) -> C.Array:
    return (C.c_void_p * len(rooms))(*(r.at for r in rooms))


def good(code: int) -> None:
    if code:
        raise RuntimeError(f"an old program ended with {code}")


class Old:
    """The reference's six programs: plan, gate and up, activation with the third matrix; and the shared expert's three."""

    def __init__(self, folder: Path, card: Card) -> None:
        names = ("v41plan", "v41slimx_evict", "v41act6_evict", "v41lean6", "v41pass", "v41downq")
        self.plan_, self.up_, self.act_, self.lean_, self.pass_, self.last_ = (C.CDLL(str(folder / f"{name}.so")) for name in names)
        self.q = card.queue
        room = lambda *shape, kind=HALF: Room(card, np.full(shape, 77, kind))  # noqa: E731
        self.slots = Room(card, np.arange(EXPERTS, dtype=WORD))
        self.order = [room(36, kind=WORD), room(36, kind=WORD), room(37, kind=WORD)]  # the routes, the experts, where each begins
        self.middle, self.routes = room(ROUTES, 2 * MIDDLE), room(ROUTES, HIDDEN)
        self.gate, self.up, self.passed, self.shared = room(ROWS, MIDDLE), room(ROWS, MIDDLE), room(ROWS, MIDDLE), room(ROWS, HIDDEN)

    def __call__(self, bank: Bank, x: Room, ids: Room, planes: list[Room]) -> None:
        at, q = lambda r: C.c_void_p(r.at), self.q  # noqa: E731
        good(self.plan_.old_plan(*map(at, (ids, self.slots, *self.order)), q))
        good(self.lean_.lean_dense(4, at(x), pointers(*planes[:6]), at(self.gate), at(self.up), q))
        good(self.pass_.old_pass(at(self.passed), at(self.gate), at(self.up), C.c_int64(ROWS * MIDDLE), q))
        good(self.last_.downq_run(at(self.passed), *map(at, planes[6:]), at(self.shared), q))
        good(self.up_.slim_six(0, 4, pointers(*bank.old["up"], x, *self.order), at(self.middle), q))
        good(self.act_.act6(pointers(*bank.old["down"], self.middle, *self.order, self.routes), q))


def same(what: str, got: np.ndarray, want: np.ndarray) -> None:
    bad = np.flatnonzero(got.reshape(-1).view(np.uint8) != want.reshape(-1).view(np.uint8))
    if len(bad):
        raise AssertionError(f"{what}: {len(bad)} of {got.nbytes} bytes differ, the first at {bad[0]}")


def laps(card: Card, what: str, old: Callable[[], None], new: Callable[[], None], times: int = 40) -> None:
    pairs = [(card.microseconds(old, times), card.microseconds(new, times)) for _ in range(9)][1:]
    a, b = (statistics.median(p[i] for p in pairs) for i in (0, 1))
    gains = [x - y for x, y in pairs]
    print(f"TIME  {what}: {a:.2f} -> {b:.2f} us, {statistics.median(gains):+.2f} less (laps {min(gains):+.2f} to {max(gains):+.2f})")


def span(d: dict[str, np.ndarray]) -> np.ndarray:
    """A half's own numbers as the pack has them: fn, scales, bases, norm, each at a multiple of 256 bytes."""
    norm = d["norm"].view(np.uint32)
    assert not (norm & 0xFFFF).any(), "the norm is no BF16"
    whole = np.zeros(24 * 4 * HIDDEN * 4 + 512 + 2 * HIDDEN, np.uint8)
    at = 0
    for part in (d["fn"], d["scale"], d["base"], (norm >> 16).astype(np.uint16)):
        raw = part.reshape(-1).view(np.uint8)
        whole[at : at + len(raw)] = raw
        at += (len(raw) + 255) // 256 * 256
    return whole


def pieces(strips: np.ndarray) -> np.ndarray:
    """What our exchange leaves of a row's 80 strips as the old one leaves it of twenty pieces: four are added in FP32, (0 + 2) + (1 + 3)."""
    four = strips.reshape(len(strips), 20, 4, -1)
    return (four[:, :, 0] + four[:, :, 2]) + (four[:, :, 1] + four[:, :, 3])


def main() -> None:
    ours, stock, data = map(Path, sys.argv[1:4])
    card = Card(0)
    print(card.name)
    experts, old = Kind(card, ours, "experts"), Old(stock, card)
    choose = C.CDLL(str(stock / "v41unit6_evict.so")).choose6
    files = sorted(data.glob("layer*.npz"), key=lambda f: int(f.stem[5:]))
    assert files, "no data, no test"
    rng = np.random.default_rng(8)
    room = lambda *shape, kind=HALF: Room(card, np.full(shape, 77, kind))  # noqa: E731
    for file in files:
        d, other, h = (dict(np.load(data / file.name.replace("layer", kind))) for kind in ("layer", "shared", "half"))
        assert np.array_equal(d["hidden"], other["hidden"]), "two rounds"
        bank = Bank(card, d)
        x, gate, bias = Room(card, d["hidden"]), Room(card, d["gate"]), Room(card, d["bias"])
        planes = [Room(card, other[n]) for n in PLANES]
        scale, base, half = Room(card, h["scale"]), Room(card, h["base"]), Room(card, span(h))
        # What the exchange before it leaves: products of the streams with the half's numbers, squares last.
        sums = np.abs(rng.normal(0, 3, (6, 80, 32))).astype(np.float32)
        sums[..., :24] *= rng.choice([-1, 1], (6, 80, 24))
        left, old_left = Room(card, sums), Room(card, np.ascontiguousarray(pieces(sums)[..., :26]))
        # The reference: router and choice with the coefficients, then its six programs.
        parts, weights, ids = Room(card, np.zeros((5, 6, EXPERTS), np.uint32)), room(6, 6, kind=np.float32), Room(card, np.zeros((6, 6), WORD))
        pre, gains, turns = room(6, 4, kind=np.float32), room(6, 4, kind=np.float32), room(6, 4, 4, kind=np.float32)
        at = (C.c_void_p * 14)(*(r.at if r else None for r in (x, gate, bias, None, None, parts, weights, ids, old_left, scale, base, pre, gains, turns)))

        def before() -> None:
            good(choose(at, 0, card.queue))
            old(bank, x, ids, planes)

        before()
        card.wait()
        want = {"ids": ids.get(), "weights": weights.get(), "pre": pre.get(), "mix": np.concatenate([gains.get(), turns.get().reshape(6, 16)], 1)}
        middle, routes, shared = old.middle.get(), old.routes.get(), old.shared.get()
        both = np.concatenate([old.gate.get(), old.up.get()], 1)
        for r in (routes, shared, want["mix"]):
            assert np.isfinite(r).all() and np.ptp(r) > 0.01, "the old programs say nothing"
        same(f"{file.stem}, experts now and when it served", want["ids"], d["ids"].astype(WORD))
        same(f"{file.stem}, weights now and when it served", want["weights"], d["weights"])
        if "V100" in card.name:  # another card's tensor cores round otherwise, old and new alike
            same(f"{file.stem}, the reference now and when it served", both, other["served"])

        out = {"scores": room(5, 6, EXPERTS, kind=np.float32), "weights": room(6, 6, kind=np.float32), "ids": room(6, 6, kind=WORD), "pre": room(6, 4, kind=np.float32),
               "mix": room(6, 20, kind=np.float32), "middle": room(ROUTES + ROWS, 2 * MIDDLE), "routes": room(ROUTES, HIDDEN), "shared": room(ROWS, HIDDEN)}
        jobs, work, status = Room(card, np.zeros(37, JOB)), Room(card, np.zeros(64, np.uint32)), Room(card, np.zeros(1, np.uint32))
        (up, up_scale), (down, down_scale) = bank.new["up"], bank.new["down"]
        given = dict(status=status, hidden=x, router=gate, bias=bias, sums=left, half=half, up=up, up_scale=up_scale, down=down, down_scale=down_scale)
        given |= dict(zip(PLANES, planes)) | dict(jobs=jobs, work=work) | out
        new = lambda rows: experts.door("six_moe", rows=rows, **given)  # noqa: E731
        for rows in range(6, 0, -1):
            for r in out.values():
                r.put(np.full(r.shape, 77, r.kind))
            new(rows)()
            card.wait()
            n, what = rows * 6, f"{file.stem}, {rows} rows"
            order = np.argsort(d["ids"].reshape(-1)[:n], kind="stable")
            for name, wanted, holds in (
                *((k, v, rows) for k, v in want.items()),
                # a row's gate and up lie at its place among the sorted routes
                ("middle", np.concatenate([middle[order], np.full((36 - n, 2 * MIDDLE), 77, HALF), both[:rows]]), 36 + rows),
                ("routes", routes, n),
                ("shared", shared, rows),
            ):
                got = out[name].get()
                same(f"{what}, {name}", got[:holds], wanted[:holds].astype(got.dtype))
                assert (got[holds:] == 77).all(), f"{what}, {name}: a missing row was written"
            assert not work.get().any() and not status.get().any(), f"{what}: the counts were left behind, or it reports a fault"
        print(f"PASS  {file.stem}: router, {len(d['chosen'])} experts and the shared one, six rows down to one, every byte the reference's")
        if "--times" in sys.argv:
            laps(card, f"{file.stem}, seven old programs against one launch", before, new(6))
        for r in [x, gate, bias, *planes, scale, base, half, left, old_left, parts, weights, ids, pre, gains, turns, *out.values(), jobs, work, status,
                  *bank.new["up"], *bank.new["down"], *bank.old["up"][1:], *bank.old["down"][1:]]:
            r.free()
    print("ALL HELD")


if __name__ == "__main__":
    main()
