# SPDX-License-Identifier: Apache-2.0
"""Run by processor::service::board_test. One card plays a board's four, with the rows, the routing and the experts of a captured layer, and the real processor
serves them. A round: each card writes its quarter of the rows, the first one asks, and each adds its quarter of the reply to its part of the layer. A long prompt goes
through the first card alone. What the processor sends is compared with four direct products, and what the cards make of it with the same arithmetic in numpy.
"""
import ctypes as C
import os
from pathlib import Path
import sys
import time

import numpy as np
from mapped import Card, Host, Kind, PLANES, Room, equal, records, span
from streams import Mails


TILES = 18
# The exchange with the processor, in words of four bytes.
HERE, INPUT = 4, 32 + 4092 * 12
OUTPUT = INPUT + 4092 * 2560
LOG = OUTPUT + 4092 * 2560
ASKS = LOG + 4 * 40 * 36 + 4 * 2 * 40 * 384
BELLS = ASKS + 80
ANSWERED = slice(ASKS + 96, ASKS + 96 + 20 * 8, 8)  # said to twenty blocks, 32 bytes apart
LATE = 29  # the fault of an answer that does not come


def fused(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """a * b + c with one rounding to FP32. The product of a half and a float fits a double; the sum is first rounded to an odd last bit, so the second rounding is the only one."""
    x, y = a.astype(np.float64) * b.astype(np.float64), c.astype(np.float64)
    total = x + y
    back = total - x
    rest = (x - (total - back)) + (y - back)
    even = (total.view(np.int64) & 1) == 0
    return np.where((rest != 0) & even, np.nextafter(total, np.copysign(np.inf, rest)), total).astype(np.float32)


def part_of(rank: int, shared: np.ndarray, routes: np.ndarray, weights: np.ndarray, without: np.ndarray, sent: np.ndarray, reply: np.ndarray) -> np.ndarray:
    """What a card gives the others: the shared expert's row and the weighted sum of those routes that have a result here, in its own quarter with the processor's."""
    total = np.zeros(shared.shape, np.float32)
    for i in range(6):
        total = np.where(without[:, i, None], total, fused(routes[:, i], weights[:, i, None], total))
    own = np.zeros(shared.shape, bool)
    own[sent.any(1), 1280 * rank:1280 * (rank + 1)] = True
    total[own] += reply[own].astype(np.float32)
    return shared + total.astype(np.float16)


class Settle:
    """One card's end of a layer: its mails, in which the three others have already written, its streams and the rest."""

    def __init__(self, card: Card, rank: int, parts: np.ndarray, h: dict[str, np.ndarray]) -> None:
        self.rank, self.mails = rank, Mails(card, parts)
        self.start = {"wide": h["residual"], "hidden": np.full((6, 5120), 77, np.float16), "sums": np.zeros((6, 80, 32), np.float32),
                      "pre": h["collapse"], "mix": np.concatenate([h["post"], h["comb"].reshape(6, 16)], 1), "status": np.zeros(256, np.uint8)}
        self.rooms = {name: Room(card, content) for name, content in self.start.items()}
        self.told = Room(card, np.zeros((60, 64), np.uint32))
        self.fields = {**self.rooms, **{f"mail{i}": room for i, room in enumerate(self.mails.rooms)}, "told": self.told, "rank": rank}

    def begin(self, bank: int) -> None:
        self.mails.fill(self.rank, bank)
        self.told.put(np.full((60, 64), bank << 31, np.uint32))
        for name, room in self.rooms.items():
            room.put(self.start[name])

    def get(self) -> dict[str, np.ndarray]:
        out = {name: room.get() for name, room in self.rooms.items()}
        return {**out, "told": self.told.get(), "mails": np.stack([room.get() for room in self.mails.rooms])}


def division(ids: np.ndarray, missing: np.ndarray, quarters: int) -> tuple[int, dict[int, int]]:
    """The kind of a layer that misses these, and how many of an expert's 18 tiles the cards compute: `quarters` of a tile for every one."""
    rows = {int(e): int((ids == e).sum()) for e in np.unique(ids[missing])}
    first = {e: int(np.flatnonzero(ids.ravel() == e)[0]) for e in rows}
    if not rows:
        return 0, {}
    left = quarters * len(rows) // 4
    done = {}
    for e in sorted(rows, key=lambda e: (-rows[e], first[e])):
        own = max(0, min(left, TILES))
        left -= TILES
        # A sum of the third matrix has five groups of 32 inputs, the last three.
        done[e] = min((0, 5, 10, 15, 18), key=lambda n: (abs(n - own), n))
    return (1, 2, 3, 4, 6, 384).index(next(n for n in (1, 2, 3, 4, 6, 384) if n >= len(rows))) + 6 * (sum(rows.values()) > len(rows)), done


def main() -> None:
    path = Path(os.environ["HONEYPOT_EXPERT_PANELS"])
    data = Path(os.environ["HONEYPOT_EXPERT_CAPTURES"])
    card = Card(0)
    experts, links = (Kind(card, Path(os.environ["HONEYPOT_EXPERT_LIBRARY"]), name) for name in ("experts", "links"))
    print(card.name, "layer 15", flush=True)
    msg = np.memmap(sys.argv[1], dtype=np.uint32, mode="r+")
    assert msg.nbytes == 84 << 20
    assert np.all(msg[20:24] > 0) and not msg[24:32].any()
    print("Startup microseconds", msg[20:24], flush=True)
    at = C.c_void_p(msg.ctypes.data)
    card("cuMemHostRegister_v2", at, C.c_size_t(msg.nbytes), 3)
    device = C.c_uint64()
    card("cuMemHostGetDevicePointer_v2", C.byref(device), at, 0)

    def zeros(*shape: int, dtype: type = np.float16) -> Room:
        return Room(card, np.zeros(shape, dtype))

    host = Host(card, path / "layer15.0")
    d, other, h = (dict(np.load(data / f"{kind}15.npz")) for kind in ("layer", "shared", "half"))
    equal("hidden", d["hidden"], other["hidden"])
    mixed = h["mixed"].reshape(6, 4, 80, 64)
    sums = np.zeros((6, 80, 32), np.float32)
    sums[..., :24] = np.einsum("rfsk,nfsk->rsn", mixed, h["fn"].reshape(24, 4, 80, 64))
    sums[..., 24] = (mixed * mixed).sum((1, 3))
    status = zeros(1, dtype=np.uint32)
    given = dict(status=status, hidden=Room(card, d["hidden"]), router=Room(card, d["gate"]),
                 bias=Room(card, d["bias"]), sums=Room(card, sums), half=Room(card, span(h)),
                 scores=zeros(5, 6, 384, dtype=np.float32), pre=zeros(6, 4, dtype=np.float32),
                 mix=zeros(6, 20, dtype=np.float32), jobs=zeros(37, 4, dtype=np.uint32),
                 work=zeros(64, dtype=np.uint32), weights=zeros(6, 6, dtype=np.float32),
                 ids=zeros(6, 6, dtype=np.int32), routes=zeros(36, 5120), shared=zeros(6, 5120),
                 middle=zeros(42, 1152))
    given.update({name: Room(card, other[name]) for name in PLANES})
    chosen = d["chosen"][::-2]
    places = np.full(384, -1, np.int32)
    places[chosen] = np.arange(len(chosen))
    table = Room(card, places)
    cache = Room(card, records(host, chosen))
    extra = dict(layer=15, places=table, cache=cache, slots=len(chosen))
    expected = {}
    shared = {}
    counts = (1, 2, 3, 4, 5, 6, 7, 9, 10, 16, 37, 64)
    prompts = {}
    for n in counts:
        if n <= 6:
            continue
        take = np.arange(n) % (1 if n == 64 else 6)
        prompts[n] = dict(status=status, hidden=Room(card, d["hidden"][take]),
                          ids=Room(card, d["ids"][take]), plan=zeros(1153, 4, dtype=np.uint32),
                          order=zeros(n, 6, dtype=np.uint16), mid=zeros(n*6, 576), output=zeros(n*6, 5120),
                          gate=host.resident["up"], gate_scale=host.resident["up_scale"],
                          down=host.resident["down"], down_scale=host.resident["down_scale"])

    # The products of an expert's first tiles alone, of all four cards: the third matrix's other scales are zero.
    first_tiles: dict[int, list[np.ndarray]] = {5: [], 10: [], 15: []}
    # The four ordinary door calls see the same rows and their own planes.
    for rank in (3, 2, 1, 0):
        host.read(path / f"layer15.{rank}")
        scales = host.scales["down_scale"]
        whole = scales.copy()
        for tiles, products in first_tiles.items():
            scales[:, :, tiles:] = 98
            experts.door("six_moe", rows=6, **given, **host.resident)()
            card.wait()
            products.append(given["routes"].get().reshape(6, 6, 5120))
            scales[:] = whole
        for n in counts:
            if n <= 6:
                experts.door("six_moe", rows=n, **given, **host.resident)()
            else:
                experts.door("flash_read", rows=n, **prompts[n])()
            card.wait()
            assert not status.get()[0]
            if n <= 6:
                equal("choices", given["ids"].get()[:n], d["ids"][:n])
                equal("weights", given["weights"].get()[:n], d["weights"][:n])
                shared[n] = given["shared"].get()[:n]
                value = given["routes"].get()[:6*n]
            else:
                shared[n] = shared[6][np.arange(n) % (1 if n == 64 else 6)]
                value = prompts[n]["output"].get()
            expected.setdefault(n, []).append(value.reshape(n, 6, 5120))

    shares, turn = zeros(12, dtype=np.uint8), zeros(1, dtype=np.uint32)
    noise = np.random.default_rng(15)
    parts = np.stack([h["y"] * np.float32(k) + noise.normal(0, 0.01, h["y"].shape) for k in (0.6, -0.4, 0.3, 0.5)]).astype(np.float16)
    ends = [Settle(card, rank, parts, h) for rank in range(4)]
    masks = [zeros(4, dtype=np.uint32) for _ in range(4)]
    junk = np.uint32(0x7E557E55)  # two halves that are no number

    def layer(rank: int, n: int) -> None:
        experts.door("host_six", rows=n, rank=rank, mail=device.value, turn=turn, asked=masks[rank], shares=shares, **given, **host.fields, **extra)()

    # A round. The processor has it all, then ever less of it, down to where the cards have all.
    seen = set()
    for case, (n, quarters) in enumerate((n, quarters) for n in range(1, 7) for quarters in (0, 3, 9, 18, 30, 45, 52, 72)):
        ids, gains = d["ids"][:n], d["weights"][:n]
        missing = (places < 0)[ids]
        want = np.stack(expected[n]).astype(np.float64)
        assert np.isfinite(want).all() and np.any(want)
        resident = expected[n][-1].copy()
        kind, done = division(ids, missing, quarters)
        # The other kinds of layers have quite another share.
        table_ = np.full(12, 72 if quarters < 36 else 0, np.uint8)
        table_[kind] = quarters
        shares.put(table_)
        for e, tiles in done.items():
            here = ids == e
            seen.add(tiles)
            if tiles < TILES:
                part = [products[:n][here] for products in first_tiles[tiles]] if tiles else [np.zeros_like(resident[here])] * 4
                resident[here] = part[-1]
                want[:, here] -= np.stack(part)
        all_here = [e for e, tiles in done.items() if tiles == TILES]
        sent = missing & ~np.isin(ids, all_here)
        without = np.isin(ids, [e for e, tiles in done.items() if not tiles])
        cpu = np.einsum("nrh,nr->nh", want.sum(0), gains * sent)

        bank, number = case % 2, (case + 7) * 64 + 15 + 1
        turn.put(np.array([case + 7], np.uint32))
        table.put(places)
        cache.put(records(host, chosen))
        given["routes"].put(np.full((36, 5120), np.nan, np.float16))
        msg[INPUT:INPUT + 8 * 2560] = msg[OUTPUT:OUTPUT + 8 * 2560] = junk
        msg[HERE:HERE + 4] = 0
        tickets, answered = msg[[0, 16]].copy(), msg[ANSWERED].copy()
        # Behind 4,092 rows of routes and weights and as many of 2,560 words in and out: what 40 layers chose for six rows, of four orders by turns.
        log = msg[LOG:LOG + 160 * 36].reshape(160, 36)
        log[:] = 999
        if case % 2:
            # The first card is the last one now and then, and each of the others, too. Whoever comes to the sum waits for the processor.
            for k in range(4):
                layer((case // 2 + k) % 4, n)
        else:
            # As long as the others' bells are missing, what the first card asks lies there.
            layer(0, n)
            card.wait()
            slots = np.array(msg[ASKS:ASKS + 74]).reshape(37, 2)
            asks = np.zeros((37, 2), np.uint32)
            if sent.any():
                asks[:, 0] = 0xFFFFFFFF
                asks[:6*n][sent.ravel()] = np.stack([ids[sent] | [done[int(e)] << 16 for e in ids[sent]] | np.int64(1) << 31, gains[sent].view(np.uint32)], 1)
                whole = len(all_here) | int(np.isin(ids, all_here).sum()) << 8
                asks[36] = 1 << 31 | 15 | n << 6 | whole << 12, number
                slots[:36, 1][asks[:36, 0] == 0xFFFFFFFF] = 0  # a weight that nobody asks for
            equal("the request", slots, asks)
            for rank in (3, 1, 2):
                layer(rank, n)
        for end in ends:
            end.begin(bank)
            links.door("host_settle", rows=n, part=given["shared"], routes=given["routes"], weights=given["weights"], next=given["half"],
                       asked=masks[end.rank], reply=device.value, turn=turn, layer=15, **end.fields)()
        card.wait()
        assert not status.get()[0], status.get()
        got = given["routes"].get()[:6*n].reshape(n, 6, 5120)
        equal("every route that has a result", got[~without], resident[~without])
        assert np.isnan(got[without]).all(), "somebody wrote a result that nobody has"
        equal("the shared expert's rows", given["shared"].get()[:n], shared[n])
        for rank, mask in enumerate(masks):
            bits = [sum(1 << int(i) for i in np.flatnonzero(which)) for which in (without, sent)]
            equal(f"card {rank}, what is asked", mask.get(), np.array([w >> up & 0xFFFFFFFF for w in bits for up in (0, 32)], np.uint32))
        rows = np.full((8, 2560), junk)
        rows[:n] = d["hidden"][:n].view(np.uint32)
        equal("the rows for the processor", np.array(msg[INPUT:INPUT + 8 * 2560]).reshape(8, 2560), rows)
        assert (msg[BELLS:BELLS + 4] == number).all() and not msg[ASKS:ASKS + 74].any() and (msg[[0, 16]] == tickets).all()
        equal("the cards say that they are through", np.array(msg[HERE:HERE + 4]), np.full(4, number if sent.any() else 0, np.uint32))
        assert (msg[ANSWERED] == (number if sent.any() else answered)).all()
        told = np.full((160, 36), 999, np.uint32)
        told[(case + 7) % 4 * 40 + 15] = 384 + 512 * (case + 7)
        told[(case + 7) % 4 * 40 + 15, :6*n] = ids.ravel() + 512 * (case + 7)
        equal("what the host hears of the choice", np.array(log), told)
        reply = np.array(msg[OUTPUT:OUTPUT + n * 2560]).view(np.float16).reshape(n, 5120)
        asks = sent.any(1)
        assert np.isfinite(reply[asks]).all() and np.isnan(reply[~asks]).all()
        # Each TP4 reference product rounds to half, then the host sum. Bound both, beside the layer's own size.
        error = np.linalg.norm(reply[asks] - cpu[asks], axis=1) / np.linalg.norm(shared[n][asks] + cpu[asks], axis=1)
        assert np.all(error < 0.002), (n, error)
        for end in ends:
            out = end.get()
            assert not out["status"].any(), f"card {end.rank} reports a fault"
            mine = np.zeros((6, 5120), np.float16)
            mine[:n] = part_of(end.rank, shared[n], got, gains, without, sent, reply)
            assert np.isfinite(mine).all()
            slots = out["mails"].reshape(4, 2, 4, -1)[:, bank, end.rank, :n * 2560].view(np.float16)
            for other in range(4):
                if other != end.rank:
                    equal(f"card {end.rank}'s part for card {other}", slots[other].reshape(n, 5120), mine[:n])
            # From there on it is links.six_settle with that part, to the last bit.
            end.begin(bank)
            links.door("six_settle", rows=n, part=Room(card, mine), routes=0, weights=0, next=given["half"], **end.fields)()
            card.wait()
            for name, right in end.get().items():
                equal(f"card {end.rank}, {name}", out[name], right)
        print(n, "rows", sent.sum(), "host picks", 6*n - sent.sum(), "card picks, tiles by PCIe", sorted(done.values()),
              "max relative L2", error.max(initial=0), flush=True)
    assert seen == {0, 5, 10, 15, 18}, seen

    # A long prompt. The caller owns the selection and can do other real work while the processor runs.
    for n in prompts:
        take = np.arange(n) % (1 if n == 64 else 6)
        ids, gains = d["ids"][take], d["weights"][take]
        mask = places < 0
        if n == 9:
            mask.fill(False)
        missing = mask[ids]
        cpu = np.einsum("nrh,nr->nh", np.stack(expected[n]).astype(np.float64).sum(0), gains * missing)
        for add in (False, True):
            before = int(msg[0])
            flags = np.zeros(386, dtype=np.uint32)
            flags[:384] = mask
            addition, base = Room(card, shared[n]), shared[n] if add else np.zeros_like(shared[n])
            common = dict(status=status, rows=n, mail=device.value, ids=prompts[n]["ids"], selected=Room(card, flags))
            experts.door("host_post", hidden=prompts[n]["hidden"], layer=15, gains=Room(card, gains), **common)()
            experts.door("flash_read", rows=n, **prompts[n])()
            experts.door("host_sum", sum=addition, add=int(add), **common)()
            card.wait()
            assert not status.get()[0], status.get()
            equal("every card route", prompts[n]["output"].get().reshape(n, 6, 5120), expected[n][-1])
            assert msg[0] == msg[16] == before + int(np.any(missing))
            actual = addition.get()
            if not missing.any():
                equal("nothing of the processor", actual, base)
                continue
            # Each TP4 reference product rounds to half, then the host sum
            # and its addition round separately. Bound all three roundings.
            total = base.astype(np.float64) + cpu
            error = np.linalg.norm(actual - total, axis=1) / np.maximum(np.linalg.norm(total, axis=1), 1e-30)
            assert np.all(error < 0.002), (n, error)
            unchanged = ~np.any(missing, axis=1)
            equal("unaffected rows", actual[unchanged], base[unchanged])
        print(n, "rows of a prompt", missing.sum(), "host picks", flush=True)

    # The processor learns who waited for whom. This script plays the fourth card: first it is through a millisecond after the answer, and the cards are to take ever less, in
    # this kind of layer only. Then it is through at once, and the processor, which has all of it now, is the last one.
    kind, _ = division(d["ids"], (places < 0)[d["ids"]], 0)
    learned = [np.array(msg[8:11]).view(np.uint8)]
    count = 1000
    for late in (True, False):
        for _ in range(60):
            count += 1
            shares.put(np.array(msg[8:11]).view(np.uint8))
            turn.put(np.array([count], np.uint32))
            for rank in range(3):
                layer(rank, 6)
            number = count * 64 + 15 + 1
            msg[BELLS + 3] = number
            if not late:
                msg[HERE + 3] = number
            card.wait()
            end = time.monotonic() + 5
            while (msg[ANSWERED] != number).any():
                assert time.monotonic() < end, "no answer"
            time.sleep(0.001)
            msg[HERE + 3] = number
            time.sleep(0.0005)
        learned.append(np.array(msg[8:11]).view(np.uint8))
    print("quarters of a tile at the start", learned[0], "learned from a late card", learned[1], "and from a late processor", learned[2], flush=True)
    assert learned[0][kind] > 0 and learned[1][kind] == 0 and learned[2][kind] > 0
    assert all((np.delete(now, kind) == np.delete(learned[0], kind)).all() for now in learned)

    # An answer that never comes is a fault, and not a wait.
    was = msg[ANSWERED].copy()
    msg[ANSWERED] = 0xFFFFFFFF
    end = ends[2]
    end.begin(0)
    links.door("host_settle", rows=6, part=given["shared"], routes=given["routes"], weights=given["weights"], next=given["half"],
               asked=masks[2], reply=device.value, turn=turn, layer=15, **end.fields)()
    card.wait()
    assert masks[2].get()[2:].any() and end.rooms["status"].get().view(np.uint32)[0] == LATE
    msg[ANSWERED] = was
    card("cuMemHostUnregister", at)


if __name__ == "__main__":
    main()
