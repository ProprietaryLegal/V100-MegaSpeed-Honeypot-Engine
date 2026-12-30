# SPDX-License-Identifier: Apache-2.0
"""bank.py LIB CAPTURES PANELS ROUTES LAYER [--case NAME] [--quota N] [--writer] [--processor] [--spoil WHAT] [--times]

The one bank of a group: what is chosen for each piece, every byte that comes, the routed sum of every row beside products from a full
panel, and what the keeper lets in, each after a rule that is written here once more. LIB holds libhoneypot_experts.so, CAPTURES the
states and gains of a served round, PANELS layerN.bin with the packed experts, ROUTES the public routing trace.
--writer: another chat changes the directory between two pieces. --processor: some experts' rows are not the card's.
--times: only on a V100. The sweep alone, with so many quarters left to come in it as the quota leaves."""
from __future__ import annotations

import argparse
import ctypes as C
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mapped import Card, Host, Kind, Room, equal

CASES = {
    "one": (1000,),
    "short": (256, 512),
    "ragged": (4092, 64, 515),
    "two": (4092, 3585, 515),
    "pair": (4000,) * 8,
    "limit": (4092,) * 8 + (516,),
}
SPOILS = ("late", "gate", "down", "gain", "order", "directory")
WIDTH, QUARTER, E = 5120, 4_700_160, 384
TABLE = np.dtype([("tag", "<i4"), ("at", "<i4", E), ("counted", "<i4"), ("visits", "<i4", E), ("size", "<i4", 10), ("list", "<i4", (10, 384, 2))])


def scored(start: np.ndarray, picks: np.ndarray) -> np.ndarray:
    """A use adds 65536; of what is there each row keeps 1021 of 1024 parts, rounded down."""
    score = start.astype(np.int64)
    for row in picks:
        score = score * 1021 // 1024
        score[row] += 65536
    return score


def run(args: argparse.Namespace) -> None:
    card = Card(0)
    assert not args.times or "V100" in card.name
    doors, lengths, layer = Kind(card, args.lib, "experts"), CASES[args.case], args.layer
    n, longest, rng = sum(lengths), max(lengths), np.random.default_rng(args.layer)
    print(card.name, "layer", layer, lengths, "quota", args.quota, flush=True)
    with np.load(args.captures / "layer15.npz") as data:
        take = np.arange(n) % len(data["hidden"])
        x, gains = data["hidden"][take], data["weights"][take].copy()
    header = (args.routes / "routes.docs").read_text().splitlines()[0]
    trace = np.memmap(args.routes / "routes.ids", "<u2", "r", shape=(40, int(header.split()[0]), 6))
    picks = trace[layer, :n].astype(np.int32)
    assert picks.shape == (n, 6) and picks.max() < E and all(len(set(row)) == 6 for row in picks[:100])
    host = Host(card, args.panels / f"layer{layer}.bin")

    def zeros(*shape: int, dtype: type = np.float16) -> Room:
        return Room(card, np.zeros(shape, dtype))

    def good() -> None:
        card.wait()
        assert status.get()[0] == 0, f"expert status {status.get()[0]}"

    # What the directory holds at first, and of what the chats before used most.
    slots, width = args.slots, E - args.slots
    ranks = np.fromfile(Path(__file__).resolve().parents[1] / "src/priority.bin", "<u2").reshape(40, E)
    hot = np.flatnonzero(ranks[layer] < slots)
    places = np.full(E, -1, np.int32)
    places[hot] = np.arange(slots)
    before = rng.integers(0, 1 << 24, E, np.uint32)
    selected = np.zeros(E, np.uint32)
    if args.processor:
        uses = np.bincount(picks.ravel(), minlength=E)
        absent = np.flatnonzero((places < 0) & (uses > 0))
        selected[absent[np.argsort(uses[absent])][: len(absent) // 3]] = 1
        assert selected.sum() > 5

    status = zeros(1, dtype=np.uint32)
    ids, hidden = Room(card, picks), Room(card, x)
    shared = Room(card, np.roll(x[:longest], 1, axis=0))
    plan, order, mid = zeros(5760, 4, dtype=np.int32), zeros(n, 6, dtype=np.uint32), zeros(n * 6, 576)
    routes, joined = zeros(longest * 6, WIDTH), zeros(longest, WIDTH)
    cuts = list(zip(np.cumsum((0,) + lengths[:-1]).tolist(), lengths))

    # A product from a full panel depends on no bank and no directory. A route without its gain adds nothing.
    withheld = Room(card, np.where(selected[picks] != 0, np.float32(0), gains))
    panel, wanted = Room(card, host.raw), []
    fields = {k: panel.at + v - host.fields["up"] for k, v in host.fields.items()}
    for start, rows in cuts:
        doors.door("flash_read", status=status, rows=rows, hidden=hidden.at + start * 10240, ids=ids.at + start * 24, gate=fields["up"],
                   gate_scale=fields["up_scale"], down=fields["down"], down_scale=fields["down_scale"], plan=plan, order=order, mid=mid,
                   output=routes)()
        doors.door("flash_join", rows=rows, routes=routes, gains=withheld.at + start * 24, shared=shared, output=joined)()
        good()
        wanted.append(joined.get()[:rows].copy())
        assert np.isfinite(wanted[-1]).all() and np.any(wanted[-1])
    panel.free()
    withheld.free()

    def quarter(expert: int) -> list[np.ndarray]:
        return [plane[expert] for plane in host.views.values()]

    cache = Room(card, np.concatenate([plane[hot].ravel() for plane in host.views.values()]))
    directory, history = Room(card, places), Room(card, before)
    table, pool = zeros(8460, dtype=np.int32), zeros(width, QUARTER, dtype=np.uint8)
    weights, band, packed = Room(card, gains), zeros(n * 6, 256), Room(card, x)
    sizes = [plane.shape[1] for plane in host.views.values()]

    def spots(room: Room, count: int, at: int) -> list[int]:
        """Where the four planes of one of `count` quarters lie."""
        starts = np.cumsum([0] + sizes[:-1]) * count
        return [room.at + int(start) + at * size for start, size in zip(starts, sizes)]

    def holds(what: str, room: Room, count: int, where: dict[int, int]) -> None:
        planes = np.split(room.get().ravel(), np.cumsum(sizes[:-1]) * count)
        for (name, plane), size in zip(zip(host.views, planes), sizes):
            here = plane.reshape(count, size)
            for expert, at in where.items():
                equal(f"{what}: {name} of expert {expert} at {at}", here[at], host.views[name][expert])

    def other_chat(asked: np.ndarray) -> None:
        """What is in the bank becomes a resident, and one that later rows ask for goes."""
        nonlocal places
        places = places.copy()
        at = table.get().view(TABLE)[0]["at"]
        comes = [e for e in np.flatnonzero(at >= 0) if places[e] < 0][:2] + [e for e in np.flatnonzero((places < 0) & (at < 0))][:1]
        goes = [e for e in np.unique(asked) if places[e] >= 0][: len(comes)]
        assert len(comes) == len(goes) > 0
        for new, old in zip(comes, goes):
            slot = int(places[old])
            places[old], places[new] = -1, slot
            for to, plane in zip(spots(cache, slots, slot), quarter(new)):
                cache._up(to, plane)
        directory.put(places)

    # Piece by piece, as the turns of a prompt come.
    at, visits, most = np.full(E, -1, np.int32), np.zeros(E, np.int64), args.quota
    common = dict(status=status, layer=layer, rows=n, ids=ids, slots=slots, places=directory, history=history, width=width, table=table)

    def choice(everyone: bool, quota: int) -> list[tuple[int, int]]:
        """The rule once more: what is resident gives its place back; then by visits, by use, by number."""
        at[places >= 0] = -1
        absent = [e for e in range(E) if places[e] < 0 and at[e] < 0 and (everyone or (visits[e] and not selected[e]))]
        absent.sort(key=lambda e: (-visits[e], -int(before[e]), e))
        free = np.setdiff1d(np.arange(width), at[at >= 0])
        found = [(e, int(p)) for e, p in zip(absent[:quota], free)]
        for e, p in found:
            at[e] = p
        return found

    first = 0
    for piece, (start, rows) in enumerate(cuts):
        if args.writer and piece in (1, len(cuts) - 1) and piece:
            other_chat(picks[start:])
        np.add.at(visits, picks[first:start].ravel(), 1)
        doors.door("bank_choose", piece=piece, first=first, routed=start, quota=most, **common)()
        good()
        found, now = choice(True, most), table.get().view(TABLE)[0]
        assert (now["tag"], now["counted"], now["size"][piece]) == (layer + 1, start, len(found)), (piece, now["tag"], now["counted"], now["size"])
        equal(f"places at piece {piece}", now["at"], at)
        equal(f"visits at piece {piece}", now["visits"], visits.astype(np.int32))
        equal(f"arrivals of piece {piece}", now["list"][piece][: len(found)], np.array(found, np.int32).reshape(-1, 2))
        doors.door("bank_bring", status=status, layer=layer, piece=piece, source=host.fields["up"], width=width, table=table, pool=pool)()
        good()
        first = start
    there = {int(e): int(at[e]) for e in np.flatnonzero(at >= 0)}
    holds("bank", pool, width, there)
    print("chosen and brought", len(there), "of", int(np.sum(places < 0)), "absent", flush=True)
    if args.writer:
        other_chat(picks[start:])

    np.add.at(visits, picks[first:].ravel(), 1)
    late = choice(False, width)
    sweep = doors.door("bank_sweep", first=first, hidden=packed, gains=weights, plan=plan, order=order, mid=mid, band=band, cache=cache,
                       source=host.fields["up"], pool=pool, selected=Room(card, selected) if args.processor else None, **common)
    if args.spoil == "late":
        host.views["down"][late[0][0]] ^= 0x88
    elif args.spoil in ("gate", "down"):
        expert = next(int(e) for e in picks.ravel() if places[e] >= 0)
        field = {"gate": 0, "down": 2}[args.spoil]
        cache._up(spots(cache, slots, int(places[expert]))[field], quarter(expert)[field] ^ 0x88)
    elif args.spoil == "gain":
        weights.put(-gains)
    elif args.spoil == "order":
        ids.put(picks[:, ::-1].copy())
    elif args.spoil == "directory":
        swapped = places.copy()
        two = np.flatnonzero(places >= 0)[:2]
        swapped[two] = places[two[::-1]]
        directory.put(swapped)
    # The state from which each lap of a timing starts.
    held = [(room, room.get()) for room in (table, directory, history, packed)] if args.times else []
    sweep()
    good()
    print("late", len(late), "processor", int(np.sum((selected > 0) & (visits > 0))), flush=True)
    routed, rows_shared = packed.get(), shared.get()
    pieces = [(routed[start : start + rows] + rows_shared[:rows], want) for (start, rows), want in zip(cuts, wanted)]
    if args.spoil:
        wrong = sum(int(np.sum(got != want)) for got, want in pieces)
        assert wrong, f"nobody sees the spoiled {args.spoil}"
        print("spoiled", args.spoil, "seen in", wrong, "routed halves", flush=True)
        return
    for piece, (got, want) in enumerate(pieces):
        equal(f"piece {piece}", got, want)
    print("exact", n * WIDTH, "routed halves", flush=True)
    equal("permutation", np.sort(order.get().ravel()), np.arange(n * 6, dtype=np.uint32))
    assert table.get()[0] == 0, "a bank is used once"

    # The keeper: first whoever saves the most crossings, then whom the chats use most.
    score = scored(before, picks)
    equal("history", history.get(), score.astype(np.uint32))
    tiles = (np.where(selected != 0, 0, visits) + (39 if n >= 1536 else 31)) // (40 if n >= 1536 else 32)
    stay = np.lexsort((np.arange(E), places < 0, -score, -(tiles - (places < 0))))[:slots]
    after = directory.get()
    equal("retained", np.flatnonzero(after >= 0), np.sort(stay))
    equal("one place each", np.sort(after[stay]), np.arange(slots, dtype=np.int32))
    assert all(after[e] == places[e] for e in stay if places[e] >= 0), "a resident moved"
    holds("cache", cache, slots, {int(e): int(after[e]) for e in stay})
    print("kept", slots, "quarters,", int(np.sum(places[stay] < 0)), "new, every byte right", flush=True)

    if args.times:
        values = []
        for _ in range(7):
            for room, content in held:
                room.put(content)
            values.append(card.microseconds(sweep, 1) / 1000)
            good()
        print("sweep ms", np.round(values, 3), "median a piece", float(np.median(values)) / len(cuts), flush=True)
        return
    # Out of turn nothing is computed: a second sweep, and a piece whose rows do not follow the last ones.
    for again in (sweep, lambda: doors.door("bank_choose", piece=1, first=0, routed=cuts[-1][0] or n, quota=1, **common)()):
        again()
        card.wait()
        assert status.get()[0] == 26, "a use out of turn was not seen"
        status.put(np.zeros(1, np.uint32))
    print("out of turn: refused", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("lib", "captures", "panels", "routes"):
        parser.add_argument(name, type=Path)
    parser.add_argument("layer", type=int)
    parser.add_argument("--case", choices=CASES, default="ragged")
    parser.add_argument("--quota", type=int, default=24)
    parser.add_argument("--slots", type=int, default=121)
    parser.add_argument("--spoil", choices=SPOILS)
    for flag in ("writer", "processor", "times"):
        parser.add_argument("--" + flag, action="store_true")
    run(parser.parse_args())
