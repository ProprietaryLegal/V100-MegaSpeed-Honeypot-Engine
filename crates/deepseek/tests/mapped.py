# SPDX-License-Identifier: Apache-2.0
"""mapped.py LIB CAPTURES LAYER PANEL [--spoil | --mixed | --keep [--spoil]]

Compare a panel read by the rank (examples/panel.rs, lane zero) with the
original captured rows and separate expert records of the twelve-card run.
Run on a single visible card. The deliberate error changes only W2 values
in host memory, or in one selected slot after --keep has filled the cache.
"""
from __future__ import annotations

import ctypes as C
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "kernels/experts/test"))
from six import Bank, Card, Kind, PLANES, Room, span


def equal(name: str, got: np.ndarray, want: np.ndarray) -> None:
    assert got.shape == want.shape and got.dtype == want.dtype, name
    different = np.flatnonzero(got.view(np.uint8).ravel() != want.view(np.uint8).ravel())
    if len(different):
        raise AssertionError(f"{name}: {len(different)} different bytes, first at {different[0]}")


class Host:
    def __init__(self, card: Card, path: Path) -> None:
        length = 384 * 3 * 576 * 5120 * 17 // 32
        assert path.stat().st_size == length
        host, device = C.c_void_p(), C.c_uint64()
        card("cuMemHostAlloc", C.byref(host), C.c_size_t(length), 2)
        card("cuMemHostGetDevicePointer_v2", C.byref(device), host, 0)
        raw = (C.c_ubyte * length).from_address(host.value)
        with path.open("rb") as f:
            assert f.readinto(raw) == length
        self.raw = np.ctypeslib.as_array(raw)
        self.fields = {}
        self.views = {}
        start = 0
        for name, size in zip(("up", "up_scale", "down", "down_scale"), (1152*2560, 1152*160, 5120*288, 5120*18)):
            self.fields[name] = device.value + start
            self.views[name] = self.raw[start:start+384*size].reshape(384, size)
            start += 384 * size
        assert start == length


def main() -> None:
    lib, data, layer, panel, *options = sys.argv[1:]
    spoil_slot = options == ["--keep", "--spoil"]
    if spoil_slot:
        options.pop()
    assert options in ([], ["--spoil"], ["--mixed"], ["--keep"])
    card = Card(0)
    experts = Kind(card, Path(lib), "experts")
    print(card.name, "layer", layer, flush=True)
    d, other, h = (dict(np.load(Path(data) / f"{kind}{layer}.npz")) for kind in ("layer", "shared", "half"))
    equal("the shared expert's rows", d["hidden"], other["hidden"])
    old = Bank(card, d)
    resident = dict(zip(("up", "up_scale", "down", "down_scale"), (*old.new["up"], *old.new["down"])))
    mapped = Host(card, Path(panel))
    chosen = d["chosen"]
    for key, room in resident.items():
        equal(key, mapped.views[key][chosen], room.get()[chosen])
    print(len(chosen), "chosen quarters match the captured records", flush=True)
    mixed_args = {}
    if options in (["--mixed"], ["--keep"]):
        # Non-identity order. Each read has to use both paths.
        hot = chosen[::-2]
        places = np.full(384, -1, np.int32)
        places[hot] = np.arange(len(hot))
        assert set(places[d["ids"][0]] >= 0) == {True, False}
        data = np.concatenate([plane[hot].ravel() for plane in mapped.views.values()])
        mixed_args = dict(slots=len(hot), places=Room(card, places), cache=Room(card, data))
    if options == ["--spoil"]:
        mapped.views["down"][d["ids"][0, 0]] ^= 0x88

    def zeros(*shape: int, dtype: type = np.float16) -> Room:
        return Room(card, np.zeros(shape, dtype))

    # The exchange keeps 80 partial sums and a square sum for each row.
    mixed = h["mixed"].reshape(6, 4, 80, 64)
    sums = np.zeros((6, 80, 32), np.float32)
    sums[..., :24] = np.einsum("rfsk,nfsk->rsn", mixed, h["fn"].reshape(24, 4, 80, 64))
    sums[..., 24] = (mixed * mixed).sum((1, 3))
    outputs = dict(weights=zeros(6, 6, dtype=np.float32), ids=zeros(6, 6, dtype=np.int32),
                   routes=zeros(36, 5120), shared=zeros(6, 5120), middle=zeros(42, 1152))
    status = zeros(1, dtype=np.uint32)
    if options == ["--keep"]:
        history = zeros(384, dtype=np.uint32)
        moves = zeros(385, 4, dtype=np.uint32)
        scores = np.zeros(384, np.int64)
        indices = np.arange(384)
        for count in (6, 1, 5, 7, 1536):
            picks = d["ids"][np.arange(count) % len(d["ids"])]
            ids = Room(card, picks)
            was = mixed_args["places"].get()
            for row in picks:
                scores = (scores * 1021) // 1024
                scores[row] += 65536
            # A resident saves one crossing per tile. A visitor costs
            # one crossing to install, even if the first tile uses it.
            uses = np.bincount(picks.ravel(), minlength=384)
            tile = 32 if count < 1536 else 40
            fetches = (uses + tile - 1) // tile
            saved = fetches - (was < 0)
            want = np.lexsort((indices, was < 0, -scores, -saved))[:len(hot)]
            if np.all(fetches <= 1):
                assert np.isin(np.flatnonzero((uses > 0) & (was >= 0)), want).all()
            experts.door("keep", status=status, rows=count, ids=ids, history=history, moves=moves,
                         **mixed_args, **mapped.fields)()
            card.wait()
            assert status.get()[0] == 0
            equal("route score", history.get(), scores.astype(np.uint32))
            actual = mixed_args["places"].get()
            equal("retained experts", np.flatnonzero(actual >= 0), np.sort(want))
            equal("slot bijection", np.sort(actual[want]), np.arange(len(hot), dtype=np.int32))
            cold = np.setdiff1d(indices, want)
            assert np.all(actual[cold] == -1)
            by_slot = want[actual[want].argsort()]
            expected = np.concatenate([plane[by_slot].ravel() for plane in mapped.views.values()])
            equal("every byte of the four promoted planes", mixed_args["cache"].get(), expected)
            print("kept", count, "rows, replaced", int(np.sum(was[want] < 0)), flush=True)
            ids.free()
        if spoil_slot:
            chosen_slots = mixed_args["places"].get()[d["ids"].ravel()]
            slot = int(chosen_slots[chosen_slots >= 0][0])
            cache = mixed_args["cache"].get()
            down = 5120 * 288
            at = len(hot) * (1152 * 2560 + 1152 * 160) + slot * down
            cache[at:at + down] ^= 0x88
            mixed_args["cache"].put(cache)
    given = dict(status=status, hidden=Room(card, d["hidden"]), router=Room(card, d["gate"]),
                 bias=Room(card, d["bias"]), sums=Room(card, sums), half=Room(card, span(h)),
                 scores=zeros(5, 6, 384, dtype=np.float32), pre=zeros(6, 4, dtype=np.float32),
                 mix=zeros(6, 20, dtype=np.float32), jobs=zeros(37, 4, dtype=np.uint32),
                 work=zeros(64, dtype=np.uint32))
    given.update({name: Room(card, other[name]) for name in PLANES})
    carried = zeros(36, 4_700_160, dtype=np.uint8) if mixed_args else None
    for n in (6, 5, 4, 3, 2, 1):
        def write(weights: dict) -> dict[str, np.ndarray]:
            for room in outputs.values():
                room.put(np.zeros(room.shape, room.kind))
            args = mixed_args if weights is mapped.fields else {}
            if args:
                args = dict(**args, carried=carried)
            experts.door("placed_six" if args else "six_moe", rows=n, **given, **weights, **outputs, **args)()
            card.wait()
            assert status.get()[0] == 0
            return {key: room.get() for key, room in outputs.items()}

        reference = write(resident)
        for name in ("ids", "weights"):
            equal(name, reference[name][:n], d[name][:n])
        assert np.isfinite(reference["routes"]).all() and np.any(reference["routes"])
        for name, got in write(mapped.fields).items():
            equal(f"{n} rows {name}", got, reference[name])
        if carried is not None:
            picks = reference["ids"][:n]
            before = mixed_args["places"].get()
            saved = carried.get()
            for expert in np.unique(picks):
                if before[expert] == -1:
                    item = int(np.sum(picks < expert))
                    expected = np.concatenate([plane[expert] for plane in mapped.views.values()])
                    equal(f"carried quarter {expert} at {item}", saved[item], expected)
            if options == ["--keep"]:
                for row in picks:
                    scores = (scores * 1021) // 1024
                    scores[row] += 65536
                # Only the resident set and these very rows are available
                # without another fetch. Even a high stale score cannot
                # bring an absent ID into a write's move list.
                available = (before >= 0) | np.isin(indices, picks)
                want = np.lexsort((indices, before < 0, -scores, ~available))[:len(hot)]
                experts.door("keep_six", status=status, rows=n, ids=outputs["ids"], history=history,
                             moves=moves, carried=carried, **mixed_args)()
                card.wait()
                assert status.get()[0] == 0
                actual = mixed_args["places"].get()
                equal("retained after write", np.flatnonzero(actual >= 0), np.sort(want))
                equal("slot bijection", np.sort(actual[want]), np.arange(len(hot), dtype=np.int32))
                expected = np.concatenate([p[want[actual[want].argsort()]].ravel() for p in mapped.views.values()])
                equal("promoted from the row's own fetch", mixed_args["cache"].get(), expected)
        print("matched write", n, flush=True)

    for n in (7, 1536):
        # Reuse the same six real rows to cross the 32/40-row tile boundary.
        take = np.arange(n) % len(d["hidden"])
        read = dict(hidden=Room(card, d["hidden"][take]), ids=Room(card, d["ids"][take]),
                    plan=zeros(1153, 4, dtype=np.uint32), order=zeros(n, 6, dtype=np.uint16),
                    mid=zeros(n*6, 576), output=zeros(n*6, 5120))

        def prompt(weights: dict) -> np.ndarray:
            read["output"].put(np.zeros((n*6, 5120), np.float16))
            args = mixed_args if weights is mapped.fields else {}
            experts.door("placed_read" if args else "flash_read", status=status, rows=n, **read, **args, gate=weights["up"],
                         gate_scale=weights["up_scale"], down=weights["down"], down_scale=weights["down_scale"])()
            card.wait()
            assert status.get()[0] == 0
            return read["output"].get()

        wanted = prompt(resident)
        assert np.isfinite(wanted).all() and np.any(wanted)
        equal(f"read {n}", prompt(mapped.fields), wanted)
        print("matched read", n, flush=True)
        for room in read.values():
            room.free()


if __name__ == "__main__":
    main()
