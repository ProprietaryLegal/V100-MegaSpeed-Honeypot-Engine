# SPDX-License-Identifier: Apache-2.0
"""flash_tall_test.py LIBS DATA --read-only measures the production door.
Add --against OLD_LIBS to compare two builds of that door on the same pack.

For a build with the experimental flash_tall door, omit --read-only to
compare the two doors. Only that comparison accepts --times and
--all-lengths SWEEP.so. Use the test with its build's generated header.

DATA is made by test/flash_tall_data.py using the publisher's third layer.
Time complete unweighted expert calls on one V100 only, including planning.
For the full length sweep, build the separate test helper with
nvcc -O3 -arch=compute_70 -shared -Xcompiler=-fPIC test/flash_tall_sweep.cu -o SWEEP.so
"""
from __future__ import annotations

import argparse
import ctypes as C
import os
from pathlib import Path
import sys
from collections.abc import Callable

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experts.test.six import Card, Kind, Room, same  # noqa: E402

H, M, PICKS = 5120, 576, 6
LENGTHS = (4092, 2168, 1024)


def compare(old: np.ndarray, new: np.ndarray, target: np.ndarray) -> None:
    """The allowance belongs to each single result, including results near zero."""
    assert old.shape == new.shape == target.shape and target.size and target.dtype == np.float64
    peak = np.zeros(2)
    squared = np.zeros(2)
    for start in range(0, len(old), 128):
        r = slice(start, start + 128)
        a, b = (np.abs(v[r] - target[r]) for v in (old, new))
        assert np.isfinite(a).all() and np.isfinite(b).all()
        worse = np.flatnonzero(b > a)
        if worse.size:
            row, pick, col = np.unravel_index(worse[0], a.shape)
            raise AssertionError(f"row {start+row}, route {pick}, column {col}: "
                                 f"error {b[row,pick,col]} exceeds {a[row,pick,col]}")
        peak = np.maximum(peak, [a.max(), b.max()])
        squared += [np.sum(a*a), np.sum(b*b)]
    print("values", target.size, "old and new FP64 max", peak, "rms", np.sqrt(squared / target.size))


class Energy:
    """NVML's cumulative millijoules on the one card given to this process."""

    def __init__(self) -> None:
        lib = self.lib = C.CDLL("libnvidia-ml.so.1")
        self.device = C.c_void_p()
        uuid = os.environ["CUDA_VISIBLE_DEVICES"]
        assert uuid.startswith("GPU-") and "," not in uuid
        self.check(lib.nvmlInit_v2())
        self.check(lib.nvmlDeviceGetHandleByUUID(uuid.encode(), C.byref(self.device)))
        cap = C.c_uint()
        self.check(lib.nvmlDeviceGetPowerManagementLimit(self.device, C.byref(cap)))
        print("power limit W", cap.value / 1000)

    @staticmethod
    def check(code: int) -> None:
        if code:
            raise RuntimeError(f"NVML returned {code}")

    def read(self) -> int:
        total = C.c_ulonglong()
        self.check(self.lib.nvmlDeviceGetTotalEnergyConsumption(self.device, C.byref(total)))
        return total.value


class Piece:
    def __init__(self, card: Card, kind: Kind, bank: dict[str, Room], hidden: np.ndarray, ids: np.ndarray):
        self.card = card
        self.rows = len(ids)
        self.buffers: dict[str, Room] = {}

        def room(key: str, values: np.ndarray) -> None:
            self.buffers[key] = Room(card, values)

        assert hidden.shape == (self.rows, H) and hidden.dtype == np.float16
        assert ids.shape == (self.rows, PICKS) and ids.dtype == np.int32
        room("hidden", hidden)
        room("ids", ids)
        room("status", np.zeros(1, np.uint32))
        room("plan", np.zeros((1153, 4), np.uint32))
        room("order", np.full(self.rows * PICKS, 65535, np.uint16))
        room("mid", np.full((self.rows * PICKS, M), np.nan, np.float16))
        room("output", np.full((self.rows, PICKS, H), np.nan, np.float16))
        self.kind, self.bank = kind, bank

    def launch(self, door: str) -> Callable[[], None]:
        return self.kind.door(door, rows=self.rows, **self.bank, **self.buffers)

    def result(self, door: str) -> tuple[np.ndarray, np.ndarray]:
        self.launch(door)()
        self.card.wait()
        assert self.buffers["status"].get()[0] == 0
        idx = self.buffers["order"].get()
        assert np.array_equal(np.sort(idx), np.arange(idx.size))
        mid = self.buffers["mid"].get()
        output = self.buffers["output"].get()
        assert np.isfinite(mid).all() and np.isfinite(output).all() and np.any(output)
        self.buffers["plan"].get()
        return output, mid[np.argsort(idx)].reshape(self.rows, PICKS, M)

    def free(self) -> None:
        for item in self.buffers.values():
            item.free()


def reject_invalid(card: Card, kind: Kind, bank: dict[str, Room], x: np.ndarray, ids: np.ndarray, door: str) -> None:
    # -1 in a real slot must not be confused with the planner's empty lanes.
    for rows, bad, prior in ((65, -1, 0), (1536, -1, 0), (65, 384, 0), (65, -2147483648, 0),
                             (65, 2147483647, 0), (65, 384, 17)):
        corrupt = ids[:rows].copy()
        corrupt[-1, -1] = bad
        piece = Piece(card, kind, bank, x[:rows], corrupt)
        piece.buffers["status"].put(np.array([prior], np.uint32))
        piece.launch(door)()
        card.wait()
        status = piece.buffers["status"].get()[0]
        assert status == (prior or 22), (door, rows, bad, status)
        assert np.isnan(piece.buffers["output"].get()).all()
        assert np.isnan(piece.buffers["mid"].get()).all()
        piece.free()
    print("bad IDs rejected, prior fault retained")


def sweep(lib: Path, piece: Piece, x: np.ndarray, ids: np.ndarray, old: np.ndarray, mid: np.ndarray) -> None:
    """Compare all values after a different rotation of the real rows for each length."""
    card, rooms = piece.card, piece.buffers
    check = C.CDLL(str(lib.resolve()))
    check.sweep_fill.argtypes = [C.c_void_p, C.c_int] + [C.c_void_p] * 7
    check.sweep_compare.argtypes = [C.c_void_p, C.c_int] + [C.c_void_p] * 6
    clean = np.array([0xffffffff], np.uint32)
    src, choices, want, inner, bad = (Room(card, v) for v in (x, ids, old, mid, clean))
    targets = [rooms[k].at for k in ("order", "mid", "output")]
    routes = np.arange(4096 * PICKS, dtype=np.uint16)
    for n in range(65, 4097):
        rc = check.sweep_fill(card.queue, n, src.at, choices.at, rooms["hidden"].at, rooms["ids"].at, *targets)
        assert not rc, ("fill", n, rc)
        piece.kind.door("flash_tall", rows=n, **piece.bank, **rooms)()

        def examine() -> int:
            rc = check.sweep_compare(card.queue, n, want.at, inner.at, *targets, bad.at)
            assert not rc, ("compare", n, rc)
            card.wait()
            return int(bad.get()[0])

        first = examine()
        assert first == clean[0], ("value mismatch", n, first)
        assert rooms["status"].get()[0] == 0
        keep = n * PICKS
        assert np.array_equal(np.sort(rooms["order"].get()[:keep]), routes[:keep])
        if n in (65, 4096):
            indices = (np.arange(n) * 211 + n) % 4096
            same("sweep hidden", rooms["hidden"].get()[:n], x[indices])
            same("sweep ids", rooms["ids"].get()[:n], ids[indices])
            out = rooms["output"].get()
            same("sweep output", out[:n], old[indices])
            out.view(np.uint16)[n-1, -1, -1] ^= 1
            rooms["output"].put(out)
            assert examine() == keep - 1, "sweep missed a changed final half"
            bad.put(clean)
        if n % 512 == 0:
            print("checked every length from 65 through", n, flush=True)
    for item in (src, choices, want, inner, bad):
        item.free()
    for name in ("mid", "plan"):
        rooms[name].get()
    piece.free()


def race(piece: Piece, energy: Energy) -> bool:
    calls = [piece.launch(name) for name in ("flash_read", "flash_tall")]
    # Long enough that the counter can change many times in each sample.
    repeat = 32 * (4092 // piece.rows)
    for call in calls:
        piece.card.microseconds(call, 5)
    won = True
    for lap in range(5):
        results = []
        for call in calls:
            before = energy.read()
            ms = piece.card.microseconds(call, repeat) / 1000
            delta = energy.read() - before
            assert delta > 0 and ms > 0
            results.append((ms, delta / (1000 * repeat)))
            assert piece.buffers["status"].get()[0] == 0
        print(piece.rows, "lap", lap+1, "old/new (ms, J)", *results, flush=True)
        won &= results[1][0] < results[0][0]
    return won


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("libs", type=Path)
    cli.add_argument("data", type=Path)
    cli.add_argument("--layer", choices=(0, 1, 2), type=int, default=2)
    cli.add_argument("--read-only", action="store_true",
                     help="check flash_read against FP64 across two piece sizes")
    cli.add_argument("--against", type=Path, help="also require exact flash_read outputs and middles from this build")
    cli.add_argument("--times", action="store_true")
    cli.add_argument("--all-lengths", type=Path)
    args = cli.parse_args()
    if args.read_only and (args.times or args.all_lengths):
        cli.error("--times and --all-lengths require the second door")
    if args.against and not args.read_only:
        cli.error("--against compares two flash_read builds and requires --read-only")
    card = Card(0)
    print(card.name, flush=True)
    if args.times and "V100" not in card.name:
        raise ValueError("speed needs a V100")
    kind = Kind(card, args.libs, "experts")
    if not args.read_only and "experts_flash_tall" not in kind.forms:
        raise AssertionError("missing flash_tall door")
    print("layer", args.layer, flush=True)
    with np.load(args.data / f"layer{args.layer}.npz") as cut:
        x, ids = cut["hidden"], cut["ids"]
    assert x.shape == (4096, H) and ids.shape == (4096, PICKS)
    assert np.all((ids >= 0) & (ids < 384)) and np.all(np.diff(np.sort(ids, axis=1), axis=1))

    def read(name: str) -> np.ndarray:
        return np.load(args.data / f"{name}.npy", mmap_mode="r")

    bank = {}
    for label, elements in (("gate", 2*H*M), ("down", H*M)):
        for name, width in ((label, elements//2), (label+"_scale", elements//32)):
            v = read(name)
            assert v.shape == (384, width) and v.dtype == np.uint8
            bank[name] = Room(card, v)

    def make(rows: np.ndarray) -> Piece:
        return Piece(card, kind, bank, x[rows], ids[rows])

    def evaluate(rows: np.ndarray, door: str, library: Kind = kind) -> tuple[np.ndarray, np.ndarray]:
        piece = Piece(card, library, bank, x[rows], ids[rows])
        result = piece.result(door)
        piece.free()
        return result

    reject_invalid(card, kind, bank, x, ids, "flash_read" if args.read_only else "flash_tall")
    # The old door ends at 4092. The overlap checks the small geometry as well.
    old, mid = evaluate(np.arange(4092), "flash_read")
    last, tail = evaluate(np.arange(4096-65, 4096), "flash_read")
    same("old overlap", old[-61:], last[:61])
    same("middle overlap", mid[-61:], tail[:61])
    old = np.concatenate((old, last[-4:]))
    mid = np.concatenate((mid, tail[-4:]))
    target = read("fp64").reshape(old.shape)
    if args.read_only:
        if args.against:
            control = Kind(card, args.against, "experts")
            for rows in (np.arange(4092), np.arange(4096-65, 4096)):
                expected, inner = evaluate(rows, "flash_read", control)
                same("control output", old[rows], expected)
                same("control middle", mid[rows], inner)
            print("both builds match on all 4096 rows")
        # A real row must keep its bits when 1,024 rows use the 32-row
        # tiles instead of the long read's 40. Check every route on both.
        parts = [evaluate(rows, "flash_read") for rows in np.split(np.arange(4096), 4)]
        short = np.concatenate([y for y, _ in parts])
        compare(old, short, target)
        same("four short pieces", short, old)
        same("four short middles", np.concatenate([z for _, z in parts]), mid)
        print("flash_read matches across both partitions")
        return

    new, middle = evaluate(np.arange(4096), "flash_tall")
    compare(old, new, target)
    same("middle", middle, mid)
    same("all routes", new, old)

    # Neighbours and positions change. Repeating one real row forces every
    # multiple-of-eight boundary, including a one-row remainder after 80.
    def check(rows: np.ndarray) -> None:
        result, stage = evaluate(rows, "flash_tall")
        same(f"{len(rows)} rows", result, old[rows])
        same(f"{len(rows)} middle", stage, mid[rows])

    for n in (7, 64, 65, 79, 80, 81, 88, 89, 96, 97, 104, 105, 112, 113, 120, 121,
              128, 129, 136, 137, 144, 145, 152, 153, 159, 160, 161):
        check(np.zeros(n, dtype=np.int32))
    for n in (65, 127, 511, 1024, 1535, 1536, 2168, 4092, 4096):
        check(np.arange(n)[::-1])
    if args.all_lengths:
        sweep(args.all_lengths, make(np.arange(4096)), x, ids, old, mid)

    results = []
    energy = Energy() if args.times else None
    for n in LENGTHS:
        piece = make(np.arange(n))
        got, stage = piece.result("flash_tall")
        same(f"prefix {n}", got, old[:n])
        same(f"prefix {n} middle", stage, mid[:n])
        print(n, "rows match", got.size, "values", flush=True)
        if energy is not None:
            results.append(race(piece, energy))
        piece.free()
    if energy is not None:
        energy.check(energy.lib.nvmlShutdown())
        assert len(results) == len(LENGTHS) and all(results), "did not win every lap"


if __name__ == "__main__":
    main()
