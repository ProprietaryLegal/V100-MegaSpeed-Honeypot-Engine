# SPDX-License-Identifier: Apache-2.0
"""flash_read_tap_test.py LIBS DRAFT_INPUTS STREAM_INPUTS [--spoil] [--times] [--against OLD_LIBS].

Test both halves of the ring, including the 124-row rewind. Capture
residuals from three layers and multiply merged checkpoint matrices in
ordinary row order on CPU. --against also requires every ring byte of the
original six-row spark_context kernel and times equal windows on V100 with --times.
"""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "experts/test"))
from six import Card, Kind, Room, same  # noqa: E402
from product_pairs import pairs  # noqa: E402


def run(card, state, draft, original, sources, merged, norm, rows, start):
    keep = []
    def room(a):
        b = Room(card, np.ascontiguousarray(a))
        keep.append(b)
        return b

    def zero(*dims, kind=np.float16):
        return room(np.zeros(dims, kind))

    # Distinct source rows, reused in the order of the real streams.
    kept = min(rows, 256)
    taps, wanted = {}, []
    for i, residual in enumerate(sources):
        stream = room(np.resize(residual, (rows, 4, 5120)))
        tap = zero(rows, 5120)
        state.door("flash_read_tap", rows=rows, wide=stream, tap=tap)()
        card.wait()
        actual = tap.get()
        assert not actual[:-kept].any()
        tail = residual[np.arange(rows-kept, rows) % len(residual)]
        mean = (np.sum(tail, axis=1, dtype=np.float32) / 256).astype(np.float16)
        same(f"tap {i}", actual[-kept:], mean)
        if rows >= 8:
            # Four ranks capture disjoint parts of the final 256 rows.
            # Assemble in original row order for the real draft below.
            tap.put(np.zeros_like(actual))
            width = (rows+3)//4
            for rank in range(4):
                first = max(rows-kept, rank*width)
                end = min(rows, (rank+1)*width)
                if end > first:
                    state.door("flash_read_tap", rows=end-first, wide=stream.at+first*81920,
                               tap=tap.at+first*10240)()
            card.wait()
            same(f"owned tap {i}", tap.get(), actual)
        wanted.append(mean)
        taps[f"tap{i}"] = tap
    order = np.arange(32).reshape(4, 2, 4).transpose(1, 0, 2).ravel()
    matrix = room(merged.reshape(3, 16, 32, 3, 640, 8)[:, :, order].transpose(0, 3, 1, 4, 2, 5))
    weight, ring = room(norm), zero(3, 256, 512)
    positions, angles = zero(rows, kind=np.uint64), zero(rows, 64, kind=np.float32)
    clear, sums = zero(4162, kind=np.int32), zero(22, 3, 3, 6, 512, kind=np.float32)
    number = zero(1, kind=np.int32)
    meta = room(np.array([1, start, 0, 0, 0, 0, 0, rows], np.int32))

    def window(lib, n, target):
        stamp = lib.door("spark_stamp", rows=n, meta=meta, following=None, kept=number,
                         positions=positions, angles=angles, clear=clear)
        context = lib.door("spark_context", rows=n, **taps, kept=number, positions=positions,
                         angles=angles, matrix=matrix, norm=weight, ring=target, sums=sums, arrived=clear)
        def call():
            stamp()
            context()
        return call

    def windows(lib, target):
        last = window(lib, rows, target)
        if rows <= 128:
            return last, last
        early = window(lib, rows-128, target)
        def both():
            early()
            last()
        return last, both

    last, both = windows(draft, ring)
    both()
    card.wait()
    keys = ring.get()
    assert not clear.get().any()
    if original is not None:
        reference = zero(3, 256, 512)
        old_last, old_both = windows(original, reference)
        old_both()
        card.wait()
        same(f"{rows} spark_context", keys, reference.get())
        assert not clear.get().any()
    if "--spoil" in sys.argv and rows > 128:
        keys[2, (start+rows-kept) % 256, :] = 0
    places = np.arange(start+rows-kept, start+rows)
    mask = np.ones(256, bool)
    mask[places % 256] = False
    assert not np.any(keys[:, mask])
    x = np.concatenate(wanted, 1).astype(np.float32)
    ref = x @ merged.astype(np.float32).swapaxes(-1, -2)
    ref = (ref / np.sqrt(np.mean(ref**2, axis=2, keepdims=True)+1e-20)
           * norm[:, None]).astype(np.float16).astype(np.float32)
    turn = np.exp(1j*np.outer(places, 10000.**(-np.arange(32)/32)))
    rotated = (ref[:, :, -64::2]+1j*ref[:, :, -63::2])*turn
    ref[:, :, -64::2], ref[:, :, -63::2] = rotated.real, rotated.imag
    error = np.linalg.norm(keys[:, places % 256]-ref, axis=2) / np.linalg.norm(ref, axis=2)
    # An E4M3 bin edge can move across the two reduction orders.
    assert error.max() <= 1/16, error.max()
    print(rows, kept, "keys in each of three rings, max relative error", error.max())
    if "--times" in sys.argv:
        assert rows > 128
        if original is not None:
            pairs(card, "spark_context 128 keys", old_last, last, 4)
            pairs(card, "spark_context 256 keys", old_both, both, 4)
            pairs(card, "spark_context old 128 vs resumable 256", old_last, both, 4)
        else:
            pairs(card, "spark_context last 128 vs resumable 256", last, both, 4)
    for buf in keep:
        buf.free()


def written(card, state, residual):
    """A round's rows reach the drafter exactly as a prompt's do: the mean times 2^-6, rounded once, also where the mean itself is beyond FP16."""
    strong = residual[:6].copy()
    strong[2] *= 1.0e5 / np.abs(strong[2].mean(0)).max()
    assert np.abs(strong.mean(1)).max() > 65504
    for rows in range(1, 7):
        stream, tap = Room(card, np.ascontiguousarray(strong[:rows])), Room(card, np.zeros((rows, 5120), np.float16))
        state.door("tap", rows=rows, wide=stream, mean=tap)()
        card.wait()
        expected = (np.sum(strong[:rows], axis=1, dtype=np.float32) / 256).astype(np.float16)
        assert np.isfinite(expected).all()
        same(f"round of {rows}", tap.get(), expected)
        stream.free(), tap.free()


if __name__ == "__main__":
    card = Card(0)
    libs, inputs, captures = map(Path, sys.argv[1:4])
    state, draft = (Kind(card, libs, k) for k in ("state", "draft"))
    original = Kind(card, Path(sys.argv[sys.argv.index("--against")+1]), "draft") if "--against" in sys.argv else None
    sources = [np.load(captures / f"half{i}.npz")["residual"] for i in (5, 15, 29)]
    merged = np.load(inputs / "merged.npy")
    norm = np.stack([np.load(inputs / f"layer{i}.npz")["knorm"] for i in range(3)])
    written(card, state, sources[0])
    for n in ([4092] if "--times" in sys.argv else [7, 8, 9, 10, 31, 32, 33, 127, 128, 129, 159, 161, 255, 256, 257, 513, 1024, 4092]):
        run(card, state, draft, original, sources, merged, norm, n, 524288-n)
