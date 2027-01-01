# SPDX-License-Identifier: Apache-2.0
"""refill.py KERNELS [POOL_SLOTS]. Check each byte of experts_refill into a shared whole-quarter Pool."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[2] / "test"))
from card import Card, Kind, Room  # noqa: E402

# pack::deepseek::words::PLANES (20 scales packed per 8-byte word).
PLANES = (1152 * 2560, 1152 * 8 * 8, 5120 * 288, 5120 * 8)
QUARTER = sum(PLANES)
assert QUARTER == 4_538_368


def verify(source: np.ndarray, table: np.ndarray, actual: np.ndarray) -> int:
    nonzero = 0
    pool = actual.reshape(-1, QUARTER)
    plane_starts = np.cumsum([0, *PLANES[:-1]])
    for slot in range(pool.shape[0]):
        hits = np.flatnonzero(table == slot)
        if hits.size == 0:
            if not np.all(pool[slot] == 0xFF):
                raise AssertionError(f"untouched pool slot {slot} was modified")
            continue
        expert = int(hits[0])
        for start, width in zip(plane_starts, PLANES):
            before = source[start * 384 + expert * width:start * 384 + (expert + 1) * width]
            after = pool[slot, start:start + width]
            if not np.array_equal(before, after):
                raise AssertionError(f"wrong resident byte in plane {start}, slot {slot}, expert {expert}")
            nonzero += int(np.count_nonzero(after))
    assert nonzero
    return nonzero


def main() -> None:
    card = Card(0)
    lib = Kind(card, Path(sys.argv[1]), "experts")
    pool_slots = int(sys.argv[2]) if len(sys.argv) > 2 else 640
    priority = np.fromfile(Path(__file__).parents[3] / "crates/deepseek/src/priority.bin", "<u2").reshape(40, 384)
    draw = np.random.default_rng(2026)
    total = live = 0
    for layer, count, times in [(9, 1, 1), (19, 253, 1), (29, 272, 10), (39, 384, 1)]:
        raw = draw.integers(1, 255, size=384 * QUARTER, dtype=np.uint8)
        source = Room(card, raw)
        empty = np.full(pool_slots * QUARTER, 0xFF, np.uint8)
        cache = Room(card, empty)
        table = np.full(384, -1, np.int32)
        places = Room(card, table)
        status = Room(card, np.zeros(1, np.uint32))
        call = lib.door("refill", layer=layer, slots=pool_slots, source=source, places=places, cache=cache, status=status)
        ids = np.flatnonzero(priority[layer] < count)
        for index in range(times):
            if index and index <= times // 2:
                ids = draw.permutation(384)[:count]
            chosen_slots = np.arange(count, dtype=np.int32) if index == 0 else draw.choice(pool_slots, size=count, replace=False).astype(np.int32)
            table.fill(-1)
            table[ids] = chosen_slots
            places.put(table)
            cache.put(empty)
            call()
            card.wait()
            assert status.get()[0] == 0 and np.array_equal(places.get(), table)
            actual = cache.get()
            live += verify(raw, table, actual)
            total += count * QUARTER
            if index == 0:
                for boundary in np.cumsum([0, *PLANES]):
                    byte = min(int(boundary), QUARTER - 1)
                    actual[byte] ^= 1
                    try:
                        verify(raw, table, actual)
                    except AssertionError as error:
                        assert "wrong resident byte" in str(error)
                    else:
                        raise AssertionError(f"missed a spoiled byte at {byte}")
                    actual[byte] ^= 1
        assert np.array_equal(source.get(), raw)
        for room in (source, cache, places, status):
            room.free()
        print(f"layer {layer}, {count}/{pool_slots} slots x {times}, {total} bytes checked, {live} nonzero", flush=True)


if __name__ == "__main__":
    main()
