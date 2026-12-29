# SPDX-License-Identifier: Apache-2.0
"""latent_prompt_read_test.py OURS OLD_ATTN_SO INPUTS [--times] [--spoil].

The old two launches see a plane and a power-of-two mask. The new cache
interleaves the same 288 bytes with its 68 index bytes. Empty selection tests
the first two layers without a cache.
"""
import ctypes as C
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "experts/test"))
from six import Card, Kind, Room, good, laps, same  # noqa: E402


def main() -> None:
    card = Card(0)
    print(card.name)
    attn = Kind(card, Path(sys.argv[1]), "attention")
    stock = C.CDLL(sys.argv[2]).v41pf25_attend
    home = Path(sys.argv[3])
    data = np.load(home / "input.npz")
    for n, ratio, groups in ((7, 0, 512), (127, 2, 512), (256, 1, 512), (4092, 2, 512), (4092, 0, 512), (4092, 2, 131072)):
        packed = np.resize(np.load(home / "cache.npy"), (groups, 288))
        mixed = np.concatenate((packed, np.resize(np.load(home / "keys.npy").view(np.uint8), (groups, 68))), axis=1)
        bufs = []

        def put(x):
            buf = Room(card, x)
            bufs.append(buf)
            return buf

        start = 0 if n == 7 else 128001
        positions = np.arange(start, start+n, dtype=np.uint64)
        pos, valid = put(np.zeros(n, np.uint64)), put(np.zeros(n, np.uint8))
        joined = np.resize(data["raw"], (n, 1792))
        query, keys = put(np.zeros((n, 1280), np.float16)), put(np.zeros((n, 512), np.float16))
        turns = put(np.zeros((n, 64), np.float32))
        meta = put(np.asarray([1, start, 0, 0, 0, 0, 0, n], dtype=np.int32))
        attn.door("latent_prompt_split", rows=n, first=0, indexed=bool(ratio), meta=meta, joined=put(joined),
                  query=query, keys=keys, positions=pos, valid=valid, angles=turns)()
        card.wait()
        same("split queries", query.get(), joined[:, :1280].copy())
        same("split keys", keys.get(), joined[:, 1280:].copy())
        same("positions", pos.get(), positions)
        same("valid", valid.get(), np.ones(n, np.uint8))
        assert np.isfinite(turns.get()).all()
        # The installed six-row launch uses the same absolute angles on an offset of this chunk.
        first = n - 6
        sample = put(np.empty((6, 64), np.float32))
        attn.door("latent_clock", rows=6, first=first, indexed=bool(ratio), meta=meta,
                  positions=put(np.empty(6, np.uint64)), valid=put(np.empty(6, np.uint8)), angles=sample,
                  scores=put(np.empty((6, 16, 640), np.uint32)) if ratio else None,
                  taken=put(np.empty((6, 2, 4), np.uint32)) if ratio else None,
                  made=put(np.empty((7, 512), np.float16)) if ratio else None)()
        card.wait()
        same("turns", turns.get()[-6:], sample.get())
        if n == 4092:
            # A local projection starts at the lane's absolute position.
            for start_row in range(0, n, 1023):
                sl = slice(start_row, start_row + 1023)
                local = put(np.zeros(1023, np.uint64))
                local_turn = put(np.zeros((1023, 64), np.float32))
                attn.door("latent_prompt_split", rows=1023, first=start_row, indexed=bool(ratio), meta=meta,
                          joined=put(joined[sl]), query=query, keys=keys, positions=local,
                          valid=valid, angles=local_turn)()
                card.wait()
                same("quarter positions", local.get(), positions[sl])
                same("quarter Q", query.get()[:1023], joined[sl, :1280].copy())
                same("quarter KV", keys.get()[:1023], joined[sl, 1280:].copy())
                same("quarter turns", local_turn.get(), turns.get()[sl])
            same("last quarter end", local_turn.get()[-6:], sample.get())
        remote = put(np.zeros((n, 64), np.float32))
        attn.door("latent_prompt_clock", rows=n, indexed=bool(ratio), meta=meta,
                  positions=pos, valid=valid, angles=remote)()
        card.wait()
        same("remote turns", remote.get()[-6:], sample.get())
        same("remote positions", pos.get(), positions)
        query = put(np.resize(data["query"], (n, 16, 512)))
        angle = put(np.resize(data["angles"], (n, 64)))
        sink = put(data["sink"])
        before = np.resize(data["raw"], (256, 512))
        incoming = np.resize(data["raw"], (n, 512))
        ring, window = put(before), put(incoming)
        plane, cache = put(packed), put(mixed)
        chosen = put(np.tile(np.arange(512, dtype=np.int32) if ratio else np.full(512, -1, np.int32), (n, 1)))
        if groups > 512:
            # Spread the 512 choices across the actual visible cache.
            ids = (positions + 1)[:, None] // ratio * np.arange(1, 513) // 512 - 1
            chosen.put(ids.astype(np.int32))
        scores, scratch = (put(np.full((n, 16, 640), i, np.float32)) for i in (-1, 1))
        got, want = (put(np.full((n, 16, 512), i, np.float16)) for i in (-1, 1))
        args = [C.c_void_p(x.at) for x in (query, angle, ring, window, plane, pos, valid, chosen, sink, scratch, want)]

        def old():
            good(stock(*args, n, n, groups, max(ratio, 1), n, card.queue))

        old()
        card.wait()
        args_new = dict(rows=n, groups=groups, ratio=max(ratio, 1), positions=pos,
                        valid=valid, angles=angle, ring=ring, window=window, chosen=chosen if ratio else None,
                        cache=cache if ratio else None, query=query, sink=sink, scores=scores, output=got)
        new = attn.door("latent_prompt_read", keep=n, **args_new)
        new()
        card.wait()
        value = got.get()
        if "--spoil" in sys.argv:
            value.view(np.uint16)[-1, -1, -1] ^= 1
        same("scores", scores.get(), scratch.get())
        same("values", value, want.get())
        assert np.isfinite(value).all() and np.ptp(value) > 0
        print(f"{n} rows, ratio {ratio}, all scores and outputs equal")
        if "--times" in sys.argv and n == 4092:
            assert "V100" in card.name
            laps(card, f"prompt read ratio {ratio}", old, new, 3)
        if n > 128:
            got.put(np.full(got.shape, -77, np.float16))
            first = n - 128
            args_new["query"] = query.at + first * 16384
            short = attn.door("latent_prompt_read", keep=128, **args_new)
            short()
            card.wait()
            suffix = got.get()
            same("scores of last rows", scores.get()[:128], scratch.get()[first:])
            same("outputs of last rows", suffix[:128], want.get()[first:])
            assert np.all(suffix[128:] == -77)
            if "--times" in sys.argv and n == 4092:
                laps(card, f"full vs 128 ratio {ratio}", old, short, 3)
        if n == 4092 and ratio and groups > 512:
            # The compact values replace Q only after its final score.
            hot = put(np.zeros_like(packed))
            stage = attn.door("latent_prompt_hot", rows=n, groups=groups, ratio=ratio, meta=meta, cache=cache, output=hot)
            common = dict(rows=n, groups=groups, ratio=ratio, positions=pos, valid=valid, angles=angle, ring=ring,
                          window=window, chosen=chosen, cache=hot, scores=scores)
            score = attn.door("latent_scores", query=query, **common)
            value_hot = attn.door("latent_values", sink=sink, output=got, **common)

            def compact():
                stage()
                score()
                value_hot()

            compact()
            card.wait()
            live = (start + n) // ratio
            copied = hot.get()[:live]
            if "--bad-hot" in sys.argv:
                copied[-1, 0] ^= 1
            same("compact keys", copied, packed[:live])
            same("compact scores", scores.get(), scratch.get())
            same("compact outputs", got.get(), want.get())
            print(n, groups, "hot keys, scores and outputs equal")
            if "--times" in sys.argv:
                laps(card, f"prompt compact ratio {ratio}", old, compact, 3)
            attn.door("latent_values", sink=sink, output=query, **common)()
            card.wait()
            same("overwrite Q", query.get(), want.get())
        attn.door("latent_publish", rows=n, positions=pos, window=window, ring=ring)()
        card.wait()
        before[positions[-256:] % 256] = incoming[-256:]
        same("ring", ring.get(), before)
        for x in bufs:
            x.free()


if __name__ == "__main__":
    main()
