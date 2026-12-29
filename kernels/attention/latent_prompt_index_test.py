# SPDX-License-Identifier: Apache-2.0
"""latent_prompt_index_test.py LIBS PLACE_SO INPUTS [--times] [--spoil] [--bad-post] [--pitch] [--bad-stripe].

Four independent rank inputs, replayed on one card against v41place. A whole
chunk at 65,472 keys, a ragged slice and a long table, including the received
scores and the lower-position tie rule. Timings are per scoring rank.
"""
import ctypes as C
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "experts/test"))
from six import Card, Kind, Room, good, laps, pointers, same  # noqa: E402


def ptr(x: Room) -> C.c_void_p:
    return C.c_void_p(x.at)


def meetings(libs):
    """All four queues, including an idle owner, reuse both stamp banks."""
    cards = [Card(0) for _ in range(4)]
    gates = [Kind(c, libs, "attention") for c in cards]
    boxes = {f"box{i}": Room(c, np.zeros(256, np.uint8)) for i,c in enumerate(cards)}
    meta = Room(cards[0], np.array([1, 128, 0, 0, 0, 0, 0, 31], np.int32))
    launches = [gate.door("latent_prompt_meet", rank=i, rows=31, layer=20, phase=phase,
                          meta=meta, **boxes) for phase in range(1, 7) for i,gate in enumerate(gates)]
    for launch in launches:
        launch()
    for card in cards:
        card.wait()
    for box in boxes.values():
        fault, generation = box.get().view(np.uint64)[:2]
        assert fault == 0 and generation == 6, (fault, generation)
        box.free()
    meta.free()
    print("four queues, six meetings")


def run(card, attn, old, home, rows, live, ratio, cap):
    objects = []

    def put(array):
        buf = Room(card, array)
        objects.append(buf)
        return buf

    def blank(*shape, dtype=np.float16):
        return put(np.zeros(shape, dtype=dtype))

    source = np.load(home / "input.npz")
    def repeat(key, width):
        return put(np.resize(source[key], (rows, width)))

    low, angles, hidden = repeat("low", 1280), repeat("angles", 64), repeat("hidden", 5120)
    status = blank(1, dtype=np.uint32)
    asked = [blank(4, rows, 560, dtype=np.uint8) for _ in range(4)]
    packed, inputs = [], []
    for rank in range(4):
        query, weights = blank(rows, 8, 128), blank(rows, 8)
        attn.door("latent_prompt_ask" if rows >= 128 else "latent_ask", rows=rows, low=low, matrix=put(source["index_query"][rank]), angles=angles,
                  hidden=hidden, project=put(source["index_project"][rank]), query=query, weights=weights)()
        inputs.append((query, weights))
        before, ours = (blank(rows, 560, dtype=np.uint8) for _ in range(2))
        good(old.v41place_ask(ptr(before), ptr(query), ptr(weights), rows, ptr(status), card.queue))
        attn.door("latent_pack", rows=rows, query=query, weights=weights, packed=ours, status=status)()
        send = {f"dst{i}": buf.at + rank * rows * 560 for i, buf in enumerate(asked)}
        attn.door("latent_prompt_spread", length=rows*560, input=ours, **send)()
        card.wait()
        assert status.get()[0] == 0
        packed.append(before.get())
    expected = np.stack(packed)
    for buf in asked:
        same("exchange", buf.get(), expected)

    part = (rows+63)//64*16
    stride = (cap+63)//64*64
    keys = np.resize(np.load(home / "keys.npy"), (cap, 68))
    mixed = np.concatenate([np.resize(np.load(home / "cache.npy"), (cap, 288)), keys], 1)
    cache, plane = put(mixed), put(keys)
    start = live * ratio - rows
    meta = put(np.array([1, start, 0, 0, 0, 0, 0, rows], np.int32))
    compact = blank(cap, 68, dtype=np.uint8)
    gather = attn.door("latent_prompt_keys", rows=rows, groups=cap, ratio=ratio, meta=meta,
                       cache=cache, output=compact)
    gather()
    card.wait()
    unpacked = compact.get()
    same("key plane", unpacked[:live], keys[:live])
    assert not np.any(unpacked[live:])
    # Keep the served scratch compact. At the engine's actual 524288
    # limit only our side needs a pitch of 262144 pairs. Total device
    # allocation stays below 5 GiB even with all four rank outputs.
    ref_stride = (live + 63) // 64 * 64 if "--pitch" in sys.argv else stride
    right = [blank(part, ref_stride) for _ in range(4)]
    tables = [blank(part, stride) for _ in range(4)]
    orders = (0x0e0e0e0e,)*12
    raw = (C.c_uint32*12)(*orders)
    addresses = pointers(*right)
    # v41place rejects an incomplete eight-pack in a tail below 512K
    # scores (it never calibrated that order). Extend its final two-row
    # tile to four to exercise its FP16 path in the same prescribed order.
    # Only the 1026 original rows are requested on either side.
    ref_rows = rows
    ref_asked = asked
    if rows == 1026 and live == 131073:
        ref_rows = 1028
        padded = put(np.pad(expected, ((0, 0), (0, 2), (0, 0))))
        ref_asked = [padded]*4

    def stock(rank):
        return lambda: good(old.v41place_score(ptr(ref_asked[rank]), ptr(plane), addresses, C.c_int64(part*ref_stride*2),
                                                rank, ref_rows, live, live, ref_stride, 0, rows, part, 32, C.c_int64(8<<20), raw, card.queue))
    def new(rank):
        return attn.door("latent_prompt_place", rows=rows, groups=cap, ratio=ratio, rank=rank, first=0,
                         count=rows, part=part, orders=orders, meta=meta, asked=asked[rank], keys=compact,
                         **{f"table{i}": buf for i, buf in enumerate(tables)})
    for rank in range(4):
        stock(rank)()
        new(rank)()
    card.wait()
    place_picks = []
    for rank in range(4):
        n = min(part, rows - rank*part)
        if n <= 0:
            continue
        want = right[rank].get()[:n]
        same("score table", tables[rank].get()[:n, :ref_stride], want)
        assert np.isfinite(want).all() and np.ptp(want) > 0
        positions = np.arange(start+rank*part, start+rank*part+n, dtype=np.uint64)
        state = blank(n, 516 + 132*((cap+16383)//16384), dtype=np.int32)
        chosen = blank(n, 512, dtype=np.int32)
        args = dict(rows=n, groups=cap, stride=stride, ratio=ratio, positions=put(positions),
                    valid=put(np.ones(n,np.uint8)), scores=tables[rank], state=state, chosen=chosen)
        attn.door("latent_clear", rows=n, groups=cap, state=state, chosen=chosen)()
        for phase in ("high","low","counts","pick"):
            attn.door("latent_"+phase, **args)()
        card.wait()
        choices = chosen.get()
        place_picks.append(choices)
        if "--spoil" in sys.argv:
            choices[-1, 0] ^= 1
        for i in sorted({0, n//2, n-1}):
            visible = (int(positions[i])+1)//ratio
            ids = np.argsort(-want[i, :visible].astype(np.float32), kind="stable")[:512]
            answer = np.full(512, -1, np.int32)
            answer[:len(ids)] = np.sort(ids)
            same("chosen", choices[i], answer)
    print(rows, live, cap, "scores and picks equal")
    if "--times" in sys.argv:
        assert "V100" in card.name
        place = new(0)
        laps(card, f"plane+place {rows} x {live}", stock(0), lambda: (gather(), place()), 2 if rows==4092 else 6)
    # The PUSH path puts complete FP16 keys in local scratch. Generate all
    # four stripes, then check every visible score against v41place as well.
    room = 6 * 4092 * 5120 * 2 - rows * 2048
    span = min(256, room // (4 * 2 * stride) // 16 * 16)
    inbox = [blank(4, span, stride) for _ in range(4)]
    out = [blank(span, stride) for _ in range(4)]
    expanded = blank(cap, 128)
    expand = attn.door("latent_prompt_expand", rows=rows, groups=cap, ratio=ratio, meta=meta, cache=cache, output=expanded)
    expand()
    per_rank = []
    expected = [t.get() for t in right]
    for first in range(0, rows, span * 4):
        count = min(rows-first, span*4)
        common = dict(rows=rows, groups=cap, ratio=ratio, meta=meta, count=count, part=span)
        pushes = [attn.door("latent_prompt_push", rank=r, first=first, **common, query=x, weights=w, keys=expanded,
                            **{f"box{i}": z for i, z in enumerate(inbox)}) for r, (x, w) in enumerate(inputs)]
        takes = [attn.door("latent_prompt_take", rank=r, **common, orders=orders, inbox=inbox[r], scores=out[r])
                 for r in range(4)]
        for step in pushes + takes:
            step()
        per_rank.extend((pushes[0], takes[0]))
        card.wait()
        for r, table in enumerate(out):
            start_row = first + r*span
            length = min(span, rows-start_row)
            if length < 1:
                continue
            got = table.get()
            if "--bad-post" in sys.argv:
                got.view(np.uint16)[length-1, live-1] ^= 1
            for j in range(length):
                owner, local = divmod(start_row+j, part)
                same("push and take", got[j, :live], expected[owner][local, :live])
    print(rows, live, "push and take equal")
    if "--times" in sys.argv:
        def whole():
            expand()
            for step in per_rank:
                step()
        laps(card, f"place vs local push+take {rows} x {live}", stock(0), whole, 2)
    if "--pitch" in sys.argv:
        # Replay all four producers and consumers in stream order. Query
        # rows move to different owners when a stripe changes size. Match
        # their final ordered selections to those from the PLACE table.
        positions = put(np.arange(start, start+rows, dtype=np.uint64))
        valid = put(np.ones(rows, np.uint8))
        state = blank(span, 516 + 132*((cap+16383)//16384), dtype=np.int32)
        want = np.concatenate(place_picks, 0)

        def replay(p):
            calls = [expand]
            chosen = blank(rows, 512, dtype=np.int32)
            for begin in range(0, rows, 4*p):
                count = min(rows - begin, 4*p)
                common = dict(rows=rows, groups=cap, ratio=ratio, meta=meta, count=count, part=p)
                for r, (x, w) in enumerate(inputs):
                    calls.append(attn.door("latent_prompt_push", rank=r, first=begin, **common, query=x, weights=w,
                                           keys=expanded, **{f"box{i}": z for i, z in enumerate(inbox)}))
                for r in range(4):
                    calls.append(attn.door("latent_prompt_take", rank=r, **common, orders=orders,
                                           inbox=inbox[r], scores=out[r]))
                    i = begin + r*p
                    length = min(p, rows - i)
                    if length <= 0:
                        continue
                    pick = dict(rows=length, groups=cap, state=state, chosen=chosen.at + i * 2048)
                    calls.append(attn.door("latent_clear", **pick))
                    for phase in ("high", "low", "counts", "pick"):
                        calls.append(attn.door("latent_" + phase, **pick, stride=stride, ratio=ratio,
                                               positions=positions.at + i * 8, valid=valid.at + i, scores=out[r]))

            def go():
                for call in calls:
                    call()
            go()
            card.wait()
            got = chosen.get()
            if "--bad-stripe" in sys.argv and p == span:
                got[-1, 0] ^= 1
            same(f"stripe of {p} with picks", got, want)
            return go

        short, wide = replay(32), replay(span)
        print(rows, live, "all four owners agree at 32 and", span, "rows per stripe")
        if "--times" in sys.argv:
            laps(card, f"32 vs {span} including selection, four ranks serial", short, wide, 1)
    for buf in objects:
        buf.free()


if __name__ == "__main__":
    card = Card(0)
    attn = Kind(card, Path(sys.argv[1]), "attention")
    meetings(Path(sys.argv[1]))
    old = C.CDLL(sys.argv[2])
    cases = ((4092, 65472, 2, 262144),) if "--pitch" in sys.argv else (
        (31, 512, 1, 1024), (127, 65536, 2, 65536), (128, 150006, 1, 262144),
        (128, 251130, 1, 524288), (1026, 131073, 2, 262144), (4092, 65472, 2, 65536))
    for shape in cases:
        run(card, attn, old, Path(sys.argv[3]), *shape)
