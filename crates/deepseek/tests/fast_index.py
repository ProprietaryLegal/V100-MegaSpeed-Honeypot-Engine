# SPDX-License-Identifier: Apache-2.0
"""Run from this tree with kernel test helpers on PYTHONPATH. DATA LIBS [spoil]."""
from pathlib import Path
from statistics import median
import sys
import numpy as np
from card import Kind
from latent import card, home, put, zero, slots, rank_queries

op = Kind(card, Path(sys.argv[2]), "attention").door
ranks = rank_queries(6)
data = np.load(home / "input.npz")
for i,(expected_q,expected_w) in enumerate(ranks):
    turns = zero(6,64,dtype=np.float32)
    positions = zero(6,dtype=np.uint64)
    live = zero(6,dtype=np.uint8)
    aq,aw = zero(6,8,128),zero(6,8)
    op("latent_index_clock",rows=6,narrow=False,meta=put(np.array([1,3,0,0,0,0,0,6],np.int32)),
       positions=positions,valid=live,angles=turns,stats=zero(4,dtype=np.uint64),query=aq,weights=aw)()
    op("latent_ask",rows=6,low=put(data["low"]),matrix=put(data["index_query"][i]),
       angles=turns,hidden=put(data["hidden"]),project=put(data["index_project"][i]),query=aq,weights=aw)()
    card.wait()
    np.testing.assert_array_equal(positions.get(),data["positions"])
    np.testing.assert_array_equal(aq.get(),expected_q.get())
    np.testing.assert_array_equal(aw.get(),expected_w.get())
print("generated turns and all four ASKs match")
q = put(np.stack([p.get() for p, _ in ranks]))
w = put(np.stack([p.get() for _, p in ranks]))
raw = np.load(home / "keys.npy")
code = np.stack((raw[:, :64] & 15, raw[:, :64] >> 4), -1).reshape(-1, 128)
keys = np.take(np.array([0, .5, 1, 1.5, 2, 3, 4, 6], np.float32), code & 7)
keys *= np.where(code & 8, -1., 1.) * np.exp2(raw[:, 64:].astype(np.float32)-127).repeat(32, axis=1)
score = np.zeros((6, len(keys)), np.float32)
for query, weights in ranks:
    dot = (query.get().astype(np.float32) @ keys.T).astype(np.float16)
    score += (np.maximum(dot, 0) * weights.get()[:, :, None]).sum(axis=1, dtype=np.float32).astype(np.float16)
score = score.astype(np.float16)
assert np.ptp(score.astype(np.float32), axis=1).max() > 0


def run(calls):
    for call in calls:
        call()


def case(cap, ratio, rows, level):
    before = len(slots)
    # Permute published keys so score ties cross the boundaries of every owner.
    ids = np.arange(cap, dtype=np.int32)
    src = (ids * 17 + ids // 5 + ids // 71) % len(raw)
    cache = np.zeros((cap, 356), np.uint8)
    cache[:, 288:] = raw[src]
    n = np.arange(cap*ratio-5, cap*ratio+1) // ratio
    valid = put((np.arange(6) < rows).astype(np.uint8))
    narrow = level == 2
    groups = min(cap, 16384) if narrow else cap
    pitch = (groups+511)//512*512
    blocks = np.full((6, 2048), -1, np.int32)
    want = np.full((6, 512), -1, np.int32)
    visible = n.copy()
    for r in range(rows):
        live = ids[:n[r]]
        scores = score[r, src[:n[r]]]
        if level:
            peaks = np.maximum.reduceat(scores, live[::8])
            peaks[-1] = np.inf
            take = np.sort(np.argsort(-peaks, kind="stable")[:2048])
            blocks[r, :len(take)] = take
            if narrow:
                live = (8*take[:, None]+np.arange(8)).ravel()
                live = live[live < n[r]]
                visible[r] = len(live)
        picks = live[np.argsort(-scores[live], kind="stable")[:512]]
        want[r, :len(picks)] = np.sort(picks)
    actual = zero(6, 512, dtype=np.int32)
    pos = put(visible*ratio - 1)
    common = dict(groups=groups, ratio=ratio, positions=pos, valid=valid)
    parts = zero(4, 6, pitch)
    counts = zero(4, 12294, dtype=np.int32)
    sums = zero(4, 6, pitch//4)
    mail = zero(196704, dtype=np.uint8)
    full = zero(6, pitch) if level == 1 else None
    table = put(blocks) if narrow else None
    storage = put(cache)
    status = zero(1, dtype=np.uint32)
    calls = [
        op("latent_scan", **common, status=status, capacity=cap, cache=storage, blocks=table, query=q, weights=w,
           parts=parts, stats=zero(4, dtype=np.uint64), counts=counts, mail=mail),
        op("latent_sum", **common, parts=parts, counts=counts, sums=sums, scores=full),
        op("latent_post", **common, sums=sums, counts=counts, mail=mail),
        op("latent_best" if groups <= 524800 else "latent_wide", status=status, **common, mail=mail, chosen=actual),
    ]
    if level == 1:
        got_blocks = zero(6, 2048, dtype=np.int32)
        calls.append(op("latent_blocks", rows=rows, groups=groups, stride=pitch, positions=pos, valid=valid,
                        scores=full, blocks=got_blocks, peaks=zero(6, pitch//8)))
    if narrow:
        calls.append(op("latent_remap", rows=rows, blocks=table, chosen=actual))
    run(calls)
    card.wait()
    np.testing.assert_array_equal(status.get(), [0])
    if "spoil" in sys.argv:
        want[0, 0] = -2
    np.testing.assert_array_equal(actual.get(), want)
    if level == 1:
        np.testing.assert_array_equal(got_blocks.get()[:rows], blocks[:rows])
    timings = [card.microseconds(lambda: run(calls), 5) for _ in range(3)]
    np.testing.assert_array_equal(actual.get(), want)
    print(f"{rows} rows, {cap} places, ratio {ratio}, level {level}, picks match, {median(timings):.2f} us")
    if cap <= 131072:
        # Each rank owns different 128-place stripes. Run the four ranks
        # sequentially per phase on one card. Every mailbox must clear.
        boxes = [put(np.full((6,pitch),65535,np.uint16)) for _ in ranks]
        mails = [zero(196704,dtype=np.uint8) for _ in ranks]
        hist = [zero(12294,dtype=np.int32) for _ in ranks]
        quarters = [zero(6,pitch//4) for _ in ranks]
        for k,(query,weight) in enumerate(ranks):
            op("latent_seek_mixed",**common,status=status,rank=k,capacity=cap,query=query,weights=weight,
               cache=storage,blocks=table,stats=zero(4,dtype=np.uint64),counts=hist[k],
               **{f"box{j}":v for j,v in enumerate(boxes)})()
        mirrors = {f"table{i}":zero(6,pitch//4) for i in range(4)} if level==1 else {}
        for k in range(4):
            op("latent_share" if level==1 else "latent_own", status=status, **common,rank=k,inbox=boxes[k],
               counts=hist[k],sums=quarters[k],**mirrors)()
        for k in range(4):
            op("latent_send",**common,rank=k,told=level==1,sums=quarters[k],counts=hist[k],
               **{f"mail{j}":v for j,v in enumerate(mails)})()
        for k in range(4):
            op("latent_best",status=status,**common,mail=mails[k],chosen=actual)()
            if narrow:
                calls[-1]()
            if level==1:
                picked = zero(6,2048,dtype=np.int32)
                op("latent_short",rows=rows,groups=groups,positions=pos,valid=valid,fours=mirrors[f"table{k}"],blocks=picked)()
            card.wait()
            if level==1:
                np.testing.assert_array_equal(picked.get(),blocks)
            np.testing.assert_array_equal(actual.get(),want)
            assert (boxes[k].get()==65535).all()
        np.testing.assert_array_equal(status.get(), [0])
        print("TP4 picks match on every stripe")
    if rows == 6 and cap in (65536, 131072):
        data = np.load(home / "input.npz")
        matrix = np.fromfile(Path(sys.argv[2]) / "index.bin", np.uint8)
        inputs = dict(rows=6, span=matrix.size, matrix=put(matrix), hidden=put(data["hidden"]),
                      low=put(data["low"]), meta=put(np.array([1, cap*ratio-6]+[0]*6, np.int32)),
                      temp=zero(6, 8192, dtype=np.float32))
        old = zero(6, 512, dtype=np.int32)
        reference = op("select", **inputs, groups=cap, ratio=ratio, level=level, cache=storage,
                       blocks=put(blocks) if level else None, chosen=old)
        frame = op("latent_frame", **inputs, first=0, narrow=narrow, positions=pos, valid=valid,
                   query=q, weights=w, stats=zero(4, dtype=np.uint64))
        def fast():
            frame()
            run(calls)
        times = {reference: [], fast: []}
        for pair in ((reference, fast), (fast, reference))*2:
            for fn in pair:
                times[fn].append(card.microseconds(fn, 1))
        np.testing.assert_array_equal(actual.get(), old.get())
        print(f"projection included, alternating medians {median(times[reference]):.2f} -> {median(times[fast]):.2f} us")
        # End a read with a five-row tile. The first six rows are in the same
        # chat. The independent full-width call computes all eleven positions.
        inputs.update(rows=11, meta=put(np.array([1, cap*ratio-11]+[0]*6, np.int32)),
                      temp=zero(11, 8192, dtype=np.float32),
                      hidden=put(np.concatenate([data["hidden"][:5],data["hidden"]])),
                      low=put(np.concatenate([data["low"][:5],data["low"]])))
        all_rows = zero(11, 512, dtype=np.int32)
        all_blocks = put(np.concatenate([blocks[:5],blocks])) if level else None
        op("select", **inputs, groups=cap, ratio=ratio, level=level, cache=storage,
           blocks=all_blocks, chosen=all_rows)()
        inputs.update(rows=5, hidden=put(data["hidden"][1:]), low=put(data["low"][1:]))
        if narrow:
            table.put(np.concatenate([blocks[1:],blocks[:1]]))
        op("latent_frame", **inputs, first=6, narrow=narrow, positions=pos, valid=valid,
           query=q, weights=w, stats=zero(4, dtype=np.uint64))()
        # Postprocessing touches the five valid rows only.
        if narrow:
            calls[-1] = op("latent_remap", rows=5, blocks=table, chosen=actual)
        run(calls)
        card.wait()
        np.testing.assert_array_equal(actual.get()[:5], all_rows.get()[6:])
        np.testing.assert_array_equal(actual.get()[5], -1)
        if level == 1:
            np.testing.assert_array_equal(got_blocks.get()[:5], all_blocks.get()[6:])
        print("11-row read tail matches")
        q.put(np.stack([p.get() for p, _ in ranks]))
        w.put(np.stack([p.get() for _, p in ranks]))
    np.testing.assert_array_equal(status.get(), [0])
    if cap in (1025, 1048576) and rows == 6:
        # Counts and entries are biased by one. Spoil complete mail
        # independently of its producer and verify a safe, empty result.
        for field, bad in ((0, 1026), (24, cap + 2)):
            status.put(np.zeros(1, np.uint32))
            run(calls[:3])
            card.wait()
            sent = mail.get()
            assert sent.view(np.uint32)[0] > 1
            sent.view(np.uint32)[field] = bad
            mail.put(sent)
            calls[3]()
            card.wait()
            np.testing.assert_array_equal(status.get(), [18])
            np.testing.assert_array_equal(actual.get()[0], -1)
            mail.put(np.zeros_like(sent))
        print("wrong count and position rejected", cap)
    if narrow:
        # Corrupt only a number. In particular, multiplying 2**29 by
        # eight in 32 bits would wrap it into an apparently valid key.
        scan_rank = op("latent_seek_mixed", **common, status=status, rank=0, capacity=cap,
                       query=ranks[0][0], weights=ranks[0][1], cache=storage, blocks=table,
                       stats=zero(4, dtype=np.uint64), counts=hist[0],
                       **{f"box{j}":v for j,v in enumerate(boxes)})
        for bad in (-1, (cap+7)//8, 1 << 29):
            spoiled = blocks.copy()
            spoiled[0, 0] = bad
            table.put(spoiled)
            for scan in (calls[0], scan_rank):
                status.put(np.zeros(1, np.uint32))
                scan()
                card.wait()
                np.testing.assert_array_equal(status.get(), [13])
        print("both scans refused all three damaged blocks, including wraparound")
    for buf in slots[before:]:
        buf.free()
    del slots[before:]


for r in range(1, 7):
    case(1025, 1, r, 0)
for size, step, tier in [(65536, 2, 0), (131072, 1, 1), (131072, 1, 2), (1048576, 1, 0)]:
    case(size, step, 6, tier)
for buf in slots:
    buf.free()
