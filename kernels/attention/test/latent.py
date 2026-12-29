# SPDX-License-Identifier: Apache-2.0
"""Exercise the C doors with the publisher's inputs and independent old binaries."""
from __future__ import annotations

import ctypes as C
from pathlib import Path
import sys
import numpy as np

from card import Card, Room
from timing import Kind, once, replay

home = Path(sys.argv[1])
card = Card(0)
print(card.name)
attention: Kind
slots: list[Room] = []


def put(x: np.ndarray) -> Room:
    block = Room(card, x)
    slots.append(block)
    return block


def zero(*shape: int, dtype: type = np.float16) -> Room:
    return put(np.zeros(shape, dtype))


def equal(label: str, got: np.ndarray, want: np.ndarray) -> None:
    assert got.shape == want.shape and got.dtype == want.dtype, label
    bad = np.flatnonzero(got.ravel().view(np.uint8) != want.ravel().view(np.uint8))
    assert not len(bad), f"{label} changed {len(bad)} bytes from offset {bad[0]}"
    print(label, got.nbytes, "bytes match")


def pointers(*values: Room | None) -> C.Array:
    return (C.c_void_p * len(values))(*(v.at if v else 0 for v in values))


def old(file: str, name: str, *args: object) -> None:
    entry = getattr(C.CDLL(str(home / "stock" / f"{file}.so")), name)
    def launch() -> None:
        code = entry(*args, card.queue)
        if code:
            raise RuntimeError(f"{name} failed with {code}")
    once(card,"original."+name,launch)
    card.wait()


def check_ask() -> None:
    assert "attention_latent_ask" in attention.forms, "missing latent_ask"
    data = np.load(home / "input.npz")
    args = {k: put(data[k]) for k in ("low", "matrix", "angles", "hidden", "project")}
    query, weights = zero(6, 8, 128), zero(6, 8)
    before, scales = zero(6, 8, 128), zero(6, 8)
    old("ask6", "ask6", pointers(*args.values(), before, scales))
    attention.door("latent_ask", rows=6, **args, query=query, weights=weights)()
    card.wait()
    assert np.any(before.get()) and np.any(scales.get())
    equal("latent_ask queries", query.get(), before.get())
    equal("latent_ask weights", weights.get(), scales.get())


def check_dense() -> None:
    assert "attention_latent_split" in attention.forms, "missing Q8 projection"
    data = np.load(home / "input.npz")
    hidden = put(data["hidden"])
    args = {"hidden": hidden, "norm": put(data["qnorm"])}
    # Decompose the real QA, KV matrices to signed bytes and half scales.
    lanes = np.arange(32).reshape(4,2,4).transpose(1,0,2).ravel()
    products = []
    for name in ("qa", "kv"):
        w = data[name].astype(np.float32).reshape(-1, 40, 4, 32)
        scale = (np.abs(w).max(-1) / 127).astype(np.float16)
        codes = np.rint(w / np.where(scale == 0, 1, scale)[..., None]).clip(-127, 127).astype(np.int8)
        products.append(data["hidden"].astype(np.float32) @ (codes * scale[..., None]).reshape(len(w), -1).astype(np.float32).T)
        args[name] = put(codes.reshape(-1, 32, 40, 4, 2, 16)[:,lanes].transpose(0, 2, 3, 4, 1, 5))
        args[name + "_scale"] = put(np.stack((scale, scale), -1).reshape(-1,32,40,4,2)[:,lanes].transpose(0,2,1,3,4))
    full = np.hstack(products).astype(np.float16)
    boxes = {f"box{r}": put(full.copy()) for r in range(4)}
    low, raw = zero(6, 1280), zero(6, 512)
    for rank in range(4):
        mine = full.copy()
        mine.view(np.uint16)[:, 448*rank:448*(rank+1)] = 0x7f7f
        boxes[f"box{rank}"].put(mine)
        status = zero(1,dtype=np.uint32)
        attention.door("latent_split", status=status, rows=6, rank=rank, **boxes, **args, low=low, raw=raw)()
        card.wait()
        np.testing.assert_array_equal(status.get(), [0])
        assert (boxes[f"box{rank}"].get().view(np.uint16) == 0x7f7f).all()
        q = full[:, :1280].astype(np.float32)
        want = q * data["qnorm"] / np.sqrt(np.mean(q*q, axis=1, keepdims=True) + 1e-20)
        for got, expect in ((low.get(), want), (raw.get(), full[:, 1280:])):
            # The processor sums in FP32. Allow half rounding and cancellation at zero.
            error = np.linalg.norm(got.astype(np.float32)-expect) / np.linalg.norm(expect.astype(np.float32))
            assert error < .002, (rank, error)
    print("Q8 four rank slices match CPU products")
    for kind, door, x, n, k, groups in [(1, "latent_query", low, 8192, 1280, 1),
                                        (2, "latent_groups", put(data["query"]), 1024, 4096, 2),
                                        (3, "latent_back", put(data["hidden"][:, :2048]), 5120, 2048, 1)]:
        params: dict[str, Room] = {}
        for g in range(groups):
            source = data["oa"][:,g*n:(g+1)*n].T if groups == 2 else data["qb" if kind == 1 else "ob"]
            w = source.astype(np.float32).reshape(-1, 32, k//128, 4, 32)
            # DMV13 Q5 planes in the serving order. Each scale pair is (step, offset).
            step = np.maximum(np.ptp(w, axis=-1)/31, np.finfo(np.float16).tiny)
            bias = w.min(-1)
            code = np.rint((w - bias[..., None])/step[..., None]).astype(np.uint32)
            code = code[:,lanes].reshape(-1,32,k//128,4,4,4,2)
            nibble = code.swapaxes(-1,-2).reshape(-1,32,k//128,4,16,2)
            nibble = ((nibble[...,0] & 15) | (nibble[...,1] << 4)).astype(np.uint8)
            code = code.reshape(-1,32,k//128,4,16,2).swapaxes(-1,-2).reshape(-1,32,k//128,4,32)
            high = np.packbits((code >> 4).astype(np.uint8), -1, bitorder="little")
            params[f"codes{g}"] = put(nibble.transpose(0,2,3,1,4))
            params[f"high{g}"] = put(high.transpose(0,2,1,3,4))
            params[f"scale{g}"] = put(np.stack((step, bias), -1).astype(np.float16)[:,lanes].transpose(0,2,1,3,4))
        before, output = zero(6, n*groups), zero(6, n*groups)
        old("lean6", "lean_dense", kind, C.c_void_p(x.at), pointers(*params.values()), C.c_void_p(before.at), None)
        attention.door(door, hidden=x, **params, output=output)()
        card.wait()
        assert np.any(before.get()) and np.isfinite(before.get()).all()
        equal(door, output.get(), before.get())


def check_read() -> None:
    assert "attention_latent_near" in attention.forms, "missing latent_near"
    data = np.load(home / "input.npz")
    for door in ("latent_near", "latent_read"):
        query, raw, norm, sink, angles = (put(data[k]) for k in ("query", "raw", "norm", "sink", "angles"))
        valid = put(np.ones(6, np.uint8))
        pos = put(np.arange(1048576-6, 1048576, dtype=np.int64))
        prior = np.resize(data["raw"], (256, 512))
        ring, before = put(prior), put(prior)
        output, expected = zero(6,16,512), zero(6,16,512)
        args = dict(query=query, raw=raw, norm=norm, ring=ring, positions=pos, valid=valid,
                    sink=sink, angles=angles, output=output)
        if door == "latent_near":
            old("near6", "near6", pointers(query,raw,norm,before,pos,valid,sink,angles,expected,None), 8,256,1,0)
        else:
            chosen = put(np.tile(np.arange(512, dtype=np.int32), (6,1)))
            # Use finite E4M3 scales from the first real compressed rows.
            cache = put(np.resize(np.load(home / "cache.npy"), (512,288)))
            scores = put(np.full((6,16,640), 0xffffffff, np.uint32))
            taken, made = zero(48,dtype=np.uint32), zero(7,512)
            old("quick6", "turn6", pointers(query,raw,norm,before,pos,valid,chosen,cache,sink,angles,scores,taken,made,expected), 512,1,1)
            args.update(chosen=chosen, cache=cache, groups=512, ratio=1, scores=scores, taken=taken, made=made)
        status = zero(1,dtype=np.uint32)
        if door == "latent_near":
            args.update(late=0, sums=None, half=None, pre=None, mix=None)
        launch = attention.door(door, status=status, **args)
        launch()
        card.wait()
        np.testing.assert_array_equal(status.get(), [0])
        assert np.isfinite(expected.get()).all() and np.any(expected.get())
        equal(door, output.get(), expected.get())
        equal(door+" ring", ring.get(), before.get())
        if door == "latent_read":
            assert not taken.get().any() and (scores.get() == 0xffffffff).all()
        broken = pos.get()
        broken[0] = -1
        pos.put(broken)
        launch()
        card.wait()
        np.testing.assert_array_equal(status.get(), [14])


def check_keys() -> None:
    assert "attention_latent_store" in attention.forms, "missing compressed-key store"
    data = np.load(home / "input.npz")
    hidden, turns, pos, norm, knorm, wk = (put(data[k]) for k in
        ("hidden", "turns", "positions", "cnorm", "knorm", "wk"))
    valid = put(np.ones(6, np.uint8))
    for ratio in (1, 2):
        pair, single = (put(data["pair"]), None) if ratio == 2 else (None, put(data["single"]))
        work = zero(26144, dtype=np.uint8)
        partial = zero(2, 512, dtype=np.float32) if pair else None
        start = put(data["positions"][:1]) if pair else None

        def buffers() -> dict[str, Room | None]:
            return dict(candidates=zero(7,2,512,dtype=np.float32) if pair else None,
                        metadata=zero(3,dtype=np.int64) if pair else None,
                        index=zero(16,68,dtype=np.uint8), cache=zero(16,288,dtype=np.uint8),
                        compact=zero(6,512), turned=zero(6,128))

        orig, values = buffers(), buffers()
        multiply = pointers(hidden, pair, single, work)

        class Store(C.Structure):
            _fields_ = [("buffers", C.c_void_p * 16), ("ring", C.c_int), ("ratio", C.c_int)]

        store = Store(pointers(work,pos,valid,turns,norm,knorm,wk,partial,orig["candidates"],
                               orig["metadata"],start,orig["index"],orig["cache"],None,
                               orig["compact"],orig["turned"]),16,ratio)
        old("keys6","original_keys",C.byref(multiply),C.byref(store))
        work.put(np.zeros(work.shape,np.uint8))
        attention.door("latent_pair" if pair else "latent_single", rows=6, hidden=hidden,
                       matrix=pair or single, state=work)()
        status = zero(1,dtype=np.uint32)
        attention.door("latent_store", status=status, rows=6, ratio=ratio, groups=16, state=work, positions=pos, valid=valid,
                       angles=turns, norm=norm, key_norm=knorm, wk=wk, partial=partial,
                       start=start, **values)()
        card.wait()
        np.testing.assert_array_equal(status.get(), [0])
        for name, want in orig.items():
            if want:
                equal("compressed-key "+name, values[name].get(), want.get())
        cache = orig["cache"].get()
        assert np.flatnonzero(cache.any(axis=1)).tolist() == ([1,2,3] if pair else list(range(3,9)))
        if not pair:
            np.save(home / "cache.npy", cache[3:9])
            np.save(home / "keys.npy", orig["index"].get()[3:9])


def check_index() -> None:
    assert "attention_latent_seek" in attention.forms, "missing latent_seek"
    raw = np.load(home / "keys.npy")
    code = np.stack((raw[:,:64] & 15, raw[:,:64] >> 4), -1).reshape(-1,128)
    key = np.take(np.array([0,.5,1,1.5,2,3,4,6], np.float32), code & 7)
    key *= np.where(code & 8, -1., 1.) * np.exp2(raw[:,64:].astype(np.float32)-127).repeat(32, axis=1)
    # Four real eight-head slices, run one phase at a time on a single card.
    # Repeated keys force ties across both rank and histogram boundaries.
    ranks = rank_queries(6)
    score = np.zeros((6,len(key)), np.float32)
    for q,w in ranks:
        queries, weight = q.get(), w.get()
        dot = (queries.astype(np.float32) @ key.T).astype(np.float16)
        score += (np.maximum(dot, 0) * weight[:,:,None]).sum(axis=1,dtype=np.float32).astype(np.float16)
    score = score.astype(np.float16)
    assert np.ptp(score.astype(np.float32),axis=1).max() > 0
    valid = put(np.ones(6, np.uint8))
    for groups, ratio in [(6,1), (515,1), (4097,1), (75003,2), (100000,1), (150006,1), (262144,2), (500000,1), (1048576,1)]:
        pitch = (groups+511)//512*512
        keys = put(np.resize(raw,(groups,68)))
        pos = np.arange(groups*ratio-6,groups*ratio,dtype=np.int64)
        status = zero(1,dtype=np.uint32)
        shape = dict(groups=groups, ratio=ratio, positions=put(pos), valid=valid)
        boxes = {f"box{i}": put(np.full((6,pitch),65535,np.uint16)) for i in range(4)}
        sums = [zero(6,pitch//4) for _ in ranks]
        hist = [zero(12294,dtype=np.int32) for _ in ranks]
        mail = {f"mail{i}": zero(196704,dtype=np.uint8) for i in range(4)}
        for i,(query, weights) in enumerate(ranks):
            attention.door("latent_seek", **shape, rank=i, **boxes, query=query, weights=weights,
                           index=keys, stats=zero(4,dtype=np.uint64), counts=hist[i])()
        for i in range(4):
            attention.door("latent_own", status=status, **shape, rank=i, inbox=boxes[f"box{i}"], counts=hist[i], sums=sums[i])()
        for i in range(4):
            attention.door("latent_send", **shape, rank=i, told=False, **mail, counts=hist[i], sums=sums[i])()
        want = np.full((6,512), -1, np.int32)
        for row,n in enumerate((pos+1)//ratio):
            order = np.argsort(-np.resize(score[row], int(n)).astype(np.float32), kind="stable")
            want[row,:min(n,512)] = np.sort(order[:512])
        if groups in (515,4097):
            damaged = mail["mail0"].get()
            flags = damaged.view(np.uint32)[:24].reshape(4,6)
            rejected = want.copy()
            if groups == 515:
                # Losing one of 513 still leaves 512, but the missing
                # place might be the best. Losing three of 514 leaves 511.
                np.testing.assert_array_equal(flags[:,3], [130,129,129,129])
                flags[0,3] -= 1
                flags[1,4] -= 3
                rejected[3:5] = -1
            else:
                # At 4097 only rank zero has more than 1024 places.
                # It must send at least 512. Rank three must send all 1024.
                flags[0,5] = 512
                flags[3,4] -= 1
                rejected[4:6] = -1
            for name,limit in (("latent_best",groups), ("latent_wide",524801)):
                fault = zero(1,dtype=np.uint32)
                result = put(want)
                attention.door(name, status=fault, groups=limit, ratio=ratio, positions=shape["positions"],
                               valid=valid, mail=put(damaged), chosen=result)()
                card.wait()
                np.testing.assert_array_equal(fault.get(), [18], err_msg=name)
                equal(f"{name} short count at {groups}",result.get(),rejected)
        for i in range(4):
            chosen = zero(6,512,dtype=np.int32)
            door = "latent_best" if groups <= 524800 else "latent_wide"
            attention.door(door, status=status, **shape, mail=mail[f"mail{i}"], chosen=chosen)()
            card.wait()
            np.testing.assert_array_equal(status.get(), [0])
            equal(f"top 512 of {groups} rank {i}",chosen.get(),want)
            assert not mail[f"mail{i}"].get().any()
            assert (boxes[f"box{i}"].get() == 65535).all()


def ptr(x: Room) -> C.c_void_p:
    return C.c_void_p(x.at)


def check_prompt() -> None:
    assert "attention_latent_window" in attention.forms, "missing prompt window"
    data = np.load(home / "input.npz")
    for rows in (1, 16, 128, 220, 256, 4092):
        n = max(16, rows)
        angles = put(np.resize(data["angles"], (n,64)))
        for name, source, weight in (("norm128", "raw", "knorm"), ("norm512", "raw", "norm"),
                                      ("norm1280", "low", "qnorm"), ("window", "raw", "norm")):
            width = len(data[weight])
            x = put(np.resize(data[source], (n,width)))
            scale = put(data[weight])
            got, before = zero(rows,width), zero(n,width)
            extra = {"angles": angles} if name == "window" else {}
            old("norm", "v41pf25_norm", ptr(x), ptr(scale), ptr(angles) if extra else None, ptr(before), width, n)
            attention.door("latent_"+name, rows=rows, input=x, weight=scale, output=got, **extra)()
            card.wait()
            equal(f"{name} {rows}", got.get(), before.get()[:rows])


def check_few() -> None:
    assert "attention_latent_few" in attention.forms, "missing FEW_ROWS"
    data = np.load(home / "input.npz")

    class Few(C.Structure):
        _fields_ = [(s,C.c_void_p) for s in ("x","w","out")] + [(s,C.c_int64) for s in ("ldx","ldw","ldo")] + [
            (s,C.c_int) for s in ("rows","k","n","groups")]

    for rows, form, groups in ((1,0,1),(16,2,1),(128,0,1),(220,1,1),(256,2,2),(4092,0,1)):
        k, n = (4096,1024) if groups == 2 else (5120,1792)
        x = put(np.resize(data["query" if groups == 2 else "hidden"], (rows,k*groups)))
        w = put(data["oa"] if groups == 2 else np.concatenate((data["qa"], data["kv"])).T.copy())
        before, output = zero(rows,n*groups), zero(rows,n*groups)
        arg = Few(x.at,w.at,before.at,k*groups,n*groups,n*groups,rows,k,n,groups)
        old("few","few_multiply",C.byref(arg),form)
        attention.door("latent_few", rows=rows, inner=k, columns=n, groups=groups, tile=form,
                       input=x, matrix=w, output=output)()
        card.wait()
        assert np.any(before.get()) and np.isfinite(before.get()).all()
        equal(f"FEW_ROWS {rows} form {form}",output.get(),before.get())


def check_pass() -> None:
    assert "attention_latent_scores" in attention.forms, "missing ATTN_LANE"
    data = np.load(home / "input.npz")
    for rows in (1, 16, 128, 220, 256, 4092):
        query = put(np.resize(data["query"],(rows,16,512)))
        angles = put(np.resize(data["angles"],(rows,64)))
        cache = put(np.resize(np.load(home / "cache.npy"), (512,288)))
        positions = np.arange(1048576-rows, 1048576, dtype=np.int64)
        pos, valid = put(positions), put(np.ones(rows, np.uint8))
        chosen = put(np.tile(np.arange(512, dtype=np.int32), (rows,1)))
        sink = put(data["sink"])
        prior = np.resize(data["raw"], (256,512))
        ring = put(prior)
        current = np.resize(data["raw"], (rows,512))
        window = put(current)
        scratch, scores = zero(rows,16,640,dtype=np.float32), zero(rows,16,640,dtype=np.float32)
        before, output = zero(rows,16,512), zero(rows,16,512)
        old("attn","v41pf25_attend", *map(ptr,(query,angles,ring,window,cache,pos,valid,chosen,sink,scratch,before)),
            rows,rows,512,2,rows)
        args = dict(rows=rows, angles=angles, ring=ring, window=window, cache=cache, positions=pos,
                    valid=valid, chosen=chosen, groups=512, ratio=2, scores=scores)
        attention.door("latent_scores", query=query, **args)()
        attention.door("latent_values", sink=sink, output=output, **args)()
        attention.door("latent_publish", rows=rows, positions=pos, window=window, ring=ring)()
        card.wait()
        assert np.isfinite(before.get()).all() and np.any(before.get())
        prior[positions[-256:] % 256] = current[-256:]
        equal(f"scores {rows}", scores.get(), scratch.get())
        equal(f"attention {rows}", output.get(), before.get())
        equal(f"publish {rows}", ring.get(), prior)


def check_pick() -> None:
    assert "attention_latent_high" in attention.forms, "missing INDEX_SELECT"
    data = np.load(home / "input.npz")
    for rows, groups in ((1,1),(16,515),(128,100000),(32,500000),(48,1048576),(4092,520)):
        stride = (groups+63)//64*64
        portion = np.resize(data["raw"].reshape(-1),stride)
        scores = put(np.tile(portion,(rows,1)))
        pos = np.minimum(groups, np.arange(groups-rows,groups).clip(0)+1).astype(np.int64)
        pos[-1] = groups
        mask = np.ones(rows, np.uint8)
        if rows > 1:
            mask[0] = 0
            pos[1] = min(groups, 509)
        chosen = zero(rows,512,dtype=np.int32)
        state = zero(rows,516+132*((groups+16383)//16384),dtype=np.int32)
        args = dict(rows=rows,groups=groups,stride=stride,positions=put(pos-1),valid=put(mask),
                    ratio=1,scores=scores,state=state,chosen=chosen)
        attention.door("latent_clear",rows=rows,groups=groups,state=state,chosen=chosen)()
        for phase in ("high","low","counts","pick"):
            attention.door("latent_"+phase,**args)()
        card.wait()
        want = np.full((rows,512),-1,np.int32)
        order = np.argsort(-portion[:groups].astype(np.float32),kind="stable")
        for i,n in enumerate(pos*mask):
            want[i,:min(512,n)] = np.sort(order[order < n][:512])
        equal(f"prompt top {rows} x {groups}",chosen.get(),want)


def rank_queries(rows: int) -> list[tuple[Room,Room]]:
    data = np.load(home / "input.npz")
    queries = []
    for matrix,project in zip(data["index_query"], data["index_project"], strict=True):
        q,w = zero(6,8,128), zero(6,8)
        old("ask6", "ask6", pointers(put(data["low"]),put(matrix),put(data["angles"]),
                                      put(data["hidden"]),put(project),q,w))
        queries.append((put(np.resize(q.get(),(rows,8,128))), put(np.resize(w.get(),(rows,8)))))
    return queries


# Explicit sum order 0+1+2+3 in each piece. On the machine use the order
# learned by the exchange, which depends on GPU placement.
ORDERS = (0x0e0e0e0e,)*12


def check_place() -> None:
    assert "attention_latent_place" in attention.forms, "missing INDEX_PLACE"
    for rows,groups in ((1,512),(16,65536),(128,150006),(32,500000)):
        stride, part = (groups+63)//64*64, (rows+31)//32*8
        status = zero(1,dtype=np.uint32)
        packed = []
        for query,weights in rank_queries(rows):
            out, original = zero(rows,560,dtype=np.uint8),zero(rows,560,dtype=np.uint8)
            old("place","v41place_ask",ptr(original),ptr(query),ptr(weights),rows,ptr(status))
            attention.door("latent_pack",rows=rows,query=query,weights=weights,packed=out,status=status)()
            card.wait()
            assert status.get()[0] == 0
            equal("packed questions",out.get(),original.get())
            packed.append(original.get())
        table = put(np.stack(packed))
        keys = put(np.resize(np.load(home / "keys.npy"),(groups,68)))
        expected = [zero(part,stride) for _ in range(4)]
        sums = {f"table{i}": zero(part,stride) for i in range(4)}
        for rank in range(4):
            old("place","v41place_score",ptr(table),ptr(keys),pointers(*expected),C.c_int64(part*stride*2),
                rank,rows,groups,groups-1,stride,0,rows,part,32,C.c_int64(8<<20),(C.c_uint32*12)(*ORDERS))
            attention.door("latent_place", rows=rows,groups=groups,live=groups-1,rank=rank,first=0,count=rows,
                           part=part,tile=32,orders=ORDERS,asked=table,index=keys,**sums)()
        card.wait()
        assert expected[0].get().any()
        for i,e in enumerate(expected):
            equal(f"place rank {i} {rows} x {groups}",sums[f"table{i}"].get(),e.get())


def check_push() -> None:
    assert "attention_latent_push" in attention.forms, "missing INDEX_PUSH"
    raw = np.load(home / "keys.npy")
    code = np.stack((raw[:,:64] & 15, raw[:,:64] >> 4), -1).reshape(-1,128)
    key = np.take(np.array([0,.5,1,1.5,2,3,4,6], np.float32), code & 7)
    key *= np.where(code & 8, -1., 1.) * np.exp2(raw[:,64:].astype(np.float32)-127).repeat(32, axis=1)
    length = (17<<20)*4 + 128*128*16
    original = [zero(length,dtype=np.uint8) for _ in range(4)]
    boxes = {f"box{i}": zero(length,dtype=np.uint8) for i in range(4)}
    for call, (rows,groups) in enumerate(((128,65472),(32,251130),(32,524288)),1):
        large = groups >= 131072
        keys = put(np.resize(key.astype(np.float16),(groups,128)))
        status = zero(1,dtype=np.uint32)
        shape = dict(rows=rows,groups=groups,call=call)
        for rank,(q,w) in enumerate(rank_queries(rows)):
            args = (pointers(*original),rank,call,ptr(q),ptr(w),ptr(keys),rows,groups,groups-1)
            if large:
                old("long","v41pf23_long_push",*args)
            else:
                old("long","v41pf23_push",*args,1)
            attention.door("latent_push", **shape,rank=rank,live=groups-1,query=q,weights=w,keys=keys,**boxes)()
        for rank in range(4):
            out, expected = zero(rows//4,groups),zero(rows//4,groups)
            args = (ptr(original[rank]),rank,call,ptr(expected),rows,groups,32)
            final = (C.c_int64(1<<30),ptr(status))
            if large:
                old("long","v41pf23_long_take",*args,(C.c_uint32*12)(*ORDERS),C.c_int64(8<<20),*final)
            else:
                old("long","v41pf23_take",*args,*final)
            attention.door("latent_long" if large else "latent_take", **shape, rank=rank,tile=32,
                           limit=1<<30,inbox=boxes[f"box{rank}"],scores=out,status=status,
                           **({"orders":ORDERS} if large else {}))()
            card.wait()
            assert not status.get()[0] and expected.get().any()
            equal(f"take rank {rank} {rows} x {groups}",out.get(),expected.get())


def check_cut() -> None:
    assert "attention_latent_cut" in attention.forms, "missing grouped FP16 product"
    data = np.load(home / "input.npz")

    class Call(C.Structure):
        _fields_ = [(s,C.c_void_p) for s in ("x","w","out")] + [
            (s,C.c_int64) for s in ("ldx","ldw","ldo","m","n","k","groups")]

    for rows,tile in ((1,0),(128,1),(256,2),(4092,3)):
        x = put(np.resize(data["query"],(rows,8192)))
        w = put(data["oa"])
        before,output = zero(rows,2048),zero(rows,2048)
        call = Call(x.at,w.at,before.at,8192,2048,2048,rows,1024,4096,2)
        old("cut","cut_launch",C.byref(call),tile)
        attention.door("latent_cut",rows=rows,tile=tile,groups=2,inner=4096,columns=1024,input=x,matrix=w,output=output)()
        card.wait()
        assert before.get().any() and np.isfinite(before.get()).all()
        equal(f"native product {rows} tile {tile}",output.get(),before.get())


def check_batch() -> None:
    data = np.load(home / "input.npz")
    ranks = rank_queries(6)
    for rows in (1, 16, 129, 256, 4092):
        def repeat(k: str) -> Room:
            return put(np.resize(data[k], (rows, data[k].shape[1])))

        query,weights = zero(rows,8,128),zero(rows,8)
        hidden,angles = repeat("hidden"),repeat("angles")
        attention.door("latent_ask",rows=rows,hidden=hidden,angles=angles,low=repeat("low"),matrix=put(data["matrix"]),
                       project=put(data["project"]),query=query,weights=weights)()
        card.wait()
        for got,old_row in zip((query,weights),ranks[0],strict=True):
            equal(f"index questions {rows}",got.get(),np.resize(old_row.get(),got.shape))
        for ratio in (1,2):
            pair = ratio == 2
            matrix = put(data["pair" if pair else "single"])
            norm,knorm,wk = (put(data[k]) for k in ("cnorm","knorm","wk"))
            partial = zero(2,512,dtype=np.float32) if pair else None
            start = zero(1,dtype=np.int64) if pair else None
            before = zero(26144,dtype=np.uint8)
            old_index,old_cache = zero(16,68,dtype=np.uint8),zero(16,288,dtype=np.uint8)
            candidates = zero(7,2,512,dtype=np.float32) if pair else None
            meta = zero(3,dtype=np.int64) if pair else None

            class Store(C.Structure):
                _fields_ = [("buffers",C.c_void_p*16),("ring",C.c_int),("ratio",C.c_int)]

            mult = pointers(put(data["hidden"]),matrix if pair else None,None if pair else matrix,before)
            store = Store(pointers(before,put(np.arange(6,dtype=np.int64)),put(np.ones(6,np.uint8)),put(data["turns"]),
                                   norm,knorm,wk,partial,candidates,meta,start,old_index,old_cache,None,
                                   zero(6,512),zero(6,128)),16,ratio)
            old("keys6","original_keys",C.byref(mult),C.byref(store))
            state = zero((rows+5)//6,26144,dtype=np.uint8)
            groups = (rows+ratio-1)//ratio
            index,cache = zero(groups,68,dtype=np.uint8),zero(groups,288,dtype=np.uint8)
            pending = zero(rows+1,2,512,dtype=np.float32) if pair else None
            attention.door("latent_pair" if pair else "latent_single",rows=rows,hidden=hidden,matrix=matrix,state=state)()
            status = zero(1,dtype=np.uint32)
            attention.door("latent_store",status=status,rows=rows,ratio=ratio,groups=groups,state=state,
                           positions=put(np.arange(rows,dtype=np.int64)),valid=put(np.ones(rows,np.uint8)),
                           angles=put(np.vstack((angles.get(),data["turns"][-1]))),norm=norm,key_norm=knorm,wk=wk,
                           partial=partial,start=start,metadata=zero(3,dtype=np.int64) if pair else None,candidates=pending,
                           index=index,cache=cache,compact=zero(rows,512),turned=zero(rows,128))()
            card.wait()
            np.testing.assert_array_equal(status.get(), [0])
            for got,prior in ((index,old_index),(cache,old_cache)):
                want = np.resize(prior.get()[:6//ratio],got.shape)
                want[rows//ratio:] = 0
                equal(f"compress {ratio} x {rows}",got.get(),want)
            if pair:
                equal("rollback",pending.get()[1:],np.resize(candidates.get()[1:],(rows,2,512)))


def check_blocks() -> None:
    assert "attention_latent_blocks" in attention.forms, "missing layer 20 shortlist"
    data = np.load(home / "input.npz")
    for groups in (1,515,16389,100000,150006,500000,1048576):
        rows = 6
        live = np.maximum(1,np.arange(groups-5,groups+1,dtype=np.int64))
        mask = np.ones(rows,dtype=np.uint8)
        mask[0] = 0
        prior = np.resize(data["raw"],(rows,groups))
        later = np.resize(data["query"],(rows,groups))
        blocks = zero(rows,2048,dtype=np.int32)
        chosen = zero(rows,512,dtype=np.int32)
        shape = dict(rows=rows,groups=groups,stride=groups,positions=put(live-1),valid=put(mask),blocks=blocks)
        attention.door("latent_blocks",**shape,scores=put(prior),peaks=zero(rows,(groups+7)//8,dtype=np.uint16))()
        status = zero(4,dtype=np.uint32)
        scores = put(later)
        attention.door("latent_refine",**shape,scores=scores,chosen=chosen,status=status)()
        card.wait()
        expected = np.full((rows,2048),-1,np.int32)
        want = np.full((rows,512),-1,np.int32)
        for i,n in enumerate(live*mask):
            if not n:
                continue
            peak = np.pad(prior[i,:n].astype(np.float32),(0,-n%8),constant_values=-np.inf).reshape(-1,8).max(1)
            peak[-1] = np.inf
            keep = np.sort(np.argsort(-peak,kind="stable")[:2048])
            expected[i,:len(keep)] = keep
            ids = (keep[:,None]*8+np.arange(8)).ravel()
            ids = ids[ids<n]
            order = np.argsort(-later[i,ids].astype(np.float32),kind="stable")[:512]
            want[i,:len(order)] = np.sort(ids[order])
        equal(f"layer 20 blocks {groups}",blocks.get(),expected)
        equal(f"restricted picks {groups}",chosen.get(),want)
        assert not status.get().any()
        if groups == 515:
            for bad in (-1, 65, 1 << 29):
                expected[5,0] = bad
                shape["blocks"] = put(expected)
                fault = zero(4,dtype=np.uint32)
                attention.door("latent_refine",**shape,scores=scores,chosen=chosen,status=fault)()
                card.wait()
                assert fault.get()[0] == 12
                assert np.all((chosen.get()[5] >= 0) & (chosen.get()[5] < groups))


def check_published() -> None:
    assert "attention_latent_window32" in attention.forms, "missing published window scale"
    data = np.load(home / "input.npz")

    def fp8(x: np.ndarray, width: int = 32) -> np.ndarray:
        # E4M3 at a shared power of two. Its subnormal step is 2**-9.
        groups = x.astype(np.float32).reshape(-1,width)
        peak = np.maximum(abs(groups).max(1,keepdims=True),1e-4)
        unit = np.exp2(np.ceil(np.log2(peak/448)))
        exponent = np.frexp(abs(groups)/unit)[1].astype(np.float32)-1
        delta = unit*np.exp2(np.maximum(exponent,-6)-3)
        return (np.rint(groups/delta)*delta).reshape(x.shape).astype(np.float16)

    for name in ("hidden","query"):
        x = data[name].reshape(6,-1)
        out = zero(*x.shape)
        attention.door("latent_fp8",rows=len(x),columns=x.shape[1],input=put(x),output=out)()
        card.wait()
        equal("published input "+name,out.get(),fp8(x))
    x = data["raw"]
    angles = data["angles"]
    y = x.astype(np.float32)
    y = (y/np.sqrt(np.mean(y*y,1,keepdims=True)+1e-20)*data["norm"]).astype(np.float16).astype(np.float32)
    start = y[:,-64::2].copy()
    end = y[:,-63::2].copy()
    c, s = np.split(angles,2,1)
    y[:,-64::2], y[:,-63::2] = start*c-end*s, start*s+end*c
    window = zero(6,512)
    attention.door("latent_window32",rows=len(x),input=put(x),weight=put(data["norm"]),
                   angles=put(angles),output=window)()
    card.wait()
    equal("published windows",window.get(),fp8(y.astype(np.float16)))
    # At position zero only the first key and the sink affect each answer.
    theta = np.zeros((1,32),np.float32)
    pos = put(np.array([0],np.int64))
    sincos = put(np.hstack((np.cos(theta),np.sin(theta))))
    scores, output = zero(1,16,640,dtype=np.float32),zero(1,16,512)
    key = x[:1]
    args = dict(rows=1,angles=sincos,ring=zero(256,512),window=put(key),
                cache=zero(1,288,dtype=np.uint8),positions=pos,valid=put(np.ones(1,np.uint8)),
                chosen=put(np.full((1,512),-1,np.int32)),groups=1,ratio=2,scores=scores)
    query = data["query"][:1].reshape(1,16,512)
    attention.door("latent_scores",query=put(query),**args)()
    attention.door("latent_values32",sink=put(data["sink"]),output=output,**args)()
    card.wait()
    score = np.sum(query.astype(np.float32)*key,axis=2) / np.float32(np.sqrt(512))
    weight = (1 / (1 + np.exp(data["sink"]-score))).astype(np.float16)
    value = weight[:,:,None] * key
    assert (fp8(value) != fp8(value,128)).any()
    equal("published answers",output.get(),fp8(value))


def run(check: str) -> None:
    checks[check]()
    for block in slots:
        block.get()
        block.free()
    slots.clear()


checks = {"published": check_published, "blocks": check_blocks, "batch": check_batch, "cut": check_cut, "push": check_push, "place": check_place, "pick": check_pick, "pass": check_pass, "few": check_few, "prompt": check_prompt, "index": check_index, "keys": check_keys, "read": check_read, "dense": check_dense, "ask": check_ask}
if __name__ == "__main__":
    attention = Kind(card, home, "attention")
    for name in sys.argv[2:]:
        replay(name, lambda: run(name))
