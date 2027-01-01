# SPDX-License-Identifier: Apache-2.0
"""Run under group_handoff, with HONEYPOT_EXPERT_ROUTES.
Verify the packed ticket and each reply slice against four direct products.
"""
import ctypes as C
import os
from pathlib import Path
import sys

import numpy as np

from mapped import Card, Host, Kind, QUARTER, Room, equal, records
from prefetch import keep_for_card


def history(picks):
    scores = np.zeros(384, np.uint32)
    for row in picks:
        scores -= (3 * scores + 1023) >> 10
        scores[row] += 65536
    return scores


def main():
    data = Path(os.environ["HONEYPOT_EXPERT_CAPTURES"])
    panels = Path(os.environ["HONEYPOT_EXPERT_PANELS"])
    routes = Path(os.environ["HONEYPOT_EXPERT_ROUTES"])
    nrows = int((routes / "routes.docs").read_text().split()[0])
    picks = np.memmap(routes / "routes.ids", "<u2", "r", shape=(40, nrows, 6))
    priority = np.fromfile(Path(__file__).resolve().parents[1] / "src/priority.bin", "<u2").reshape(40, 384)
    with np.load(data / "layer15.npz") as capture:
        states, weights = capture["hidden"], capture["weights"]
    card = Card(0)
    doors = Kind(card, Path(os.environ["HONEYPOT_EXPERT_LIBRARY"]), "experts")
    msg = np.memmap(sys.argv[1], dtype=np.uint32, mode="r+")
    assert msg.nbytes == 84 << 20 and np.all(msg[20:24])
    host = C.c_void_p(msg.ctypes.data)
    card("cuMemHostRegister_v2", host, C.c_size_t(msg.nbytes), 3)
    device = C.c_uint64()
    card("cuMemHostGetDevicePointer_v2", C.byref(device), host, 0)
    panel = Host(card, panels / "layer15.0")
    print(card.name, "processor us", msg[20:24], flush=True)
    status = Room(card, np.zeros(1, np.uint32))
    prior = Room(card, priority[:20])

    def check():
        card.wait()
        assert not status.get()[0]

    def case(n, link, start, full, *, single_bank=False):
        rooms = []

        def put(a):
            rooms.append(Room(card, a))
            return rooms[-1]

        def zeros(*shape, dtype=np.float16):
            return put(np.zeros(shape, dtype))

        def directory(layer):
            table = np.full(384, -1, np.int32)
            table[priority[layer] < 284] = np.arange(284)
            return table

        def cold(layer):
            missing = np.flatnonzero(directory(layer) < 0)
            heat = history(picks[layer, start:start+512])
            return missing[np.lexsort((-priority[layer, missing].astype(int), heat[missing]))], heat

        prev, before = cold(14)
        current, heat = cold(15)
        ids = picks[15, start+512:start+512+n].astype(np.int32)
        earlier = picks[14, start+512:start+512+n].astype(np.int32)
        x = states[np.arange(n) % len(states)]
        w = weights[np.arange(n) % len(weights)]
        selected = zeros(770, dtype=np.uint32)
        tables = zeros(2, 2312, dtype=np.int32)
        scores = put(heat)
        places = put(directory(15))
        common = dict(status=status, rows=n, processor=device.value + 80, priority=prior,
                      links=put(np.full(4, link, np.uint32)), selected=selected)
        doors.door("split_sweep", layer=14, ids=put(earlier), places=put(directory(14)),
                   history=put(before), active=tables, future_places=places,
                   future_history=scores, **common)()
        check()
        counts = np.bincount(earlier.ravel(), minlength=384)[prev]
        cost = np.interp(counts, [1, 4, 16, 64], msg[20:24], left=0, right=link)
        work = n * 114 + np.cumsum(np.r_[0, np.rint(cost * 48)])
        cut = min(range(101), key=lambda j: max(work[j], (100-j) * 48 * link))
        withheld = current[:cut]
        equal("next bank", np.flatnonzero(selected.get()[386:]), np.sort(withheld))
        # A completed bank has every other missing quarter. An omitted
        # expert with unexpectedly high demand must still be fetched.
        staged = np.sort(current[cut:])
        table = tables.get()
        table[1, 0] = 16
        table[1, 1:385] = -1
        table[1, 1+staged] = np.arange(len(staged))
        tables.put(table)
        choices = put(ids)
        active_table = tables.at + 2312*4
        doors.door("split_sweep", layer=15, ids=choices, places=places, history=scores,
                   active=active_table, future_places=None, future_history=None, **common)()
        check()
        counts = np.bincount(ids.ravel(), minlength=384)
        mask = np.isin(np.arange(384), withheld) & (counts > 0) & (counts <= 64)
        assert 0 < counts[mask].sum() <= 4092
        equal("current choices", selected.get()[:384], mask.astype(np.uint32))
        if full:
            pool = zeros(100, QUARTER, dtype=np.uint8)
            arrivals = zeros(770, dtype=np.int32)
            bank = dict(status=status, layer=15, rows=n, ids=choices, slots=284, places=places,
                        history=scores, width=100, table=active_table)

            def bring():
                doors.door("bank_bring", status=status, half=2, behind=0, source=panel.fields["up"],
                           width=100, arrivals=arrivals, pool=pool)()

        if single_bank:
            # As served, the first choice precedes any routing. The
            # last one sees all but the last piece's expert IDs.
            table = zeros(2312, dtype=np.int32)
            bank["table"] = table
            first = routed = 0
            for piece, size in enumerate(cuts(n)):
                doors.door("bank_choose", piece=piece, first=first, routed=routed,
                           quota=(24 * size + 4091) // 4092, arrivals=arrivals, **bank)()
                bring()
                first, routed = routed, routed + size
            check()
            locations = table.get()
            assert locations[0] == 16 and routed == n
            pending = (locations[1:385] < 0) & (directory(15) < 0) & (counts > 0)
            eligible = np.flatnonzero(pending & (counts <= 64))
            jobs = eligible[np.argsort(counts[eligible], kind="stable")]
            prices = np.interp(counts[jobs], [1, 4, 16, 64], msg[20:24])
            work = np.cumsum(np.r_[0, np.rint(48 * prices)])
            left = np.count_nonzero(pending) - np.arange(len(jobs) + 1)
            best = np.argmin(np.maximum(work, left * 48 * link))
            mask = np.isin(np.arange(384), jobs[:best])
            assert 0 < counts[mask].sum() <= 4092
            doors.door("split_sweep", layer=15, ids=choices, places=places, history=scores,
                       active=table, future_places=None, future_history=None, **(common | {"priority": None}))()
            check()
            equal("after the last routing", selected.get()[:384], mask.astype(np.uint32))
            assert not selected.get()[384:].any()
        active = np.any(mask[ids], axis=1)
        at = np.where(active, active.cumsum()-1, -1).astype(np.int32)
        offsets = zeros(n, dtype=np.int32)
        hidden, gains = put(x), put(w)
        ticket = int(msg[0]) + 1
        doors.door("sweep_send", status=status, layer=15, rows=n, hidden=hidden,
                   ids=choices, gains=gains, mail=device.value, selected=selected, offsets=offsets)()
        if full:
            cache = put(records(panel, np.flatnonzero(directory(15) >= 0)))
            if not single_bank:
                # The forecast filled a plane at a time before the first routing.
                first = 0
                base = pool.at
                for a in panel.views.values():
                    pool._up(base, a[staged])
                    base += a.shape[1] * 100
            plan, order = zeros(5760, 4, dtype=np.uint32), zeros(n, 6, dtype=np.uint32)
            tiles = dict(status=status, rows=n, plan=plan, order=order, mid=zeros(n * 6, 576),
                         slots=284, cache=cache, width=100, pool=pool)
            keep = dict(status=status, rows=n, ids=choices, slots=284, places=places, cache=cache,
                        history=scores, width=100, table=bank["table"], pool=pool, selected=selected)
            doors.door("bank_rest", first=first, arrivals=arrivals, selected=selected, plan=plan, order=order, **bank)()
            doors.door("bank_gate", late=0, hidden=hidden, **tiles)()
            bring()
            doors.door("bank_gate", late=1, hidden=hidden, **tiles)()
            doors.door("bank_keep", half=0, **keep)()
            doors.door("bank_down", hidden=hidden, ids=choices, gains=gains, band=zeros(n * 6, 256),
                       selected=selected, **tiles)()
            doors.door("bank_keep", half=1, **keep)()
        shared = put(x)
        end = 0
        for length in cuts(n):
            doors.door("sweep_sum", status=status, rows=length, selected=selected, offsets=offsets.at + end*4,
                       mail=device.value, sum=shared.at + end*10240)()
            end += length
        check()
        assert end == n and msg[0] == msg[16] == ticket and msg[2] == active.sum()
        equal("packed order", offsets.get(), at)
        take = int(active.sum())
        packet = msg[32:32+take*12].reshape(take, 6, 2)
        used = mask[ids[active]]
        equal("picks", packet[:, :, 0].copy().view(np.int32), np.where(used, ids[active], -1))
        equal("gains", packet[:, :, 1].view(np.float32)[used], w[active][used])
        inputs = 32 + 4092 * 12
        outputs = inputs + 4092 * 2560
        equal("states", msg[inputs:inputs+take*2560].view(np.float16).reshape(take, 5120), x[active])
        answer = msg[outputs:outputs+take*2560].view(np.float16).reshape(take, 5120).copy()
        added = x.copy()
        added[active] += answer
        equal("one add per active row", shared.get(), added)
        if full:
            direct = np.empty_like(x)
            blocked = put(np.where(mask[ids], np.float32(0), w))
            empty = zeros(4092, 5120)
            joined = zeros(4092, 5120)
            source = put(x)
            product = zeros(4092*6, 5120)
            begin = 0
            for length in cuts(n):
                doors.door("flash_read", status=status, rows=length, hidden=source.at + begin*10240,
                           ids=choices.at + begin*24, gate=panel.resident["up"], gate_scale=panel.resident["up_scale"],
                           down=panel.resident["down"], down_scale=panel.resident["down_scale"],
                           plan=zeros(1153, 4, dtype=np.uint32), order=zeros(length, 6, dtype=np.uint16),
                           mid=zeros(length*6, 576), output=product)()
                doors.door("flash_join", rows=length, routes=product, gains=blocked.at+begin*24,
                           shared=empty, output=joined, ids=None, places=None)()
                check()
                direct[begin:begin+length] = joined.get()[:length]
                begin += length
            got = hidden.get()
            # Adding an empty shared expert turns negative zero positive.
            equal("remaining products", got + np.float16(0), direct)
            final = history(picks[15, start:start+512+n])
            equal("all visits", scores.get(), final)
            equal("promotions", places.get(), keep_for_card(ids, directory(15), final, mask))
            print("exact", got.size, "halves and 384 keeper entries", flush=True)
        print(n, link, "withheld", cut, "over 64", sum(counts[withheld] > 64),
              "selected", mask.sum(), "packed", take, "ticket", ticket, flush=True)
        for room in rooms:
            room.free()
        return x[active], ids[active], w[active] * used, answer

    def cuts(n):
        head = n - 512 - n % 4
        while n > 4092:
            length = min(head, 4092)
            yield length
            n -= length
            head -= length
        yield n

    tests = [case(n, link, 16000*i, n in (5066, 8192) and link == 709)
             for i, n in enumerate((5066, 8000, 8192, 12276)) for link in (709, 1000)]
    tests.extend(case(n, link, start, True, single_bank=True)
                 for n, link, start in [(5066, 709, 0), (8192, 1000, 32000)])
    # Independent reference, every selected contribution on all four
    # quarters. Accumulate the rounded direct products in double.
    references = [np.zeros_like(x, np.float64) for x, *_ in tests]
    for rank in range(4):
        if rank:
            panel.read(panels / f"layer15.{rank}")
        for (x, ids, gains, _), ref in zip(tests, references):
            n = len(x)
            rooms = [Room(card, a) for a in [x, ids, np.zeros((1153, 4), np.uint32), np.zeros((n, 6), np.uint16),
                                             np.zeros((n*6, 576), np.float16), np.zeros((n*6, 5120), np.float16)]]
            hidden, choices, plan, order, mid, out = rooms
            doors.door("flash_read", status=status, rows=n, hidden=hidden, ids=choices,
                       gate=panel.resident["up"], gate_scale=panel.resident["up_scale"],
                       down=panel.resident["down"], down_scale=panel.resident["down_scale"],
                       plan=plan, order=order, mid=mid, output=out)()
            check()
            ref += np.einsum("ijk,ij->ik", out.get().reshape(n, 6, 5120), gains, dtype=np.float64)
            for room in rooms:
                room.free()
    for (_, _, _, got), ref in zip(tests, references):
        errors = np.linalg.norm(got - ref, axis=1) / np.linalg.norm(ref, axis=1)
        assert np.all(errors < 0.002), (len(ref), errors.max())
        print(len(ref), "processor rows, maximum relative L2 vs rounded quarters", errors.max())
    card("cuMemHostUnregister", host)


if __name__ == "__main__":
    main()
