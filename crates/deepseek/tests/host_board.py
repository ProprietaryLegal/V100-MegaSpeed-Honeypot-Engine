# SPDX-License-Identifier: Apache-2.0
"""Run by processor::service::board_test. Compare a captured TP4 layer to
four direct products on one card. Only the board leader adds the reply.
"""
import ctypes as C
import os
from pathlib import Path
import sys

import numpy as np
from mapped import Card, Host, Kind, PLANES, Room, equal, span


def main() -> None:
    path = Path(os.environ["HONEYPOT_EXPERT_PANELS"])
    data = Path(os.environ["HONEYPOT_EXPERT_CAPTURES"])
    card = Card(0)
    experts = Kind(card, Path(os.environ["HONEYPOT_EXPERT_LIBRARY"]), "experts")
    print(card.name, "layer 15", flush=True)
    msg = np.memmap(sys.argv[1], dtype=np.uint32, mode="r+")
    assert msg.nbytes == 84 << 20
    assert np.all(msg[20:24] > 0) and not msg[24:32].any()
    print("Startup microseconds", msg[20:24], flush=True)
    at = C.c_void_p(msg.ctypes.data)
    card("cuMemHostRegister_v2", at, C.c_size_t(msg.nbytes), 3)
    device = C.c_uint64()
    card("cuMemHostGetDevicePointer_v2", C.byref(device), at, 0)

    def zeros(*shape: int, dtype: type = np.float16) -> Room:
        return Room(card, np.zeros(shape, dtype))

    host = Host(card, path / "layer15.0")
    d, other, h = (dict(np.load(data / f"{kind}15.npz")) for kind in ("layer", "shared", "half"))
    equal("hidden", d["hidden"], other["hidden"])
    mixed = h["mixed"].reshape(6, 4, 80, 64)
    sums = np.zeros((6, 80, 32), np.float32)
    sums[..., :24] = np.einsum("rfsk,nfsk->rsn", mixed, h["fn"].reshape(24, 4, 80, 64))
    sums[..., 24] = (mixed * mixed).sum((1, 3))
    status = zeros(1, dtype=np.uint32)
    given = dict(status=status, hidden=Room(card, d["hidden"]), router=Room(card, d["gate"]),
                 bias=Room(card, d["bias"]), sums=Room(card, sums), half=Room(card, span(h)),
                 scores=zeros(5, 6, 384, dtype=np.float32), pre=zeros(6, 4, dtype=np.float32),
                 mix=zeros(6, 20, dtype=np.float32), jobs=zeros(37, 4, dtype=np.uint32),
                 work=zeros(64, dtype=np.uint32), weights=zeros(6, 6, dtype=np.float32),
                 ids=zeros(6, 6, dtype=np.int32), routes=zeros(36, 5120), shared=zeros(6, 5120),
                 middle=zeros(42, 1152))
    given.update({name: Room(card, other[name]) for name in PLANES})
    chosen = d["chosen"][::-2]
    places = np.full(384, -1, np.int32)
    places[chosen] = np.arange(len(chosen))
    table = Room(card, places)
    cache = Room(card, np.concatenate([plane[chosen].ravel() for plane in host.views.values()]))
    extra = dict(layer=15, selected=zeros(386, dtype=np.uint32), places=table, cache=cache, slots=len(chosen))
    expected = {}
    shared = {}
    counts = (1, 2, 3, 4, 5, 6, 7, 9, 10, 16, 37, 64)
    prompts = {}
    for n in counts:
        if n <= 6:
            continue
        take = np.arange(n) % (1 if n == 64 else 6)
        prompts[n] = dict(status=status, hidden=Room(card, d["hidden"][take]),
                          ids=Room(card, d["ids"][take]), plan=zeros(1153, 4, dtype=np.uint32),
                          order=zeros(n, 6, dtype=np.uint16), mid=zeros(n*6, 576), output=zeros(n*6, 5120),
                          gate=host.fields["up"], gate_scale=host.fields["up_scale"],
                          down=host.fields["down"], down_scale=host.fields["down_scale"])

    # The four ordinary door calls see the same rows and their own planes.
    for rank in (3, 2, 1, 0):
        with (path / f"layer15.{rank}").open("rb") as f:
            assert f.readinto(host.raw) == host.raw.nbytes
        for n in counts:
            if n <= 6:
                experts.door("six_moe", rows=n, **given, **host.fields)()
            else:
                experts.door("flash_read", rows=n, **prompts[n])()
            card.wait()
            assert not status.get()[0]
            if n <= 6:
                equal("choices", given["ids"].get()[:n], d["ids"][:n])
                equal("weights", given["weights"].get()[:n], d["weights"][:n])
                shared[n] = given["shared"].get()[:n]
                value = given["routes"].get()[:6*n]
            else:
                shared[n] = shared[6][np.arange(n) % (1 if n == 64 else 6)]
                value = prompts[n]["output"].get()
            expected.setdefault(n, []).append(value.reshape(n, 6, 5120))

    for n in counts:
        take = np.arange(n) % (1 if n == 64 else 6)
        ids, gains = d["ids"][take], d["weights"][take]
        mask = places < 0
        if n == 9:
            mask.fill(False)
        missing = mask[ids]
        want = np.stack(expected[n]).astype(np.float64)
        assert np.isfinite(want).all() and np.any(want)
        cpu = np.einsum("nrh,nr->nh", want.sum(0), gains * missing)
        resident = expected[n][-1].copy()
        if n <= 6:
            resident[missing] = 0
        for leader in (False, True):
            table.put(places)
            cache.put(np.concatenate([plane[chosen].ravel() for plane in host.views.values()]))
            before = int(msg[0])
            args = dict(mail=device.value if leader else None, **extra)
            base = shared[n]
            ask = leader
            if n <= 6:
                experts.door("host_six", rows=n, **given, **host.fields, **args)()
                routes = given["routes"]
                addition = given["shared"]
            else:
                addition = Room(card, shared[n])
                # The caller owns selection and can do other real work
                # while the processor runs. Try both outputs on rank zero.
                ask = True
                flags = np.zeros(386, dtype=np.uint32)
                flags[:384] = mask
                common = dict(status=status, rows=n, mail=device.value, ids=prompts[n]["ids"],
                              selected=Room(card, flags))
                experts.door("host_post", hidden=prompts[n]["hidden"], layer=15,
                             gains=Room(card, gains), **common)()
                experts.door("flash_read", rows=n, **prompts[n])()
                experts.door("host_sum", sum=addition, add=int(leader), **common)()
                if not leader:
                    base = np.zeros_like(base)
                routes = prompts[n]["output"]
            card.wait()
            assert not status.get()[0], status.get()
            equal("every card route", routes.get()[:6*n].reshape(n, 6, 5120), resident)
            assert msg[0] == msg[16] == before + int(ask and np.any(missing))
            actual = addition.get()[:n]
            if not ask or not missing.any():
                equal("shared alone", actual, base)
                continue
            # Each TP4 reference product rounds to half, then the host sum
            # and its addition round separately. Bound all three roundings.
            total = base.astype(np.float64) + cpu
            norm = np.linalg.norm(total, axis=1)
            error = np.linalg.norm(actual - total, axis=1) / np.maximum(norm, 1e-30)
            assert np.all(error < 0.002), (n, error)
            unchanged = ~np.any(missing, axis=1)
            equal("unaffected rows", actual[unchanged], base[unchanged])
            print(n, "rows", missing.sum(), "host picks", 6*n - missing.sum(),
                  "card picks, max relative L2", error.max(), flush=True)
    card("cuMemHostUnregister", at)


if __name__ == "__main__":
    main()
