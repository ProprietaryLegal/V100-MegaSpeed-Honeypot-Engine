# SPDX-License-Identifier: Apache-2.0
"""latent_prompt_test.py LIBS ORACLES OLD_PASS MADE DATA [--times].

Compare a real layer's pack with latent_prompt8, the five-bit form, the serving activation
and FFN_SUM. ORACLES holds unpack16.so, downq.so and v41pf23_layer.so built
from the reference CUDA sources. OLD_PASS is the reference pass library.
MADE has rank zero's planes and DATA comes from experts/test/*_inputs.py.
"""
import ctypes as C
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "experts/test"))
from six import Card, Kind, Room, good, laps, same  # noqa: E402


class Bank(C.Structure):
    _fields_ = [(k, C.c_void_p) for k in ("codes", "high", "scale")] + [("n", C.c_int64)]


class Args(C.Structure):
    _fields_ = [("out", C.c_void_p), ("ld", C.c_int64), ("bank", Bank * 2), ("k", C.c_int64), ("bits", C.c_int64)]


def ptr(room: Room) -> C.c_void_p:
    return C.c_void_p(room.at)


def main() -> None:
    libs, old, passing, made, data = map(Path, sys.argv[1:6])
    card = Card(0)
    print(card.name)
    a, e = (Kind(card, libs, k) for k in ("attention", "experts"))
    restore = C.CDLL(str(old / "unpack16.so")).unpack16_launch
    third = C.CDLL(str(old / "downq.so")).downq_whole
    activate = C.CDLL(str(passing)).old_pass
    join = C.CDLL(str(old / "v41pf23_layer.so")).v41pf23_ffn_sum
    q = card.queue

    def check(tag, dims, reference, actual):
        want, got = (Room(card, np.full(dims, v, np.float16)) for v in (-77, 77))
        ref, new = reference(want), actual(got)
        ref()
        new()
        card.wait()
        value = want.get()
        assert np.isfinite(value).all() and np.ptp(value) > 0
        same(tag, got.get(), value)
        print(f"{tag}: {value.nbytes} bytes equal")
        if "--times" in sys.argv:
            assert "V100" in card.name
            laps(card, tag, ref, new, 8)
        want.free()
        return got

    def planes(bits, matrix, sizes, k):
        banks = (Bank * 2)()
        fields, owned = {}, []
        pos = 0
        for i, n in enumerate(sizes):
            banks[i].n = n
            for key, size in (("codes", k*n if bits == 8 else k*n//2), ("high", 0 if bits == 8 else k*n//8), ("scale", k*n//8)):
                if not size:
                    continue
                buf = Room(card, matrix[pos:pos+size])
                owned.append(buf)
                setattr(banks[i], key, buf.at)
                fields[f"{key}{i}"] = buf
                pos += size
        if bits == 5 and len(sizes) == 1:
            fields.update(codes1=None, high1=None, scale1=None)
        if bits == 5:
            fields.update(width=k, columns=sizes[0], parts=len(sizes))
        def old_unpack(out):
            arg = Args(out.at, sum(sizes), banks, k, bits)
            return lambda: good(restore(C.byref(arg), 4, q))
        result = check(f"unpack{bits} {sizes}", (k, sum(sizes)), old_unpack,
                       lambda out: a.door(f"latent_prompt{bits}", **fields, output=out))
        for x in owned:
            x.free()
        return result, pos

    def read(name):
        return np.fromfile(made / f"5.six.{name}", np.uint8)

    latent, shared = read("latent"), read("shared")
    _, pos = planes(8, latent, (1280, 512), 5120)
    planes(5, latent[pos+1792*4:], (8192,), 1280)
    _, pos = planes(5, shared, (576, 576), 5120)
    lo, sc, top = [Room(card, v) for v in np.split(shared[pos:], [92160*16, 92160*24])]
    check("third", (5120, 576), lambda out: lambda: good(third(ptr(lo), ptr(sc), ptr(top), ptr(out), q)),
          lambda out: e.door("flash_third", low=lo, scale=sc, top=top, output=out))
    n = 4092
    rows = np.resize(np.load(data / "shared5.npz")["served"], (n, 2, 576))
    x, gate, up = (Room(card, v) for v in (rows, rows[:, 0], rows[:, 1]))
    check("activation", (n, 576), lambda out: lambda: good(activate(ptr(out), ptr(gate), ptr(up), C.c_int64(n*576), q)),
          lambda out: e.door("flash_act", rows=n, middle=x, output=out))
    sample = np.load(data / "layer5.npz")
    gains = Room(card, np.resize(sample["weights"], (n, 6)).astype(np.float32))
    routes = Room(card, np.resize(sample["hidden"], (n*6, 5120)))
    part = Room(card, np.resize(sample["hidden"][::-1], (n, 5120)))
    check("ffn sum", (n, 5120), lambda out: lambda: good(join(ptr(routes), ptr(gains), ptr(part), ptr(out), n, q)),
          lambda out: e.door("flash_join", rows=n, routes=routes, gains=gains, shared=part, output=out, ids=None, places=None))


if __name__ == "__main__":
    main()
