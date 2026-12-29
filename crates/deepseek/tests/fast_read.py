# SPDX-License-Identifier: Apache-2.0
"""Compare latent_read against the served library, including every byte of the ring."""
from pathlib import Path
import ctypes as C
from statistics import median
import sys
import numpy as np
from card import Kind
from latent import card, home, put, zero, slots, pointers, equal

op = Kind(card, Path(sys.argv[2]), "attention").door
data = np.load(home / "input.npz")
query, raw, norm, sink, angles = (put(data[k]) for k in ("query", "raw", "norm", "sink", "angles"))
valid = put(np.ones(6, np.uint8))
pos = put(np.arange(1048576-6, 1048576, dtype=np.int64))
prior = np.resize(data["raw"], (256, 512))
ring, before = put(prior), put(prior)
output, expected = zero(6,16,512), zero(6,16,512)
chosen = put(np.tile(np.arange(512, dtype=np.int32), (6,1)))
packed = np.resize(np.load(home / "cache.npy"), (512,288))
cache = put(packed)
mix = np.concatenate([packed, np.resize(np.load(home / "keys.npy"), (512,68))], axis=1)
if "spoil" in sys.argv:
    mix[:, :288] = 0
scores = put(np.full((6,16,640), 0xffffffff, np.uint32))
taken, made = zero(48,dtype=np.uint32), zero(7,512)
args = pointers(query,raw,norm,before,pos,valid,chosen,cache,sink,angles,scores,taken,made,expected)
stock = C.CDLL(str(home / "stock/quick6.so")).turn6
def old():
    assert stock(args,512,1,1,card.queue) == 0
status = zero(1,dtype=np.uint32)
fast = op("latent_mixed", status=status, late=0, sums=None, half=None, pre=None, mix=None, query=query, raw=raw, norm=norm, ring=ring, positions=pos, valid=valid,
          sink=sink, angles=angles, output=output, chosen=chosen, cache=put(mix), groups=512,
          ratio=1, scores=scores, taken=taken, made=made)
def check():
    card.wait()
    assert np.isfinite(expected.get()).all() and np.any(expected.get())
    np.testing.assert_array_equal(status.get(), [0])
    equal("mixed", output.get(), expected.get())
    equal("ring", ring.get(), before.get())
    assert not taken.get().any() and (scores.get() == 0xffffffff).all()
old()
fast()
check()
times = {old: [], fast: []}
for pair in ((old,fast),(fast,old))*3:
    for fn in pair:
        times[fn].append(card.microseconds(fn, 10))
print(f"latent_read vs interleaved {median(times[old]):.2f} -> {median(times[fast]):.2f} us")
check()
for bad in (512, 1 << 29):
    status.put(np.zeros(1, np.uint32))
    pick = chosen.get()
    pick[0, 0] = bad
    chosen.put(pick)
    fast()
    card.wait()
    np.testing.assert_array_equal(status.get(), [16])
print("damaged pick reports a fault")
for buf in slots:
    buf.free()
