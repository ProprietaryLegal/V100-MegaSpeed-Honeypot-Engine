# SPDX-License-Identifier: Apache-2.0
"""Compare both compressed-key modes, including rewinding to an unfinished pair."""
import ctypes as C
from pathlib import Path
from statistics import median
import sys
import numpy as np
from latent import card, put, zero, home, slots, pointers, equal
from card import Kind

op = Kind(card,Path(sys.argv[2]),"attention").door
data = np.load(home/"input.npz")
x, norm, knorm, wk = (put(data[k]) for k in ("hidden","cnorm","knorm","wk"))
class Store(C.Structure):
    _fields_ = [("buffers",C.c_void_p*16),("groups",C.c_int),("ratio",C.c_int)]
stock = C.CDLL(str(home/"stock/keys6.so")).original_keys
for ratio in (1,2):
    pair = ratio == 2
    w = put(data["pair" if pair else "single"])
    state = zero(26144,dtype=np.uint8)
    initial = zero(2,512,dtype=np.float32) if pair else None
    candidates = zero(7,2,512,dtype=np.float32) if pair else None
    metadata = zero(3,dtype=np.uint64) if pair else None
    start = put(data["positions"][:1]) if pair else None
    index, values = zero(16,68,dtype=np.uint8),zero(16,288,dtype=np.uint8)
    compact,turned = zero(6,512),zero(6,128)
    original = Store(pointers(state,put(data["positions"]),put(np.ones(6,np.uint8)),put(data["turns"]),
                              norm,knorm,wk,initial,candidates,metadata,start,index,values,None,compact,turned),16,ratio)
    matrices = pointers(x,w if pair else None,None if pair else w,state)
    def old():
        assert stock(matrices,C.byref(original),card.queue) == 0
    old()
    card.wait()
    expected = np.hstack([values.get(),index.get()])
    work = zero(26144,dtype=np.uint8)
    cache = zero(16,356,dtype=np.uint8)
    tails = zero(256,2,512,dtype=np.float32) if pair else None
    status = zero(1, dtype=np.uint32)
    def build(first,n,hidden):
        args = dict(rows=n,state=work,positions=zero(n,dtype=np.uint64),valid=zero(n,dtype=np.uint8),
                    angles=zero(n+1,64,dtype=np.float32),partial=zero(2,512,dtype=np.float32) if pair else None,
                    tails=tails)
        meta = put(np.array([1,first,0,0,0,0,0,n],np.int32))
        return [op("latent_reset",**args,meta=meta,status=status),
                op("latent_pair" if pair else "latent_single",rows=n,state=work,hidden=hidden,matrix=w),
                op("latent_append",**args,status=status,groups=16,ratio=ratio,norm=norm,key_norm=knorm,wk=wk,
                   compact=compact,turned=turned,cache=cache)]
    calls = build(3,6,x)
    def fast():
        for call in calls:
            call()
    fast()
    card.wait()
    equal("interleaved compressed-key",cache.get(),expected)
    if pair:
        # Keep rows 0,1, reject 2..5. Position 4 is now half of a pair.
        equal("old half",tails.get()[4],candidates.get()[2])
        cache.put(np.zeros((16,356),np.uint8))
        for call in build(5,4,put(data["hidden"][2:])):
            call()
        card.wait()
        equal("after rewind",cache.get()[2:],expected[2:])
    times = {old:[],fast:[]}
    for order in ((old,fast),(fast,old))*3:
        for fn in order:
            if fn is old and pair:
                metadata.put(np.zeros(3,np.uint64))
            times[fn].append(card.microseconds(fn,1))
    equal("after timing",cache.get(),expected)
    print(f"compressed-key including position preparation {median(times[old]):.2f} -> {median(times[fast]):.2f} us")
    np.testing.assert_array_equal(status.get(), [0])
    for bad,code in ((-1,14), (1048576,14), (16*ratio,15)):
        status.put(np.zeros(1, np.uint32))
        for call in build(bad,6,x):
            call()
        card.wait()
        np.testing.assert_array_equal(status.get(), [code])
        equal("damaged position left compressed-key cache intact",cache.get(),expected)
    print("bad start and capacity contained")
for buf in slots:
    buf.free()
