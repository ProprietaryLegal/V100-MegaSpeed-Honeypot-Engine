# SPDX-License-Identifier: Apache-2.0
"""Check the Q8 and Q5 stripes of the cut against CPU and latent_query."""
from pathlib import Path
import ctypes as C
from statistics import median
import sys
import numpy as np
from card import Kind
from latent import card, home, put, zero, slots, equal, pointers

lib = Path(sys.argv[2])
op = Kind(card,lib,"attention").door
data = np.load(home/"input.npz")
folder = Path(sys.argv[3])
ref8 = np.load(folder/"q8.npz")
hidden = put(data["hidden"])
low, raw, query = zero(6,1280),zero(6,512),zero(6,8192)
box = zero(6,1792)
with open(folder/"2.0.latent","rb") as f:
    def take(n):
        a = np.fromfile(f,np.uint8,n)
        assert a.size == n
        return put(a)
    args = {}
    for name, n in (("qa",1280),("kv",512)):
        args[name] = take(n*5120)
        args[name+"_scale"] = take(n*640)
    args["norm"] = take(5120)
    take(2048)
    status = zero(1,dtype=np.uint32)
    solo = op("latent_solo",status=status,rows=6,hidden=hidden,low=low,raw=raw,work=box,**args)
    solo()
    card.wait()
    np.testing.assert_array_equal(status.get(), [0])
    q,kv = [],[]
    for name, result in (("qa",q),("kv",kv)):
        w = ref8[name].astype(np.float32).reshape(-1,5120)
        result.append(data["hidden"].astype(np.float32) @ w.T)
    want = q[0].astype(np.float16).astype(np.float32)
    want *= ref8["norm"]/np.sqrt(np.mean(want*want,axis=1,keepdims=True)+1e-20)
    for got, ref in ((low.get(),want),(raw.get(),kv[0])):
        err = np.linalg.norm(got-ref)/np.linalg.norm(ref)
        assert err < .002,err
        print("Q8 relative error",err)
    def lean(kind,door,x,n,k,groups,result):
        params = {}
        for i in range(groups):
            params[f"codes{i}"] = take(n*k//2)
            params[f"high{i}"] = take(n*k//8)
            params[f"scale{i}"] = take(n*k//8)
        stock = C.CDLL(str(home/"stock/lean6.so")).lean_dense
        expected = zero(6,n*groups)
        planes = pointers(*params.values())
        def old():
            assert stock(kind,C.c_void_p(x.at),planes,C.c_void_p(expected.at),None,card.queue)==0
        new = op(door,hidden=x,output=result,**params)
        old()
        new()
        card.wait()
        assert np.any(expected.get()) and np.isfinite(expected.get()).all()
        equal(door,result.get(),expected.get())
        times = {old:[],new:[]}
        for pair in ((old,new),(new,old))*3:
            for fn in pair:
                times[fn].append(card.microseconds(fn,10))
        print(f"{door} {median(times[old]):.2f} -> {median(times[new]):.2f} us")
    lean(1,"latent_query",low,8192,1280,1,query)
    assert not f.read(1)
with open(folder/"2.0.out","rb") as f:
    take(256)
    mid = zero(6,2048)
    lean(2,"latent_groups",query,1024,4096,2,mid)
    lean(3,"latent_back",mid,5120,2048,1,zero(6,5120))
    assert not f.read(1)
for buf in slots:
    buf.free()
