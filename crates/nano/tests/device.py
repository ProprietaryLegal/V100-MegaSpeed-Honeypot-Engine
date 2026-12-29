# SPDX-License-Identifier: Apache-2.0
"""Run the real generated C doors, with a blocked queue and card memory guards."""
from __future__ import annotations

import argparse
from collections.abc import Callable
import json
from pathlib import Path
import sys
import numpy as np

from compare import rows
from weights import metadata
from proof import attend, gdp, picked_keys

cli = argparse.ArgumentParser()
cli.add_argument("trial",type=Path)
cli.add_argument("lib",type=Path)
cli.add_argument("vectors",type=Path)
cli.add_argument("source",type=Path)
cli.add_argument("kind",choices=["state","attention","experts","draft","head"])
cli.add_argument("--spoil",action="store_true")
cli.add_argument("--packed",action="store_true")
cli.add_argument("--mixed-head",action="store_true",help="time the middle greedy chain between two sampled chains")
cli.add_argument("--head-before",type=Path,help="earlier head library for exact shortlist comparisons")
cli.add_argument("--spoil-head-score",action="store_true",help="flip one retained FP32 bit in the mixed comparison")
args = cli.parse_args()
if args.spoil_head_score and not (args.head_before or args.mixed_head):
    cli.error("--spoil-head-score needs --mixed-head or --head-before")
if (args.head_before or args.mixed_head) and args.kind != "head":
    cli.error("--mixed-head and --head-before apply only to the vocabulary head")
sys.path.insert(0,str(args.trial/"kernels/test"))
from card import Card, Gate, Kind, Room

H,F,I = np.float16,np.float32,np.int32
card = Card(0)
print(card.name, args.kind)
assert card.name.endswith("RTX 3090") or "V100" in card.name
gate = Gate(card)
lib = Kind(card,args.lib,args.kind)


def vector(op):
    folder=args.vectors.parent if args.kind in ("head","draft") else args.vectors
    return dict(np.load(folder/f"{args.kind}_{op}.npz"))


def run(name,n,want,**data):
    inputs={k:Room(card,v) if isinstance(v,np.ndarray) else v for k,v in data.items()}
    try:
        work=lib.door(name,rows=n,**inputs)
        assert gate.lets(work), name
        if name=="sparse_mqa":
            samples=[card.microseconds(work,20) for _ in range(3)]
            print(f"{name} {n} rows, {data['slots']} slots, us/launch pair (3 x 20)",samples)
        results={}
        for k,b in inputs.items():
            if not isinstance(b,Room):
                continue
            got=b.get()
            if k not in want:
                continue
            ref=want[k]
            if args.spoil:
                got=got.copy()
                got[:] = 0
            if ref.dtype.kind!="f" or k in ("tail","joined") or name=="triple":
                np.testing.assert_array_equal(got,ref,err_msg=name+" "+k)
                print(name,k,"exact")
            else:
                rows(name+" "+k,got,ref)
            results[k]=got
        assert want.keys()==results.keys()
        return results
    finally:
        for item in inputs.values():
            if isinstance(item,Room):
                item.free()


def simple(op,names,**params):
    d=vector(op)
    want={k:d.pop(k) for k in names}
    for k,v in want.items():
        d[k]=np.full_like(v,0)
    return run(op,len(next(iter(want.values()))),want,**d,**params)


def state():
    simple("triple",["wide"])
    simple("read_three",["output"])
    d=vector("write_three")
    old=d.pop("input")
    wide=d.pop("wide")
    run("write_three",len(wide),dict(wide=wide),wide=old,**d)
    d=vector("gdp")
    y,s,t=(d.pop(k) for k in ("output","state","tail"))
    n,h,_=y.shape

    # What lies in ten banks behind a span that began in one of the first nine: row j left what it made j banks behind that, going round.
    def laid(tape,begin,length,keeps):
        banks=np.zeros_like(tape)
        for j in range(length+1):
            banks[(begin+j)%9]=tape[j]
        if keeps:
            banks[9]=tape[length]
        return banks

    def launch(fields,wanted,spans,initial_s,initial_t):
        count=len(wanted["output"])
        return run("gdp",count,wanted,**fields,heads=h,slots=len(initial_s),groups=len(spans),
                   banked=np.array(spans,I),output=np.zeros_like(wanted["output"]),state=initial_s,tail=initial_t,
                   conv=np.empty((count,h*704),H),gated=np.empty((count,h,64),F))

    # Two independent chat slots in reverse order, save only the second.
    both=np.concatenate([y,y])
    ss,tt=[np.stack([laid(tape,7,n,True),laid(tape,5,n,False)]) for tape in (s,t)]
    got=launch({**d,"projected":np.tile(d["projected"],(2,1))},dict(state=ss,tail=tt,output=both),
               [[0,n,1,16*5],[n,n,0,16*7+1]],np.zeros_like(ss),np.zeros_like(tt))
    # Refuse the suffix and resume from exactly the second candidate: from its bank, with the same rows behind it.
    skip=2
    launch({**d,"projected":d["projected"][skip:]},dict(state=ss,tail=tt,output=y[skip:]),
           [[0,n-skip,0,16*((7+skip)%9)]],got["state"],got["tail"])

    # Every allowed length occurs, with different starting offsets and save flags.
    inputs,outputs,groups=[],[],[]
    ss=np.zeros((24,*s.shape),F)
    tt=np.zeros((24,*t.shape),H)
    start=0
    for slot in reversed(range(24)):
        length=1+slot%8
        x=d["projected"][(slot+np.arange(length))%n]
        begin=slot*5%9
        groups.append([start,length,slot,16*begin+slot%2])
        start+=length
        out,left_s,left_t=gdp(**{**d,"projected":x})
        ss[slot],tt[slot]=laid(left_s,begin,length,slot%2),laid(left_t,begin,length,slot%2)
        inputs.append(x)
        outputs.append(out)
    launch({**d,"projected":np.concatenate(inputs)},dict(state=ss,tail=tt,output=np.concatenate(outputs)),
           groups,np.zeros_like(ss),np.zeros_like(tt))

    # Two CPU passes establish the result of a single read longer than
    # eight rows. All intermediate banks must stay intact.
    last,final_s,final_t=gdp(**d,initial=(s[n],t[n]))
    ss,tt=s[None].copy(),t[None].copy()
    before_s,before_t=ss.copy(),tt.copy()
    ss[0,1]=ss[0,9]=final_s[n]
    tt[0,1]=tt[0,9]=final_t[n]
    launch({**d,"projected":np.tile(d["projected"],(2,1))},
           dict(state=ss,tail=tt,output=np.concatenate([y,last])),[[0,2*n,0,1]],before_s,before_t)
    launch(d,dict(state=ss,tail=tt,output=np.zeros_like(y)),[[0,n,-1,0]],ss,tt)


def experts():
    d=vector("squared")
    run("squared",len(d["input"]),dict(hidden=d["hidden"]),width=d["hidden"].shape[1],hidden=d["input"])
    simple("choose_ten",["ids","gains"])
    d=vector("latent")
    active=d.pop("active")
    for name in ("w1","s1","w2","s2"):
        value=d[name]
        d[name]=np.zeros((512,*value.shape[1:]),np.uint8)
        d[name][active]=value
    n=len(d["x"])
    width=d["w1"].shape[1]
    target=d.pop("output")
    run("latent",n,dict(output=target),**d,width=width,mid=np.empty((n,10,width),H),output=np.zeros_like(target))


def attention():
    d=vector("index_keys")
    n=len(d["input"])
    norm=d.pop("normalized")
    cache=d.pop("cache")
    padded=np.zeros((16,640),H)
    padded[:n]=cache
    run("index_keys",n,dict(normalized=norm,cache=padded),slots=16,places=np.arange(n,dtype=I),
        **d,normalized=np.zeros_like(norm),cache=np.zeros_like(padded))
    d=vector("sparse_mqa")
    out=d.pop("output")
    del d["cache"]
    for pages in [1,131]:
        tab=np.arange(pages,dtype=I)[::-1].copy()
        if pages==1:
            physical=padded
            pos=np.arange(n,dtype=I)
            picked=np.full((n,2048),-1,I)
            for r in range(n):
                picked[r,:r+1]=np.arange(r+1)
        else:
            logical=np.resize(cache,(pages*16,640))
            physical=logical.reshape(pages,16,640)[tab].copy()
            pos=np.arange(pages*16-n,pages*16,dtype=I)
            out=attend(d["q"],d["iq"],d["raw"],logical,pos)
            picked=[]
            for r,p in enumerate(pos):
                chosen=picked_keys(d["iq"][r],d["raw"][r],logical[:p+1,512:])
                # A later copy may never displace an identical earlier key.
                assert np.isin(chosen[chosen>=n]-n,chosen).all()
                picked.append(chosen)
            picked=np.array(picked,I)
        run("sparse_mqa",n,dict(output=out,picked=picked),**d,cache=physical,heads=4,pages=pages,slots=pages*16,
            chats=1,where_at=np.stack([np.zeros(n,I),pos],1),table=tab,output=np.zeros_like(out),
            picked=np.full_like(picked,-1),scores=np.zeros((n,2048),F))


def head_laps(before: Callable[[], None], after: Callable[[], None], label: str) -> tuple[list[float], list[float]]:
    times: tuple[list[float], list[float]] = ([],[])
    for lap in range(4):
        for side in (lap%2,1-lap%2):
            times[side].append(round(card.microseconds((before,after)[side],3),3))
    print(f"shortlist {label} x 3, us before {times[0]} after {times[1]}")
    return times


def head():
    d=vector("winner")
    n=len(d["best"])
    v=65536
    def winner(offers,want):
        run("winner",n,dict(best=want),offers=offers,best=np.zeros_like(want),cards=4,columns=v)

    winner(d["offers"],d["best"])
    damaged=d["offers"].copy()
    damaged[2,0,0]=0xffffffff
    refused=d["best"].copy()
    refused[0]=-1
    winner(damaged,refused)
    if args.packed:
        from cut import Image
        matrix=Image(args.source,0).get("output.weight").reshape(v,3072)
    else:
        shard=json.loads((args.source/"consolidated.safetensors.index.json").read_bytes())["weight_map"]["output.weight"]
        base,meta=metadata(args.source/shard)
        weights=meta["output.weight"]
        m=np.memmap(args.source/shard,mode="r",dtype="<u2",offset=base+weights["data_offsets"][0],shape=(v,3072))
        matrix=np.empty_like(m,dtype=H)
        for i in range(0,v,4096):
            matrix[i:i+4096]=(m[i:i+4096].astype("<u4")<<16).view(F)
    ref=d["offers"][0]
    buf=Room(card,matrix)
    x=Room(card,d["input"])
    earlier=Kind(card,args.head_before,"head") if args.head_before else None
    sizes=(1,2,n,7,12,8,9,16,24,32,33,64,96,128) if earlier or args.mixed_head else (1,2,n,8,33,64,128)
    for count in sizes:
        take=np.arange(count,dtype=I)[::-1]%n
        result=Room(card,np.zeros_like(ref[take]))
        ask=Room(card,take)
        fields=dict(rows=count,count=n,columns=v,first=0,input=x,matrix=buf,ask=ask,offers=result)
        work=lib.door("shortlist",**fields)
        assert gate.lets(work)
        got=result.get()
        if earlier:
            before=earlier.door("shortlist",**fields)
            result.put(np.zeros_like(got))
            assert gate.lets(before)
            np.testing.assert_array_equal(got,result.get(),err_msg=f"{count} rows, all FP32 scores and IDs")
            times=head_laps(before,work,f"{count} rows")
            np.testing.assert_array_equal(got,result.get())
            if count in (8,64) and max(times[1])>=min(times[0]):
                raise ValueError("INCONCLUSIVE: gain within old spread")
        else:
            samples=[card.microseconds(work,3) for _ in range(3)]
            print(f"shortlist {count} rows, us/launch (3 x 3)",samples)
            np.testing.assert_array_equal(got,result.get())
        if count==12:
            # Two sampled chains and a greedy chain between them.
            # Only the four middle FP32 winners are consumed.
            subset=Room(card,take[4:8])
            kept=Room(card,np.zeros_like(got[4:8]))
            middle=lib.door("shortlist",**dict(fields,rows=4,ask=subset,offers=kept))
            assert gate.lets(middle)
            if args.spoil_head_score:
                damaged=kept.get()
                damaged[0,0]^=np.uint64(1<<32)
                kept.put(damaged)
            np.testing.assert_array_equal(kept.get(),got[4:8])
            full,trimmed=head_laps(work,middle,"mixed 12 to 4 rows")
            np.testing.assert_array_equal(kept.get(),got[4:8])
            np.testing.assert_array_equal(subset.get(),take[4:8])
            subset.free()
            kept.free()
            if max(trimmed)>=min(full):
                raise ValueError("INCONCLUSIVE: mixed projection gain within old spread")
            np.testing.assert_array_equal(got,result.get())
        if args.spoil:
            got[:]=0
        np.testing.assert_array_equal(got.astype("<u4"),ref[take].astype("<u4"))
        rows("shortlist scores",(got>>32).astype("<u4").view(F),(ref[take]>>32).astype("<u4").view(F))
        ask.get()
        result.free()
        ask.free()
    for room in (buf,x):
        room.get()
        room.free()


def draft():
    simple("pair",["joined"])
    source=dict(np.load(args.vectors.parent/"hf/final.npz"))
    tokens=source["ids"].astype(I)
    hidden=source["hidden"].astype(H)
    assert len(tokens)==5
    spans=np.array([[0,3,1,16*7+1],[3,2,0,16*4]],I)
    where=np.array([[1,0],[1,1],[1,2],[0,3],[0,4]],I)
    history=np.zeros((2,10,3072),H)
    history[0,4]=hidden[2]
    expected=history.copy()
    expected[1,[8,0,1]]=hidden[:3]
    expected[1,9]=hidden[2]
    expected[0,5:7]=hidden[3:]
    previous=np.vstack([np.zeros_like(hidden[:1]),hidden[:-1]])
    run("prior",5,dict(previous=previous,places=np.array([-2,16,17,2,3],I),history=expected),
        groups=2,chats=2,pitch=16,banked=spans,where_at=where,target=hidden,history=history,
        previous=np.empty_like(previous),places=np.empty(5,I))
    best=tokens[[1,0,3,4]]
    for level in range(3):
        # First group matches one proposal and refuses the second. The
        # last row of the other group is the end of a reading pass.
        last=tokens[[3,2]] if level else None
        prior=hidden[[3,2]] if level else None
        pos=np.array([[1,1+level],[0,4+level]],I)
        want=dict(word=last if level else tokens[[0,4]],previous=prior if level else hidden[[1,4]],
                  positions=pos,places=pos[:,0]*16+pos[:,1],order=np.arange(2,dtype=I))
        run("branch",5,want,groups=2,asks=4,level=level,pitch=16,ranges=np.array([[0,3],[3,1]],I),
            ask=np.array([0,1,2,4],I),best=best,tokens=tokens,where_at=where,target=hidden,last=last,hidden=prior,
            **{k:np.zeros_like(v) for k,v in want.items()})
    for extra in (None,hidden[2:]):
        ref=(hidden[:3].astype(F)+(hidden[1:4].astype(F)+(0 if extra is None else extra))).astype(H)
        run("residual",3,dict(x=ref),x=hidden[:3],update=hidden[1:4],routed=extra)


if args.kind=="draft":
    draft()
else:
    {"state":state,"experts":experts,"attention":attention,"head":head}[args.kind]()
