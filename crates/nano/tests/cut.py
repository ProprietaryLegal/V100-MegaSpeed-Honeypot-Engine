# SPDX-License-Identifier: Apache-2.0
"""Two or four neighbouring cards. Actual Nano projections and a latent expert from the four HPKs."""
import argparse
import ctypes as C
import json
from pathlib import Path
import sys
import time
import numpy as np
from compare import rows
from proof import Rank,H,F,activate,gdp,read,rms,unpack,write

sys.path.insert(0,str(Path(__file__).resolve().parents[3]/"kernels/test"))
from card import Card, Gate, Kind, Room


class Image(Rank):
    def __init__(self, directory:Path, rank:int):
        self.file=directory/f"rank{rank}.hpk"
        with self.file.open("rb") as file:
            lead=file.read(24)
            assert lead[:8]==b"HONEYPK\0"
            n=int.from_bytes(lead[12:16],"little")
            header=json.loads(file.read(n))
        assert header["family"]=="mistral5" and (header["rank"],header["cards"])==(rank,4)
        base=((24+n+2097151)//2097152)*2097152
        self.planes={w["name"]:dict(start=base+w["offset"],bytes=w["bytes"]) for w in header["tensors"]}


def prepare(directory:Path,out:Path):
    ranks=[Image(directory,i) for i in range(4)]
    w=ranks[0]
    # Tekken v15, The capital of France is
    words=[2599,9056,1398,10188,1460]
    wide=np.repeat(w.get("tok_embeddings.weight").reshape(-1,3072)[words,None,:],3,axis=1)
    p="layers.0.attention"
    x=read(wide,w.get(p+"_connection.reader.read_logit"),w.get(p+"_norm.weight"))
    latent=w.linear("layers.5.routed_expert_down_proj",x)
    states=[]
    experts=[]
    for rank in ranks:
        def tensor(name):
            return rank.get(p+"."+name)
        raw=np.hstack([rank.linear(p+"."+key,x) for key in ("wq","wk","wv","wo_gate","w_decay","w_beta")])
        taps=np.concatenate([tensor(k+"_conv1d.weight") for k in "qkv"]).reshape(-1,4)
        y,_,_=gdp(raw,taps,tensor("decay.A_log"),tensor("decay.dt_bias"),tensor("o_norm.weight"))
        states.append(y.reshape(5,-1))
        def matrix(k,n):
            a=f"layers.5.experts.0.w{k}.weight"
            return unpack(rank.get(a,np.uint8).reshape(n,-1),rank.get(a+"_scale",np.uint8).reshape(n,-1))
        experts.append(activate(latent.astype(F)@matrix(1,1024).T).astype(F)@matrix(2,768).T)
    np.savez(out,wide=wide,states=states,experts=experts,
             matrix=[r.get(p+".wo.weight").reshape(3072,-1) for r in ranks],
             write=w.get(p+"_connection.writer.write_logit"),keep=w.get(p+"_connection.writer.discount.retention_logit"),
             read=w.get("layers.1.ffn_connection.reader.read_logit"),norm=w.get("layers.1.ffn_norm.weight"),
             latent_norm=w.get("layers.5.routed_expert_norm.weight"),
             up=w.get("layers.5.routed_expert_up_proj.weight").reshape(3072,768))


class Device:
    def __init__(self,index,count,lib,maximum):
        self.card=Card(index)
        self.index=index
        self.ctx=C.c_void_p()
        self.card("cuCtxGetCurrent",C.byref(self.ctx))
        self.links=Kind(self.card,lib,"links")
        self.gate=Gate(self.card)
        self.state=Room(self.card,np.zeros(256,np.uint8))
        self.mail={d:Room(self.card,np.zeros(maximum*(768+4*count*d),np.uint8)) for d in (768,3072)}
        self.temp={}
    def select(self):
        self.card("cuCtxSetCurrent",self.ctx)
    def setup(self,devices,fields,name,d,n,maximum):
        self.select()
        kw=dict(rank=self.index,cards=len(devices),rows=n,columns=d,most=maximum,state=self.state)
        for i in range(4):
            kw[f"mail{i}"]=devices[i].mail[d] if i<len(devices) else None
        for key,v in fields.items():
            if isinstance(v,np.ndarray):
                self.temp[key]=Room(self.card,np.ascontiguousarray(v))
                v=self.temp[key]
            kw[key]=v
        self.fields=kw
        self.launch=self.links.door(name,**kw)
    def finish(self,wanted):
        self.select()
        self.card.wait()
        assert self.state.get().view(np.uint32)[0]==0
        result={key:self.temp[key].get() for key in wanted}
        for room in self.temp.values():
            room.free()
        self.temp.clear()
        return result


def alternate(devices,name,fields,wanted,previous):
    # Queue an entire lap before releasing any rank. Measure on the
    # slowest card. Rewind the three streams for both libraries.
    runs=[]
    for a in devices:
        a.select()
        old=Kind(a.card,previous,"links")
        runs.append((old.door(name,**a.fields),a.launch))
    times=[[],[]]
    baseline=None
    repetitions=64
    for lap in range(4):
        for side in (lap%2,1-lap%2):
            for a,given in zip(devices,fields,strict=True):
                a.select()
                if "wide" in given:
                    a.temp["wide"].put(given["wide"])
                a.gate.close()
                card=a.card
                card("cuEventRecord",card.start,card.queue)
                for _ in range(repetitions):
                    runs[a.index][side]()
                card("cuEventRecord",card.stop,card.queue)
            for a in devices:
                a.gate.open()
            spent=[]
            for a in devices:
                a.select()
                card=a.card
                card.wait()
                assert a.state.get().view(np.uint32)[0]==0
                ms=C.c_float()
                card("cuEventElapsedTime",C.byref(ms),card.start,card.stop)
                spent.append(ms.value*1000/repetitions)
                result={k:a.temp[k].get() for k in wanted}
                if baseline is None:
                    baseline=result
                for k,v in result.items():
                    assert np.isfinite(v).all(),k
                    np.testing.assert_array_equal(v.view(np.uint16),baseline[k].view(np.uint16),err_msg=f"{name} timed {k}")
            times[side].append(round(max(spent),3))
    print(f"{name} 4 rows x {repetitions}, us before {times[0]} after {times[1]}",flush=True)
    if name=="nano_wide" and max(times[1])>=min(times[0]):
        raise RuntimeError("inconclusive: four-row wide exchange did not beat every previous lap")


def check(lib,vectors,count,spoil,previous=None):
    data=dict(np.load(vectors))
    sizes=[1,5,8,3,33,128,2,4,1]
    devices=[Device(i,count,lib,max(sizes)) for i in range(count)]
    for a in devices:
        a.select()
        for b in devices:
            if a is not b:
                a.card("cuCtxEnablePeerAccess",b.ctx,0)
    alone={}
    def run(name,d,take,fields,expected):
        n=len(take)
        for a,given in zip(devices,fields,strict=True):
            a.setup(devices,given,name,d,n,max(sizes))
        baseline=None
        for late in (None,0,count-1):
            for a,given in zip(devices,fields,strict=True):
                a.select()
                if d==3072:
                    a.temp["wide"].put(given["wide"])
                a.gate.close()
                a.launch()
            for a in sorted(devices,key=lambda a:a.index==late):
                if a.index==late:
                    time.sleep(.020)
                a.gate.open()
            for a in devices:
                a.select()
                a.card.wait()
                fault=a.state.get().view(np.uint32)[0]
                assert not fault,(a.index,n,late,fault)
                result={k:a.temp[k].get() for k in expected}
                if baseline is None:
                    baseline=result
                    for key,value in expected.items():
                        rows(f"{name} {key}",result[key],value)
                        for j,source in enumerate(take):
                            bits=result[key][j].view(np.uint16)
                            item=name,key,int(source)
                            if item not in alone:
                                assert n==1
                                alone[item]=bits.copy()
                            else:
                                np.testing.assert_array_equal(bits,alone[item],err_msg=f"{name} {key} row {source} alone vs row {j} of {n}")
                else:
                    for key,value in result.items():
                        if spoil and a.index==1:
                            value.view(np.uint16).flat[0]^=1
                        np.testing.assert_array_equal(value.view(np.uint16),baseline[key].view(np.uint16),err_msg=f"{name} {n} {late} rank {a.index}")
        if n==4 and previous is not None:
            alternate(devices,name,fields,expected,previous)
        for a in devices:
            a.finish(expected)
    for take in [np.array([i]) for i in range(5)] + [np.arange(n)%5 for n in sizes]:
        n=len(take)
        # Combine adjacent TP4 stripes before doing the TP2 multiply.
        inputs=[np.hstack(v)[take] for v in np.split(data["states"],count)]
        weights=[np.hstack(v) for v in np.split(data["matrix"],count)]
        update=sum(x.astype(F)@w.astype(F).T for x,w in zip(inputs,weights,strict=True)).astype(H)
        wide=write(data["wide"][take],data["write"],data["keep"],update)
        output=read(wide,data["read"],data["norm"])
        common=dict(wide=data["wide"][take],write=data["write"],retention=data["keep"],routed=None,
                    read=data["read"],norm=data["norm"],output=np.zeros_like(output),streams=3)
        run("nano_wide",3072,take,[dict(common,input=x,matrix=w,width=x.shape[1]) for x,w in zip(inputs,weights,strict=True)],dict(wide=wide,output=output))
        mid=rms(data["experts"].sum(0,dtype=F)[take].astype(H),data["latent_norm"])
        y=(mid.astype(F)@data["up"].astype(F).T).astype(H)
        run("nano_latent",768,take,[dict(input=v.sum(0,dtype=F)[take].astype(H),norm=data["latent_norm"],
            matrix=data["up"],mid=np.zeros_like(mid),output=np.zeros_like(y)) for v in np.split(data["experts"],count)],dict(mid=mid,output=y))
    for a in devices:
        a.select()
        for m in a.mail.values():
            m.get()
            m.free()
        a.state.free()
    print(f"{count} ranks bit-identical, 20 ms delay on first and last, {sizes}",flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("vectors",type=Path)
    mode=cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare",type=Path,metavar="PACK")
    mode.add_argument("--lib",type=Path)
    cli.add_argument("--cards",type=int,choices=(2,4),default=2)
    cli.add_argument("--spoil",action="store_true")
    cli.add_argument("--against",type=Path,help="time the earlier library and compare short writes")
    a=cli.parse_args()
    if a.prepare:
        prepare(a.prepare,a.vectors)
    else:
        check(a.lib,a.vectors,a.cards,a.spoil,a.against)
