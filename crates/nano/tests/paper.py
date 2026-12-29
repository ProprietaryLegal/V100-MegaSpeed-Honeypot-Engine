# SPDX-License-Identifier: Apache-2.0
"""CPU execution of the real four-rank Step list and letters, for one public greedy request."""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
from compare import rows
from proof import F,H,I,activate,attend,gdp,ln,read,rms,routed,sig,write

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"text/tests/witness"))
from words import nano

U=np.uint8
W=np.uint64


class Rank:
    def __init__(self,path:Path,config:dict,rank:int):
        self.rank=rank
        self.weights=np.memmap(path/f"rank{rank}.hpk",mode="r",offset=config["starts"][rank],
                               shape=config["bytes"],dtype=U)
        self.arena=np.zeros(config["arena"],U)

    def region(self,offset,size):
        if offset < len(self.weights):
            data=self.weights
        else:
            data=self.arena
            offset-=len(self.weights)
        assert offset>=0 and offset+size<=len(data)
        return data[offset:offset+size]

    def __call__(self,key,dtype=H,*shape):
        x=self.region(*self.fields[key]).view(dtype)
        return x.reshape(shape) if shape else x

    def execute(self,step):
        op=step["op"]
        d=step["sizes"]
        b=self
        if op=="state_triple":
            b("wide",H,-1,3,3072)[:]=b("input",H,-1,1,3072)
        elif op=="state_read_three":
            y=read(b("wide",H,-1,3,3072),b("read"),b("norm"))
            b("output")[:]=y.ravel()
        elif op=="state_write_three":
            wide=b("wide",H,-1,3,3072)
            extra=b("routed",H,-1,3072) if "routed" in self.fields else None
            wide[:]=write(wide,b("write"),b("retention"),b("update",H,-1,3072),extra)
        elif op=="multiply_half_rows":
            k,n=d["width"],d["columns"]
            b("output",H,-1,n)[:]=b("input",H,-1,k).astype(F) @ b("matrix",H,n,k).astype(F).T
        elif op=="state_gdp":
            h=d["heads"]
            for start,count,slot,word in b("banked",I,d["groups"],4):
                assert 0<count<=8 and slot>=0
                begin,save=word>>4,word&1
                left=(begin+1+np.arange(count))%9
                state=b("state",F,-1,10,h,128,64)[slot]
                tail=b("tail",H,-1,10,3,h*704)[slot]
                ix=slice(start,start+count)
                y,s,t=gdp(b("projected",H,-1,772*h)[ix],b("taps",H,-1,4),b("decay"),b("bias"),b("norm"),(state[begin],tail[begin]))
                state[left]=s[1:count+1]
                tail[left]=t[1:count+1]
                if save:
                    state[9],tail[9]=s[9],t[9]
                b("output",H,-1,h,64)[ix]=y
        elif op=="attention_index_keys":
            b("normalized",H,-1,3072)[:]=ln(b("input",H,-1,3072),b("qw"),b("qb"))
            ik=ln(b("raw",H,-1,132)[:,:128],b("kw"),b("kb"))
            place=b("places",I)
            valid=place>=0
            b("cache",H,-1,640)[place[valid]]=np.hstack([b("kv",H,-1,512),ik])[valid]
        elif op=="attention_sparse_mqa":
            pos=b("where_at",I,-1,2)
            assert (pos[:,0]==0).all()
            indices=np.arange(pos[-1,1]+1)
            physical=b("table",I,-1,d["pages"])[0,indices//16]*16+indices%16
            q=b("q",H,-1,d["heads"],256)
            out=attend(q,b("iq",H,-1,4,128),b("raw",H,-1,132),b("cache",H,-1,640)[physical],pos[:,1])
            b("output")[:]=out.ravel()
        elif op=="experts_squared":
            x=b("hidden")
            x[:]=activate(x)
        elif op=="experts_choose_ten":
            score=sig(b("shortcut",H,-1,3072).astype(F) @ b("gate",H,512,3072).astype(F).T)
            ids=b("ids",I,-1,10)
            ids[:]=np.argsort(-(score+b("bias",F)),kind="stable")[:,:10]
            chosen=np.take_along_axis(score,ids,1)
            b("gains",F,-1,10)[:]=chosen*F(3.16)/chosen.sum(1,keepdims=True)
        elif op=="experts_latent":
            n=d["width"]
            planes=[b(key,U,512,size,-1) for key,size in (("w1",n),("s1",n),("w2",768),("s2",768))]
            def load(e):
                return tuple(p[e] for p in planes)
            b("output",H,-1,768)[:]=routed(b("x",H,-1,768),b("ids",I,-1,10),b("gains",F,-1,10),load)
        elif op=="norm_rms":
            n=d["width"]
            b("output",H,-1,n)[:]=rms(b("input",H,-1,n),b("weight"))
        elif op=="draft_prior":
            target=b("target",H,-1,3072)
            positions=b("where_at",I,-1,2)
            for first,n,slot,word in b("banked",I,-1,4):
                begin,save=word>>4,word&1
                history=b("history",H,-1,10,3072)[slot]
                ix=slice(first,first+n)
                b("previous",H,-1,3072)[ix]=np.vstack([history[begin:begin+1],target[ix][:-1]])
                pos=positions[ix,1]
                b("places",I)[ix]=np.where(pos>0,d["pitch"]*slot+pos-1,-2)
                if n<=8:
                    history[(begin+1+np.arange(n))%9]=target[ix]
                else:
                    history[(begin+1)%9]=target[ix][-1]
                if save:
                    history[9]=target[ix][-1]
        elif op=="draft_pair":
            b("joined",H,-1,6144)[:]=np.hstack([b("embedding",H,-1,3072),b("hidden",H,-1,3072)])
        elif op=="draft_branch":
            for g,(base,n) in enumerate(b("ranges",I,-1,2)):
                assert n>=1
                ask=b("ask",I)[base:base+n]
                draws=b("best",I)[base:base+n]
                wrong=np.flatnonzero(draws[:-1]!=b("tokens",I)[ask[1:]])
                j=wrong[0] if len(wrong) else n-1
                r=ask[j]
                slot,p=b("where_at",I,-1,2)[r]
                p+=d["level"]
                assert slot==0
                b("order",I)[g]=g
                b("positions",I,-1,2)[g]=[slot,p]
                b("places",I)[g]=slot*d["pitch"]+p
                b("word",I)[g]=b("last",I)[g] if d["level"] else draws[j]
                prior=b("hidden",H,-1,3072)[g] if d["level"] else b("target",H,-1,3072)[r]
                b("previous",H,-1,3072)[g]=prior
        elif op=="draft_residual":
            x=b("x")
            y=b("update").astype(F)
            if "routed" in self.fields:
                y+=b("routed")
            x[:]=x.astype(F)+y
        elif op=="head_shortlist":
            n=d["columns"]
            x=b("input",H,d["count"],3072)[b("ask",I)].astype(F)
            mat=b("matrix",H,n,3072)
            y=np.hstack([x @ chunk.astype(F).T for chunk in np.split(mat,n//4096)]).reshape(len(x),-1,64)
            assert np.isfinite(y).all()
            best=y.max(axis=-1).view("<u4").astype(W)
            ids=y.argmax(axis=-1)+np.arange(n//64)*64+self.rank*n
            b("offers",W,len(x),-1)[:]=(best<<32) | ids.astype(W)
        elif op=="head_winner":
            output=b("best",I)
            offers=b("offers",W,4,len(output),-1).transpose(1,0,2).reshape(len(output),-1)
            scores=(offers>>32).astype("<u4").view(F)
            assert np.isfinite(scores).all()
            output[:]=offers.astype("<u4")[np.arange(len(output)),scores.argmax(1)]
        else:
            raise ValueError(op)


def post(x):
    # mail.cuh reserves the low bit of the first half in each pair.
    even = x.astype(F)[:,::2].view(np.uint32)
    even = ((even + 8192) & np.uint32(0xffffc000)).view(F).astype(H)
    result = x.astype(H)
    result[:,::2] = (even.view(np.uint16)&65534).view(H)
    return result


def mail(cards,executor,step):
    d=step["sizes"]
    n=d["rows"]
    if step["op"]=="links_nano_latent":
        total=np.stack([post(b("input",H,n,768)) for b in cards]).sum(0,dtype=F).astype(H)
        def up(b):
            y=rms(total,b("norm"))
            b("mid",H,n,768)[:]=y
            b("output",H,n,3072)[:]=y.astype(F)@b("matrix",H,3072,768).astype(F).T
        list(executor.map(up,cards))
        return
    def project(b):
        k=d["width"]
        return post(b("input",H,n,k).astype(F) @ b("matrix",H,3072,k).astype(F).T)
    update=np.stack(list(executor.map(project,cards))).sum(0,dtype=F).astype(H)
    for b in cards:
        routed=b("routed",H,n,3072) if "routed" in b.fields else None
        if d["streams"]==3:
            x=b("wide",H,n,3,3072)
            x[:]=write(x,b("write"),b("retention"),update,routed)
            if "output" in b.fields:
                b("output",H,n,3072)[:]=read(x,b("read"),b("norm"))
        else:
            x=b("wide",H,n,3072)
            x[:]=x.astype(F)+(update.astype(F)+(0 if routed is None else routed))
            if "output" in b.fields:
                b("output",H,n,3072)[:]=rms(x,b("norm"))


def replay(config,order,cards,executor,output,hf):
    for dst,src,n in order["copies"]:
        for b in cards:
            b.region(dst,n)[:]=b.region(src,n)
    for dst,n,_ in order["pieces"]:
        piece=output.read(n)
        assert len(piece)==n
        for b in cards:
            b.region(dst,n)[:]=np.frombuffer(piece,U)
    layer=0
    for step in order["steps"]:
        if "copy" in step:
            dst,src,n=step["copy"]
            for b in cards:
                b.region(dst,n)[:]=b.region(src,n)
            continue
        for b in cards:
            b.fields=step["fields"]
        name=step["op"]
        if name=="links_table":
            n=step["sizes"]["entries"]
            words=cards[0]("word",I)
            assert (words>=0).all() and (words<4*n).all()
            embeddings=[cards[token//n]("shard",H,n,3072)[token%n] for token in words]
            for b in cards:
                b("output",H,-1,3072)[:]=embeddings
        elif name in ("links_nano_latent","links_nano_wide"):
            mail(cards,executor,step)
        elif name=="links_sum":
            combined=np.stack([b("hidden") for b in cards]).sum(0,dtype=F).astype(H)
            for b in cards:
                b("hidden")[:]=combined
        elif name=="links_tiles":
            joined=np.concatenate([b("input",W) for b in cards])
            for b in cards:
                b("output",W)[:]=joined
        else:
            list(executor.map(lambda b:b.execute(step),cards))
        if name=="links_nano_wide" and step["sizes"]["streams"]==3:
            if order["order"]==0 and layer<7:
                actual=cards[0]("wide",H,-1,3,3072)
                expected=np.load(hf/f"layer{layer}.npz")["after"]
                rows(f"packed residual {layer}",actual,expected)
            layer+=1
    assert layer==72
    answers=[b.region(*config["answer"]).tobytes() for b in cards]
    assert len(set(answers))==1
    return answers[0]


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("exe",type=Path)
    cli.add_argument("folder",type=Path)
    cli.add_argument("reference",type=Path)
    cli.add_argument("result",type=Path)
    cli.add_argument("--drafts",type=int,choices=range(4),default=0)
    args=cli.parse_args()
    encode,_,decode,_,_=nano(args.folder/"tekken.json")
    words=encode("The capital of France is")
    answer=[]
    with subprocess.Popen([args.exe,args.folder,str(args.drafts)],stdin=subprocess.PIPE,stdout=subprocess.PIPE) as proc, ThreadPoolExecutor(4) as pool:
        assert proc.stdin and proc.stdout
        proc.stdin.write((" ".join(map(str,words))+"\n").encode())
        proc.stdin.flush()
        cfg=json.loads(proc.stdout.readline())
        cards=[Rank(args.folder,cfg,r) for r in range(4)]
        for base,size in cfg["fixed"]:
            data=np.frombuffer(proc.stdout.read(size),U)
            for b in cards:
                b.region(base,size)[:]=data
        print("Four packs open",cfg,flush=True)
        i=0
        while True:
            order=json.loads(proc.stdout.readline())
            assert order["order"]==i
            packet=replay(cfg,order,cards,pool,proc.stdout,args.reference)
            proc.stdin.write(packet)
            proc.stdin.flush()
            report=json.loads(proc.stdout.readline())
            assert len(report["proposals"])==args.drafts
            answer.extend(report["words"])
            print(i+1,report,decode(answer[:32],False),flush=True)
            if report["finished"]:
                assert len(report["finished"])==32 and report["finished"]==answer[:32]
                answer=report["finished"]
                break
            i+=1
        assert proc.wait()==0
    args.result.write_text(json.dumps(answer)+"\n")


if __name__=="__main__":
    main()
