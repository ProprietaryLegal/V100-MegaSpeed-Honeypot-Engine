# SPDX-License-Identifier: Apache-2.0
"""Four independent rank slices. Compare each block on the same incoming HF rows."""
import argparse
import json
from pathlib import Path
import numpy as np
from compare import rows

F, H, I = np.float32, np.float16, np.int32


class Rank:
    def __init__(self, folder: Path, rank: int):
        self.file = folder / f"rank{rank}.bin"
        self.planes = {x["name"]: x for x in json.loads(self.file.with_suffix(".json").read_bytes())}

    def get(self, name, dtype=H):
        p = self.planes[name]
        return np.memmap(self.file, dtype=dtype, mode="r", offset=p["start"],
                         shape=p["bytes"] // np.dtype(dtype).itemsize)

    def linear(self, name, x):
        return (x.astype(F) @ self.get(name + ".weight").reshape(-1,x.shape[-1]).astype(F).T).astype(H)


def sig(x):
    return 1/(1+np.exp(-x.astype(F)))


def rms(x,w):
    x=x.astype(F)
    return (x*w/np.sqrt((x*x).mean(axis=-1,keepdims=True)+1.e-5)).astype(H)


def ln(x,w,b):
    x=x.astype(F)
    x=x-x.mean(1,keepdims=True)
    return (x/np.sqrt((x*x).mean(1,keepdims=True)+1.e-6)*w+b).astype(H)


def read(wide,read,norm):
    return rms((wide*sig(read)[None,:,None]).sum(1),norm)


def write(wide,write,retention,update,routed=None):
    y=update.astype(F)
    if routed is not None:
        y+=routed
    return ((1-.1*sig(-retention))[:,None]*wide + 2*sig(write)[:,None]*y[:,None]).astype(H)


def activate(x):
    return (np.maximum(0,16*np.tanh(x.astype(F)/16))**2).astype(H)


def gdp(projected,taps,decay,bias,norm,initial=None):
    n,h = len(projected),len(decay)
    tape = np.zeros((10,h,128,64),F)
    tails = np.zeros((10,3,h*704),H)
    if initial is not None:
        tape[0],tails[0]=initial
    assert 1<=n<=8
    result = np.empty((n,h,64),H)
    for r,row in enumerate(projected):
        raw,z,a,b = np.split(row, np.array([704,768,769])*h)
        history = np.vstack([tails[r],raw])
        tails[r+1] = history[1:]
        y = (history.T.astype(F)*taps).sum(1)
        q,k,v = np.split((y*sig(y)).astype(H).astype(F), [128*h,512*h])
        def unit(z):
            z=z.reshape(-1,128)
            return z/np.sqrt((z*z).sum(1,keepdims=True)+1e-6)
        q,k,v = unit(q),unit(k).reshape(h,3,128),v.reshape(h,3,64)
        factor = np.exp(-np.exp(decay.astype(F))*np.logaddexp(0.,a.astype(F)+bias))
        s = tape[r]*factor[:,None,None]
        for j in range(3):
            key = k[:,j]
            d = v[:,j]-np.einsum("hk,hkv->hv",key,s)
            s += key[:,:,None]*(sig(b[j::3])[:,None]*d)[:,None]
        tape[r+1]=s
        u=np.einsum("hk,hkv->hv",q,s)/F(128**.5)
        result[r]=rms(u*(z.astype(F)*sig(z)).reshape(h,64),norm.reshape(h,64))
    tape[9],tails[9]=tape[n],tails[n]
    return result,tape,tails


def picked_keys(iq, raw, keys):
    # BLAS can round copies of a key differently at the edge of a tile.
    # Use one FP64 reduction order per key to preserve ties.
    dots = np.einsum("hd,td->th", iq, keys, dtype=np.float64, optimize=False)
    scores = np.einsum("th,h->t", np.maximum(dots, 0), raw[-4:], dtype=np.float64, optimize=False)
    return np.sort(np.argsort(-scores, kind="stable")[:2048])


def attend(q,iq,raw,cache,positions):
    out=np.empty_like(q)
    for i,p in enumerate(positions):
        k,v,ik=np.split(cache[:p+1].astype(F),[256,512],axis=1)
        which=picked_keys(iq[i],raw[i],ik)
        z=q[i].astype(F) @ k[which].T / 16
        weights=np.exp(z-z.max(axis=1,keepdims=True))
        out[i]=(weights/weights.sum(axis=1,keepdims=True)) @ v[which]
    return out


def unpack(codes,scales):
    mag=np.array([0,.5,1,1.5,2,3,4,6],F)
    table=np.r_[mag,-mag]
    nibbles=np.stack([codes%16,codes//16],axis=-1)
    return np.ldexp(table[nibbles].reshape(len(scales),-1,32),scales.astype(I)[:,:,None]-127).reshape(len(scales),-1)


def routed(x,ids,gains,load):
    result=np.zeros((len(x),768),F)
    for r in range(len(x)):
        for i,e in enumerate(ids[r]):
            w1,s1,w2,s2=load(e)
            mid=activate(unpack(w1,s1) @ x[r].astype(F))
            result[r]+=gains[r,i]*(unpack(w2,s2) @ mid.astype(F))
    return result.astype(H)


class Forward:
    ranks: list[Rank]
    out: Path

    def save(self,op,**fields):
        np.savez(self.out/op,**fields)

    def mixer(self,i,x):
        p=f"layers.{i}.attention."
        outputs=[]
        for r,w in enumerate(self.ranks):
            if i!=5:
                a=np.concatenate([w.linear(p+key,x) for key in ("wq","wk","wv","wo_gate","w_decay","w_beta")],1)
                taps=np.concatenate([w.get(p+c+"_conv1d.weight") for c in "qkv"]).reshape(-1,4)
                args=dict(projected=a,taps=taps,decay=w.get(p+"decay.A_log"),bias=w.get(p+"decay.dt_bias"),
                          norm=w.get(p+"o_norm.weight"))
                y,state,tail=gdp(**args)
                if i==0 and r==0:
                    self.save("state_gdp",**args,output=y,state=state,tail=tail)
                    self.gdp_output,self.gdp_state=y,state[len(x)]
            else:
                ind=p+"indexer."
                q=w.linear(p+"wq",x).reshape(-1,4,256)
                kv=np.concatenate([w.linear(p+t,x) for t in ("wk","wv")],1)
                raw=np.concatenate([w.linear(ind+t,x) for t in ("wk","weights_proj")],1)
                norms={name+suffix:w.get(ind+key+"."+s) for name,key in [("q","q_input_norm"),("k","k_norm")]
                       for suffix,s in [("w","weight"),("b","bias")]}
                normalized=ln(x,norms["qw"],norms["qb"])
                iq=w.linear(ind+"wq_b",normalized).reshape(-1,4,128)
                ik=ln(raw[:,:128],norms["kw"],norms["kb"])
                cache=np.concatenate([kv,ik],1)
                y=attend(q,iq,raw,cache,np.arange(len(x)))
                if r==0:
                    self.save("attention_index_keys",input=x,kv=kv,raw=raw,**norms,normalized=normalized,cache=cache)
                    self.save("attention_sparse_mqa",q=q,iq=iq,raw=raw,cache=cache,output=y)
                    self.dsa_output=y
            outputs.append(w.linear(p+"wo",y.reshape(len(x),-1)))
        return np.sum(outputs,axis=0,dtype=F).astype(H)

    def ffn(self,p,x):
        result=[]
        for r,w in enumerate(self.ranks):
            z=w.linear(p+".w1",x)
            mid=activate(z)
            if r==0 and "ffn" in p:
                self.save("experts_squared",input=z,hidden=mid)
            result.append(w.linear(p+".w2",mid))
        return np.sum(result,axis=0,dtype=F).astype(H)

    def experts(self,shortcut):
        p="layers.5."
        w=self.ranks[0]
        gate=w.get(p+"gate.weight").reshape(512,3072)
        bias=w.get(p+"router_biases",F)
        s=sig(shortcut.astype(F)@gate.astype(F).T)
        ids=np.argsort(-(s+bias),axis=1,kind="stable")[:,:10].astype(I)
        gains=np.take_along_axis(s,ids,1)
        gains*=F(3.16)/gains.sum(1,keepdims=True)
        self.chosen,self.gains=ids,gains
        self.save("experts_choose_ten",shortcut=shortcut,gate=gate,bias=bias,ids=ids,gains=gains)
        x=w.linear(p+"routed_expert_down_proj",shortcut)
        partial=[]
        for r,rank in enumerate(self.ranks):
            def load(e):
                return tuple(rank.get(f"{p}experts.{e}.w{j}.{n}",np.uint8).reshape(d,-1)
                             for j,d in ((1,1024),(2,768)) for n in ("weight","weight_scale"))
            partial.append(routed(x,ids,gains,load))
            if r==0:
                active=np.unique(ids)
                packed=zip(*(load(e) for e in active),strict=True)
                self.save("experts_latent",x=x,ids=ids,gains=gains,active=active,output=partial[0],
                          **{k:np.stack(v) for k,v in zip(("w1","s1","w2","s2"),packed,strict=True)})
        combined=np.sum(partial,axis=0,dtype=F).astype(H)
        self.combined=combined
        return w.linear(p+"routed_expert_up_proj",rms(combined,w.get(p+"routed_expert_norm.weight")))

class Check(Forward):
    def __init__(self,root:Path,output:Path):
        self.ranks=[Rank(root/"active",r) for r in range(4)]
        self.hf=root/"hf"
        self.out=output
        self.out.mkdir()

    def run(self):
        w=self.ranks[0]
        for i in range(7):
            data=np.load(self.hf/f"layer{i}.npz")
            wide=data["before"].astype(H)
            part="ffn" if i in (1,3,6) else "attention"
            p=f"layers.{min(i,5)}."
            key=p+part+"_connection."
            weights=dict(read=w.get(key+"reader.read_logit"),norm=w.get(p+part+"_norm.weight"))
            x=read(wide,**weights)
            if i==0:
                self.save("state_triple",input=wide[:,0],wide=wide)
                self.save("state_read_three",wide=wide,**weights,output=x)
            if i==5:
                shortcut=read(wide,w.get(p+"shortcut_moe_reader.read_logit"),w.get(p+"shortcut_moe_pre_norm.weight"))
            if i==6:
                routed_output=self.experts(shortcut)
                update=self.ffn(p+"shared_experts",x)
            else:
                routed_output=None
                update=self.ffn(p+"ffn.ffn",x) if part=="ffn" else self.mixer(i,x)
            args=dict(write=w.get(key+"writer.write_logit"),retention=w.get(key+"writer.discount.retention_logit"),
                      update=update)
            after=write(wide,**args,routed=routed_output)
            if i==6:
                self.save("state_write_three",input=wide,**args,routed=routed_output,wide=after)
            rows(f"layer {i} {part} update",update.astype(F)+(0 if routed_output is None else routed_output),data["y"])
            rows(f"layer {i} residual",after,data["after"])


        ref=np.load(self.hf/"gdp.npz")
        rows("GDP output",self.gdp_output,ref["output"][:,:384].reshape(len(self.gdp_output),6,64))
        rows("GDP state",self.gdp_state,ref["state"][:6])
        rows("DSA heads",self.dsa_output,np.load(self.hf/"dsa.npz")["output"][:,:4])
        ref=np.load(self.hf/"experts.npz")
        np.testing.assert_array_equal(self.chosen,ref["ids"])
        rows("router gains",self.gains,ref["gains"])
        rows("latent sum",self.combined,ref["combined"])


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    Check(args.root,args.output).run()
