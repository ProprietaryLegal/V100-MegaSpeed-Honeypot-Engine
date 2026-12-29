# SPDX-License-Identifier: Apache-2.0
"""Read the installed 1214 GGUF directly. Keep all Q8 and Q5 codes."""
from pathlib import Path
import struct

def tensors(path):
    assert Path(path).stat().st_size == 7474911680
    with open(path,"rb") as f:
        def num(fmt="Q"):
            return struct.unpack("<"+fmt, f.read(struct.calcsize("<"+fmt)))[0]

        def string():
            return f.read(num()).decode()

        def skip(kind):
            if kind == 8:
                f.seek(num(),1)
            elif kind == 9:
                ty, count = num("I"),num()
                for _ in range(count):
                    skip(ty)
            else:
                f.seek([1,1,2,2,4,4,4,1,None,None,8,8,8][kind],1)
        assert f.read(4)==b"GGUF" and num("I")==3
        count = num()
        alignment = 32
        for _ in range(num()):
            name,kind=string(),num("I")
            if name=="general.alignment":
                assert kind==4
                alignment=num("I")
            else:
                skip(kind)
        entries={}
        for _ in range(count):
            name=string()
            shape=tuple(num() for _ in range(num("I")))
            entries[name]=(shape,num("I"),num())
        start=((f.tell()+alignment-1)//alignment)*alignment
        return {k:(s,ty,start+off) for k,(s,ty,off) in entries.items()}


def pack(source,folder,kit):
    import numpy as np
    import math
    entries = tensors(source)
    lanes = np.arange(32).reshape(4,2,4).transpose(1,0,2).ravel()
    def weight(name,kind):
        shape,ty,off = entries[f"blk.{layer}.attn_{name}.weight"]
        assert ty==kind
        k=shape[0]
        n=math.prod(shape[1:])
        if ty==0:
            return np.memmap(source,offset=off,dtype="<f4",mode="r",shape=(k,))
        group,size=(32,34) if ty==8 else (256,176)
        return np.memmap(source,offset=off,dtype=np.uint8,mode="r",shape=(n,k//group,size))
    def q8(f,w):
        codes=w[:,:,2:].reshape(-1,32,40,4,2,16)
        scale=w[:,:,:2].copy().view("<f2").reshape(-1,32,40,4)
        codes[:,lanes].transpose(0,2,3,4,1,5).tofile(f)
        np.stack([scale,scale],-1)[:,lanes].transpose(0,2,1,3,4).tofile(f)
        if layer==2 and rank==0:
            return codes.view(np.int8).reshape(len(w),160,32)*scale.reshape(len(w),160,1)
    def q5(f,w):
        # Q5_K has eight groups of 32. Rebuild the two six-bit
        # parameters from their split fields before applying d and dmin.
        n,g,_ = w.shape
        dm = w[:,:,:4].copy().view("<f2").astype(np.float32)
        s = w[:,:,4:16]
        a = np.concatenate((s[:,:,:4]&63,(s[:,:,8:]&15)|((s[:,:,:4]>>6)<<4)),2)
        b = np.concatenate((s[:,:,4:8]&63,(s[:,:,8:]>>4)|((s[:,:,4:8]>>6)<<4)),2)
        pair = np.stack([a*dm[:,:,:1],-dm[:,:,1:]*b],-1).astype("<f2")
        low = w[:,:,48:].reshape(n,g,4,32)
        codes = np.stack((low&15,low>>4),3).reshape(n,g,8,32)
        codes |= ((w[:,:,None,16:48]>>np.arange(8,dtype=np.uint8)[:,None])&1)<<4
        assert (pair[...,0]>=0).all() and (pair[...,1]<=0).all()
        if layer==2 and rank==0:
            x=(codes.astype(np.float32)*pair[:,:,:,0,None]+pair[:,:,:,1,None]).reshape(n,-1)
            original = real["qb"] if n==8192 else real["ob"] if n==5120 else real["oa"][:,part:part+1024].T
            y = original.astype(np.float32)
            cosine = (x*y).sum(dtype=np.float64)/np.sqrt((x*x).sum(dtype=np.float64)*(y*y).sum(dtype=np.float64))
            print("Q5 direction",n,cosine)
            assert cosine > .99
        codes = codes.reshape(-1,32,2*g,4,4,4,2)[:,lanes]
        y = codes.swapaxes(-1,-2).reshape(-1,32,2*g,4,16,2)
        ((y[...,0]&15)|(y[...,1]<<4)).transpose(0,2,3,1,4).tofile(f)
        bits=codes.reshape(-1,32,2*g,4,16,2).swapaxes(-1,-2).reshape(-1,32,2*g,4,32)
        np.packbits(bits>>4,-1,bitorder="little").transpose(0,2,1,3,4).tofile(f)
        pair.reshape(-1,32,2*g,4,2)[:,lanes].transpose(0,2,1,3,4).tofile(f)
    folder.mkdir(exist_ok=True)
    real = np.load(kit/"input.npz")
    np.load(kit/"vocabulary.npy",mmap_mode="r").tofile(folder/"head")
    np.load(kit/"residuals.npz")["norm"].tofile(folder/"norm")
    with (folder/"2.compress").open("wb") as f:
        for key in ("pair","cnorm","wk","knorm"):
            real[key].tofile(f)
    for layer in range(3):
        qa,kv=weight("q_a",8),weight("kv",8)
        qb,oa,ob=(weight(k,13) for k in ("q_b","output_a","output_b"))
        for rank in range(4):
            with (folder/f"{layer}.{rank}.latent").open("wb") as f:
                q=q8(f,qa)
                v=q8(f,kv)
                for name in ("q_a_norm","kv_a_norm"):
                    weight(name,0).tofile(f)
                q5(f,qb[rank*8192:(rank+1)*8192])
                assert f.tell()==18193408
                if layer==2 and rank==0:
                    np.savez(folder/"q8.npz",qa=q,kv=v,norm=weight("q_a_norm",0))
            with (folder/f"{layer}.{rank}.out").open("wb") as f:
                weight("sinks",0)[rank*16:(rank+1)*16].tofile(f)
                f.write(bytes(192))
                for part in (rank*2048,rank*2048+1024):
                    q5(f,oa[part:part+1024])
                q5(f,ob[:,rank*8:(rank+1)*8])
                assert f.tell()==14156032
        print("packed GGUF layer",layer)

if __name__=="__main__":
    import sys
    pack(*map(Path,sys.argv[1:]))
