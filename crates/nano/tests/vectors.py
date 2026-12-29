# SPDX-License-Identifier: Apache-2.0
"""Make all kernel witnesses from a four-rank pack. Only NumPy is required."""
import sys
from pathlib import Path
import numpy as np
from proof import Forward, F, H, I, read, write
from cut import Image, prepare


class Vectors(Forward):
    def __init__(self,source:Path,root:Path):
        self.ranks=[Image(source,r) for r in range(4)]
        self.out=root/"vectors"
        self.out.mkdir()
        self.root=root

    def run(self):
        w=self.ranks[0]
        ids=np.array([2599,9056,1398,10188,1460],I)
        embed=w.get("tok_embeddings.weight").reshape(-1,3072)[ids]
        wide=np.repeat(embed[:,None],3,axis=1)
        self.save("state_triple",input=embed,wide=wide)
        for i in range(7):
            p=f"layers.{min(i,5)}."
            name="ffn" if i in (1,3,6) else "attention"
            key=p+name+"_connection."
            reader=w.get(key+"reader.read_logit")
            norm=w.get(p+name+"_norm.weight")
            x=read(wide,reader,norm)
            if i==0:
                self.save("state_read_three",wide=wide,read=reader,norm=norm,output=x)
            if i==5:
                shortcut=read(wide,w.get(p+"shortcut_moe_reader.read_logit"),w.get(p+"shortcut_moe_pre_norm.weight"))
            route=self.experts(shortcut) if i==6 else None
            if name=="ffn":
                update=self.ffn(p+("shared_experts" if i==6 else "ffn.ffn"),x)
            else:
                update=self.mixer(i,x)
            args=dict(write=w.get(key+"writer.write_logit"),retention=w.get(key+"writer.discount.retention_logit"),update=update)
            after=write(wide,**args,routed=route)
            if i==6:
                self.save("state_write_three",input=wide,**args,routed=route,wide=after)
            wide=after
        hidden=read(wide,w.get("wide_residual_readout.read_logit"),w.get("norm.weight"))
        (self.root/"hf").mkdir()
        np.savez(self.root/"hf/final",ids=ids,hidden=hidden)
        np.savez(self.root/"draft_pair",embedding=embed[1:],hidden=hidden[:-1],joined=np.hstack([embed[1:],hidden[:-1]]))
        scores=[]
        for rank in self.ranks:
            matrix=rank.get("output.weight").reshape(-1,3072)
            scores.extend(hidden.astype(F)@piece.astype(F).T for piece in np.split(matrix,16))
        logits=np.hstack(scores).reshape(len(ids),4096,64)
        assert np.isfinite(logits).all()
        chosen=logits.argmax(2).astype("<u4")+np.arange(4096,dtype="<u4")*64
        offers=(logits.max(2).view("<u4").astype("<u8")<<32)|chosen
        best=logits.reshape(len(ids),-1).argmax(1).astype(I)
        np.savez(self.root/"head_winner",input=hidden,offers=np.stack(np.split(offers,4,axis=1)),best=best)
        print("First seven positions, winners",best.tolist(),flush=True)


if __name__=="__main__":
    source,root=map(Path,sys.argv[1:])
    root.mkdir()
    Vectors(source,root).run()
    prepare(source,root/"cuts.npz")
