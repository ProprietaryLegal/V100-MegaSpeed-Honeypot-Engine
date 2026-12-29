# SPDX-License-Identifier: Apache-2.0
"""Mistral checkpoint in FP32. Compose actual Transformers operators for Nano."""
import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from transformers.integrations.mxfp4 import convert_moe_packed_tensors
from transformers.models.deepseek_v32.modeling_deepseek_v32 import select_topk_indices
from transformers.models.mistral.modeling_mistral import MistralRMSNorm, eager_attention_forward
from transformers.models.qwen3_next.modeling_qwen3_next import torch_recurrent_gated_delta_rule

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "text/tests/witness"))
from words import nano

Tensor = torch.Tensor


class Model:
    def __init__(self, path: Path, out: Path | None):
        self.params = json.loads((path / "params.json").read_bytes())
        self.files = json.loads((path / "consolidated.safetensors.index.json").read_bytes())["weight_map"]
        self.shards = {f: safe_open(path / f, framework="pt", device="cpu") for f in set(self.files.values())}
        self.out = out
        self.cache: dict[int | str, tuple[Tensor, ...]] = {}

    def tensor(self, name: str) -> Tensor:
        return self.shards[self.files[name]].get_tensor(name)

    def capture(self, name: str, **values: Tensor) -> None:
        if self.out is not None:
            np.savez(self.out / name, **{k: x.numpy() for k, x in values.items()})

    def lin(self, name: str, x: Tensor) -> Tensor:
        return F.linear(x, self.tensor(name + ".weight").float())

    def rms(self, name: str, x: Tensor) -> Tensor:
        layer = MistralRMSNorm(x.size(-1), self.params["norm_eps"])
        layer.weight.copy_(self.tensor(name + ".weight"))
        return layer(x)

    def read(self, name: str, wide: Tensor, norm: str) -> Tensor:
        gains = self.tensor(name + ".read_logit").float().sigmoid()
        return self.rms(norm, torch.einsum("j,rjk->rk", gains, wide))

    def write(self, name: str, wide: Tensor, y: Tensor) -> Tensor:
        write = self.tensor(name + ".writer.write_logit").float()
        retain = self.tensor(name + ".writer.discount.retention_logit").float()
        keep = 1 - self.params["residual"]["wide_residual"]["retention"]["max_forget"] * (-retain).sigmoid()
        return wide * keep[:, None] + 2 * write.sigmoid()[:, None] * y[:, None]

    def gdp(self, i: int, x: Tensor) -> Tensor:
        name = f"layers.{i}.attention."
        q, k, v, z, a, b = [self.lin(name + w, x) for w in ("wq", "wk", "wv", "wo_gate", "w_decay", "w_beta")]
        raw = torch.cat((q,k,v), -1)
        taps = torch.cat([self.tensor(name + w + "_conv1d.weight") for w in "qkv"]).float()
        past = self.cache[i][0] if i in self.cache else raw.new_zeros(3, raw.size(1))
        history = torch.cat((past,raw))
        conv = F.silu(F.conv1d(history.T[None], taps[:,None], groups=len(taps))[0].T)
        qc,kc,vc = conv.split([3072,9216,4608], -1)
        g = -self.tensor(name + "decay.A_log").float().exp() * F.softplus(a+self.tensor(name+"decay.dt_bias").float())
        # Flatten (time, correction) into three HF delta updates. Decay only
        # on the first update. Read only on the third.
        g = F.pad(g[:,None], (0,0,0,2)).flatten(0,1)
        y, state = torch_recurrent_gated_delta_rule(
            qc.reshape(1,-1,24,128).repeat_interleave(3,1),
            kc.reshape(-1,24,3,128).transpose(1,2).reshape(1,-1,24,128),
            vc.reshape(-1,24,3,64).transpose(1,2).reshape(1,-1,24,64),
            g[None], b.sigmoid().reshape(-1,24,3).transpose(1,2).reshape(1,-1,24),
            initial_state=self.cache[i][1] if i in self.cache else None,
            output_final_state=True, use_qk_l2norm_in_kernel=True)
        self.cache[i] = history[-3:].clone(), state
        u = y[0,2::3]*F.silu(z.view(-1,24,64))
        normal = F.rms_norm(u,(64,),eps=self.params["norm_eps"]).flatten(1)*self.tensor(name+"o_norm.weight").float()
        if i == 0:
            self.capture("gdp", projected=torch.cat([raw,z,a,b],1), output=normal, state=state[0], tail=history[-3:])
        return self.lin(name+"wo",normal)

    def indexed(self, i: int | str, x: Tensor) -> Tensor:
        prefix = f"layers.{i}." if isinstance(i,int) else i
        name = prefix + "attention."
        config = self.params if isinstance(i,int) else self.params["mtp"]
        ind = name + "indexer."

        def ln(key: str, inp: Tensor) -> Tensor:
            return F.layer_norm(inp,(inp.size(-1),),self.tensor(ind+key+".weight").float(),
                                self.tensor(ind+key+".bias").float(), config["dsa"]["norm_eps"])

        q = self.lin(name+"wq",x).view(-1,16,256)
        k,v = (self.lin(name+w,x) for w in ["wk","wv"])
        raw = self.lin(ind+"wk",x)
        ik = ln("k_norm",raw)
        norm = ln("q_input_norm",x)
        iq = self.lin(ind+"wq_b",norm).view(-1,4,128)
        weight = self.lin(ind+"weights_proj",x)
        if i in self.cache:
            k,v,ik = [torch.cat([old,new]) for old,new in zip(self.cache[i],(k,v,ik),strict=True)]
        self.cache[i] = k,v,ik
        dots = torch.einsum("rhd,td->rht",iq,ik).relu()
        score = (dots * weight[:,:,None]).sum(1) / (512**.5)
        future = torch.ones_like(score,dtype=torch.bool).triu(1+len(k)-len(x))
        picks = select_topk_indices(score.masked_fill(future,-torch.inf),2048,deterministic=True)
        mask = x.new_full((len(x),len(k)+1),-torch.inf)
        mask.scatter_(1,picks+1,0.)
        output,_ = eager_attention_forward(SimpleNamespace(num_key_value_groups=16, training=False),
                                            q.transpose(0,1)[None],k[None,None],v[None,None],
                                            mask[None,None,:,1:],scaling=1/16)
        if i == 5:
            self.capture("dsa",q=q,k=k,v=v,raw=raw,weight=weight,normalized=norm,ik=ik,iq=iq,
                         output=output[0],picks=picks)
        return self.lin(name+"wo",output[0].flatten(1))

    def expert(self, name: str) -> Tensor:
        scale = self.tensor(name+".weight_scale")
        codes = self.tensor(name+".weight").reshape(1,*scale.shape,16)
        return convert_moe_packed_tensors(codes,scale[None],dtype=torch.float32)[0]

    def activate(self,x: Tensor) -> Tensor:
        scale=self.params["squared_relu_tanh_clamp_scale"]
        return torch.relu(scale*torch.tanh(x/scale)).square()

    def moe(self, p: str, shortcut: Tensor, x: Tensor) -> Tensor:
        cfg = self.params["moe"]
        latent = self.lin(p+"routed_expert_down_proj", shortcut)
        scores = self.lin(p+"gate",shortcut).sigmoid()
        ids = torch.argsort(scores+self.tensor(p+"router_biases"),dim=-1,descending=True,stable=True)[:,:10]
        gains = scores.gather(1,ids)
        gains = cfg["routed_scale"]*gains/gains.sum(1,keepdim=True)
        choices = latent.new_empty(len(x),10,768)
        for e in ids.unique().tolist():
            prefix = f"{p}experts.{e}."
            r,j = (ids==e).nonzero(as_tuple=True)
            hidden = self.activate(latent[r] @ self.expert(prefix+"w1"))
            choices[r,j] = hidden @ self.expert(prefix+"w2")
        combined = (choices*gains[:,:,None]).sum(1)
        routed = self.lin(p+"routed_expert_up_proj",self.rms(p+"routed_expert_norm",combined))
        shared = self.lin(p+"shared_experts.w2",self.activate(self.lin(p+"shared_experts.w1",x)))
        if p == "layers.5.":
            self.capture("experts",shortcut=shortcut,ids=ids,gains=gains,latent=latent,
                         combined=combined,routed=routed,shared=shared)
        return routed+shared

    def draft(self, words: list[int], previous: Tensor) -> tuple[Tensor,Tensor,Tensor]:
        p = "mtp_layers.0."
        embedding = self.tensor("tok_embeddings.weight")[words].float()
        pair = torch.cat([self.rms("mtp_norm_e",embedding),self.rms("mtp_norm_h",previous)],-1)
        start = self.lin("mtp_linear",pair)
        shortcut = self.rms(p+"shortcut_moe_pre_norm",start)
        mixed = start+self.indexed(p,self.rms(p+"attention_norm",start))
        hidden = mixed+self.moe(p,shortcut,self.rms(p+"ffn_norm",mixed))
        return start,mixed,self.rms("mtp_norm",hidden)

    def run(self, ids: list[int], end: int) -> Tensor:
        row = self.tensor("tok_embeddings.weight")[ids].float()
        wide = row[:,None].expand(-1,3,-1)
        pattern = self.params["hybrid_layer_pattern"]
        for i,code in enumerate(pattern[:end]):
            if code=="E":
                continue
            prefix = f"layers.{i}."
            if code=="-":
                layer = prefix+"ffn_connection"
                x = self.read(layer+".reader",wide,prefix+"ffn_norm")
                y = self.lin(prefix+"ffn.ffn.w2",self.activate(self.lin(prefix+"ffn.ffn.w1",x)))
            else:
                layer = prefix+"attention_connection"
                x = self.read(layer+".reader",wide,prefix+"attention_norm")
                y = self.gdp(i,x) if code=="M" else self.indexed(i,x)
            before = wide
            wide = self.write(layer,wide,y)
            self.capture(f"layer{i}",before=before,x=x,y=y,after=wide)
            if pattern[i+1:i+2]=="E":
                shortcut = self.read(prefix+"shortcut_moe_reader",before,prefix+"shortcut_moe_pre_norm")
                layer = prefix+"ffn_connection"
                x = self.read(layer+".reader",wide,prefix+"ffn_norm")
                y = self.moe(prefix,shortcut,x)
                before = wide
                wide = self.write(layer,wide,y)
                self.capture(f"layer{i+1}",before=before,x=x,y=y,after=wide)
        return self.read("wide_residual_readout",wide,"norm")


@torch.inference_mode()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("source",type=Path)
    ap.add_argument("output",type=Path)
    ap.add_argument("--generate",action="store_true")
    args = ap.parse_args()
    encode, _, decode, _, _ = nano(args.source/"tekken.json")
    prompt = "The capital of France is"
    ids = encode(prompt)
    args.output.mkdir()
    print(prompt,ids,flush=True)
    model = Model(args.source,None if args.generate else args.output)
    if not args.generate:
        assert len(ids) <= 8
        hidden = model.run(ids,7)
        model.capture("final",hidden=hidden,ids=torch.tensor(ids))
        return
    result = []
    for _ in range(32):
        h=model.run(ids,72)
        head=model.tensor("output.weight")
        scores=torch.cat([F.linear(h[-1],w.float()) for w in head.split(8192)])
        assert torch.isfinite(scores).all()
        word=int(scores.argmax())
        if not result:
            np.savez(args.output/"target.npz",words=ids[1:]+[word],hidden=h.numpy())
        result.append(word)
        print(len(result),word,decode(result,False),flush=True)
        ids=[word]
    (args.output/"answer.json").write_text(json.dumps(result)+"\n")


if __name__ == "__main__":
    main()
