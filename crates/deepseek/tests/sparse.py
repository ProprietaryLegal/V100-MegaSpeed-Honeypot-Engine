# SPDX-License-Identifier: Apache-2.0
"""Stress the two selection limits using 1214's own embeddings and indexers.
Run with the same three arguments as reference.py. Only public text is used.
"""
import sys
import torch
import reference as oracle
from reference import args, ref
from selection import shortlist

# One partial block beyond 2048 full ones would exclude only a single
# block. Give both levels enough competition to expose missing filtering.
length = 24579
args.max_seq_len = length + 5


@torch.inference_mode()
def check():
    vocab = oracle.Vocabulary().backend_tokenizer
    public = ("We the People of the United States, in Order to form a more perfect Union, "
              "establish Justice, insure domestic Tranquility, provide for the common defence, "
              "promote the general Welfare, and secure the Blessings of Liberty to ourselves and "
              "our Posterity, do ordain and establish this Constitution for the United States of America. ")
    tokens = vocab.encode(public * (length//32), add_special_tokens=False).ids[:length]
    assert len(tokens) == length
    unique, inverse = torch.tensor(tokens).unique(return_inverse=True)
    # This is an operator test. Project the real embedding for each distinct
    # word once, then rotate every occurrence at its own absolute position.
    x = oracle.get("embed.weight")[unique][None]
    first = oracle.block(20).attn
    index = first.indexer
    index.freqs_cis = first.freqs_cis
    latent = first.compressor(x, 0)
    keys = index.k_norm(index.wk(latent))[:, inverse]
    ref.apply_rotary_emb(keys[..., -64:], first.freqs_cis[:length])
    ref.fp4_act_quant(keys, 32, True)
    index.k_cache[:, :length] = keys
    blocks = None
    for i, a in [(20, first), (24, oracle.block(24).attn)]:
        index = a.indexer
        index.freqs_cis = a.freqs_cis
        row = x[:, inverse[-1:]]
        low = a.q_norm(a.wq_a(row))
        z = latent[:, inverse[-1:]] if i == 20 else None
        want = index(row, low, z, length-1, 0)[0, 0].long()
        q = index.wq_b(low).view(1, 1, 32, 128)
        ref.apply_rotary_emb(q[..., -64:], a.freqs_cis[length-1:length])
        ref.fp4_act_quant(q, 32, True)
        gains = index.weights_proj(row)[0, 0] / 64
        scores = ((q[0, 0] @ keys[0].T).relu()*gains[:, None]).sum(0)
        mask = ref.shared_attn.candidates[0, 0]
        got, blocks = shortlist(scores, i, blocks)
        if i == 20:
            assert len(blocks) == 2048 and (length-1)//8 in blocks
            # When a BF16 score ties across the cutoff, the publisher's
            # topk may return a different id. Check the exact score multiset.
            best = torch.nn.functional.pad(scores, (0, -length%8), value=-torch.inf).view(-1, 8).amax(1)
            best[-1] = torch.inf
            assert torch.equal(best[blocks].sort().values, best[mask[::8]].sort().values)
            blocks = torch.where(mask[::8])[0]
        else:
            assert mask[got].all()
            assert not mask[scores.topk(512).indices].all(), "no competition across the mask"
            if sys.argv[4:] == ["spoil"]:
                got = scores.topk(512).indices.sort().values
        assert len(got)==512 and (got[1:]>got[:-1]).all()
        assert torch.equal(scores[got].sort().values, scores[want].sort().values), "wrong sparse scores"
        assert i == 20 or mask[got].all()
        print("layer", i, "candidates", mask.sum().item(), "of", length,
              "selected", len(got), "ids in common", torch.isin(got,want).sum().item())


check()
