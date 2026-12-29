# SPDX-License-Identifier: Apache-2.0
"""Uncapped head and MTP input vectors from the public prompt."""
import argparse
import json
from pathlib import Path
import numpy as np
from weights import metadata

parser = argparse.ArgumentParser()
parser.add_argument("model", type=Path)
parser.add_argument("root", type=Path)
args = parser.parse_args()
t = args.root
indices = json.loads((args.model / "consolidated.safetensors.index.json").read_bytes())["weight_map"]
file = args.model / indices["output.weight"]
base, tensors = metadata(file)
head = tensors["output.weight"]
assert head["dtype"] == "BF16"
weights = np.memmap(file, dtype="<u2", mode="r", shape=tuple(head["shape"]), offset=base+head["data_offsets"][0])
hidden = np.load(t/"hf/final.npz")["hidden"].astype(np.float16)
embed = np.load(t/"hf/layer0.npz")["before"][:,0].astype(np.float16)
assert np.isfinite(hidden).all()
np.savez(t/"draft_pair",embedding=embed[1:],hidden=hidden[:-1],joined=np.hstack([embed[1:],hidden[:-1]]))
scores = []
for group in np.split(weights,64):
    rows = (group.astype("<u4") << 16).view("<f4").astype("<f2")
    scores.append(hidden.astype("<f4") @ rows.astype("<f4").T)
logits = np.hstack(scores).reshape(len(hidden),4096,64)
ids = logits.argmax(2).astype("<u4") + np.arange(4096,dtype="<u4")*64
offers = (logits.max(2).view("<u4").astype("<u8") << 32) | ids
np.savez(t/"head_winner",input=hidden,offers=np.stack(np.split(offers,4,axis=1)),
         best=logits.reshape(len(hidden),-1).argmax(1).astype("<i4"))
print("Projection over all 262144 columns complete")
