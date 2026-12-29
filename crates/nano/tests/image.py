# SPDX-License-Identifier: Apache-2.0
"""Check actual HPK offsets and data against the independently judged rank slices."""
import argparse
import json
from pathlib import Path

def check(hpk:Path,validated:Path,spoil:bool)->None:
    with hpk.open("rb") as src:
        prefix=src.read(24)
        assert prefix[:8]==b"HONEYPK\0"
        size=int.from_bytes(prefix[12:16],"little")
        head=json.loads(src.read(size))
        block=2**21
        start=((size+24+block-1)//block)*block
        assert head["cards"]==4 and head["data_bytes"]==15_296_626_688
        assert hpk.stat().st_size==start+head["data_bytes"]
        rank=head["rank"]
        assert hpk.stem==f"rank{rank}"
        keys={w["name"]:w for w in head["tensors"]}
        assert len(keys)==len(head["tensors"])==60_473
        planes=json.loads((validated/f"rank{rank}.json").read_bytes())
        verified=0
        with (validated/f"rank{rank}.bin").open("rb") as truth:
            for p in planes:
                target=keys[p["name"]]
                assert target["bytes"]==p["bytes"] and target["offset"]%256==0
                # Wrong address only in the negative test. Never change the file.
                shift=int(spoil and target["name"]=="layers.0.attention.wq.weight")
                src.seek(start+target["offset"]+shift)
                assert p["start"]==truth.tell()
                wanted=truth.read(p["bytes"])
                assert len(wanted)==p["bytes"] and wanted==src.read(len(wanted)),p["name"]
                verified+=len(wanted)
        print(hpk.name,len(planes),"planes",verified,"bytes matched",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("validated",type=Path)
    parser.add_argument("hpk",nargs="+",type=Path)
    parser.add_argument("--spoil",action="store_true")
    args=parser.parse_args()
    for path in args.hpk:
        check(path,args.validated,args.spoil)
