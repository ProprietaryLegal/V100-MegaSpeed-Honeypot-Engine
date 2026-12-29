# SPDX-License-Identifier: Apache-2.0
"""Run in a directory with the program `honeypot` and its kernels; PACK is the 12-layer pack.
Usage: python3 host.py PACK LONG-QUESTIONS CARD [--price]. CARD is the PCI bus ID of a free GPU, as nvidia-smi --query-gpu=pci.bus_id names it.
"""
import json
import pathlib
import statistics
import re
import subprocess
import sys
import tempfile

pack, questions, card, *flags = sys.argv[1:]
assert flags in ([], ["--price"])
tokens = json.loads(pathlib.Path(questions).read_text().splitlines()[4])["prompt"]
starts = [[tokens[0]] + tokens[i:i+3071] for i in [1, 1301, 2701]]
assert len(set(tuple(s) for s in starts)) == 3
assert all(len(s) == 3072 for s in starts)
base = ["./honeypot", "words", pack, "--card", card, "--pass", "512", "--longest", "8192", "--chats", "1"]
small = ["--room", "5357350080", "--windows", "1"]
large = ["--room", "6600000000", "--windows", "8"]
host = ["--host-room", "500000000"]

def run(opts, requests, chats=1, overlap=None):
    free = int(subprocess.check_output(["nvidia-smi","-i",card,"--query-gpu=memory.free","--format=csv,noheader,nounits"]))
    assert free >= 7900, free
    data = "".join(json.dumps(dict(name=str(k),prompt=p,most=n))+"\n" for k,(p,n) in enumerate(requests))
    job = subprocess.run(base[:-1]+[str(chats)]+opts, input=data, capture_output=True, text=True)
    print(job.stderr, file=sys.stderr, flush=True)
    job.check_returncode()
    if overlap:
        counts = re.search(r"(\d+) writes during saves, (\d+) during loads", job.stderr)
        assert counts and int(counts[overlap]) > 0, "no measured overlap"
    replies = [json.loads(line) for line in job.stdout.splitlines()]
    assert [x["name"] for x in replies] == [str(i) for i in range(len(requests))]
    assert all(x["end"]=="length" and len(x["words"])==n for x,(_,n) in zip(replies,requests))
    print("known", [x["known"] for x in replies], "first us", [x["first_us"] for x in replies], flush=True)
    return replies

def answers(replies):
    return [r["words"] for r in replies]

def elapsed(r):
    return (r["all_us"]-r["first_us"])/(len(r["words"])-1)

with tempfile.TemporaryDirectory(dir=".") as folder:
    stored = host + ["--store",folder]
    if flags:
        # Time one-row writes in the same process with and without DMA.
        # A long writer keeps slot 1 while sixteen prompts cycle through slot 2.
        prompts = [tokens[i:i+512] for i in range(1,4800,300)]
        assert len({tuple(p[:16]) for p in prompts}) == 16
        opts = large+stored+["--together","--drafts","0"]
        saved = run(opts, [(tokens[100:116],256)]+[(p,1) for p in prompts], chats=2, overlap=1)
        # A single slot gives each writer time to fetch its successor.
        loaded = run(opts, [(p,32) for p in prompts], overlap=2)
        assert [r["known"] for r in loaded] == [511]*16
        assert [r["words"][0] for r in loaded] == [r["words"][0] for r in saved[1:]]
        print("16 first words equal across restart and changed slot count")
        sys.exit(0)
    prime = [(s,1) for s in starts]
    requests = [(s,32) for s in starts]
    ref = run(large,prime+requests)
    miss = run(small,prime+requests)
    assert all(x["known"] < 3071 for x in miss[3:])
    got = run(small+stored,prime+requests)
    assert answers(got)==answers(miss)==answers(ref)
    assert [x["known"] for x in got[3:]]==[3071]*3
    back = run(small+stored,requests)
    assert answers(back)==answers(ref[3:])
    assert [x["known"] for x in back]==[3071]*3
    print("equal through eviction and restart",flush=True)
    # All three requests are pending. While a writer holds the only slot,
    # the desk can fetch the next start. Compare with the same prompts resident.
    groups=[(s,64) for s in starts]
    plain=run(large,prime+groups*2)[3:]
    busy=run(large+stored+["--together"],groups*2,overlap=2)
    assert answers(plain)==answers(busy)
    for name,r in [("plain",plain),("busy",busy)]:
        print(name, "writer us/word", [round(elapsed(x)) for x in r],flush=True)
    a,b=[statistics.mean(map(elapsed,r)) for r in (plain,busy)]
    print(f"writing us/word, resident {a:.2f}, with copies {b:.2f}, change {100*(b/a-1):+.2f}%",flush=True)
    # Only time the first reply. The words door drains streams in request order.
    # Reading and saving the other prompts can overlap the first chat's writes.
    pair = [(tokens[100:116],128)] + [(p[:512],1) for p in starts]
    cold = [run(large+opt+["--together"], pair, chats=2, overlap=1 if opt else None) for opt in ([],host)]
    assert answers(cold[0])==answers(cold[1])
    a,b=[elapsed(r[0]) for r in cold]
    print(f"writer including three reads us/word, plain {a:.2f}, saving {b:.2f}, change {100*(b/a-1):+.2f}%",flush=True)
    path=pathlib.Path(folder)/"honeypot.pages"
    with path.open("r+b") as f:
        f.seek(-1,2)
        byte=f.read(1)
        f.seek(-1,2)
        f.write(bytes([byte[0]^1]))
    damaged=subprocess.run(base+small+stored,input="",capture_output=True,text=True)
    assert damaged.returncode and "CRC32C mismatch" in damaged.stderr,damaged.stderr
    print("spoiled checkpoint rejected",flush=True)
