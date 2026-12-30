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
common = ["--pass", "512", "--longest", "8192"]
program = ["./honeypot", "words", pack, "--card", card, *common]
host = ["--host-room", "500000000"]
PAGE = 49152 # bytes of a common page: three layers, keys and values

def room(pages, windows, chats=1):
    """So many pages for chats beside what the program takes of the card, which it says itself."""
    says = subprocess.run(["./honeypot", "check", pack, *common, "--chats", str(chats), "--windows", str(windows), "--room", "1000000000"], capture_output=True, text=True).stderr
    taken = int(re.search(r"(\d+) are needed before a chat has a page", says)[1])
    return ["--room", str(taken + pages * PAGE), "--windows", str(windows)]

small = room(524, 1)
large = room(3000, 8)

# What the program counts when it ends: writes beside a save and beside a load, reads beside a save and beside a load.
SAVING = 1
LOADING = 2

def execute(opts, requests, chats=1):
    data = "".join(json.dumps(dict(name=str(k),prompt=p,most=n))+"\n" for k,(p,n) in enumerate(requests))
    job = subprocess.run(program+["--chats", str(chats)]+opts, input=data, capture_output=True, text=True)
    print(job.stderr, file=sys.stderr, flush=True)
    job.check_returncode()
    replies = [json.loads(line) for line in job.stdout.splitlines()]
    assert [x["name"] for x in replies] == [str(i) for i in range(len(requests))]
    assert all(x["end"]=="length" and len(x["words"])==n for x,(_,n) in zip(replies,requests))
    print("known", [x["known"] for x in replies], "first us", [x["first_us"] for x in replies], flush=True)
    return replies, job.stderr

def run(opts, requests, chats=1):
    return execute(opts, requests, chats)[0]

def during(opts, requests, column, chats=1, *, require_read=False):
    replies, log = execute(opts, requests, chats)
    counts = re.search(r"(\d+) writes during saves, (\d+) during loads, (\d+) reads during saves, (\d+) during loads", log)
    assert counts, "missing overlap counters"
    writes, reads = int(counts[column]), int(counts[column + 2])
    assert reads + writes > 0, "no measured overlap"
    if require_read:
        assert reads > 0, "no read during the transfer"
    elif writes == 0:
        direction = "saves" if column == SAVING else "loads"
        print(f"INCONCLUSIVE writer cost during {direction}. Only reads overlapped.", flush=True)
    return replies, writes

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
        opts = room(3000, 8, 2)+stored+["--together","--drafts","0"]
        saved, _ = during(opts, [(tokens[100:116],256)]+[(p,1) for p in prompts], SAVING, chats=2)
        # A single slot: each fetches its successor while its own last word is read.
        loaded, _ = during(opts, [(p,32) for p in prompts], LOADING)
        assert [r["known"] for r in loaded] == [511]*16
        assert [r["words"][0] for r in loaded] == [r["words"][0] for r in saved[1:]]
        print("16 first words equal across restart and changed slot count")
        sys.exit(0)
    prime = [(s,1) for s in starts]
    requests = [(s,32) for s in starts]
    # Each fresh read and save starts at row zero. Prime each resident in its
    # own process too. Sharing even the first token changes the 512-row cuts.
    resident = [run(large, [(s,1),(s,32),(s,64),(s,64)]) for s in starts]
    assert all([r["known"] for r in group] == [0,3071,3071,3071] for group in resident)
    ref = [group[k] for k in (0,1) for group in resident]
    miss = run(small,prime+requests)
    assert all(x["known"] == 0 for x in miss)
    got = run(small+stored,prime+requests)
    assert all(x["known"] == 0 for x in got[:3])
    assert answers(got)==answers(miss)==answers(ref)
    assert [x["known"] for x in got[3:]]==[3071]*3
    back = run(small+stored,requests)
    assert answers(back)==answers(ref[3:])
    assert [x["known"] for x in back]==[3071]*3
    print("equal through eviction and restart",flush=True)
    # A long prompt is read in nine passes, and the conversation behind it in line lies on the host. It is fetched beside one of them, and both say what they say alone.
    two = [([tokens[0]]+tokens[1200:5700],16),(starts[0],32)]
    alone = run(large,two)
    beside, _ = during(room(600,3,2)+stored+["--together"],two,LOADING,chats=2,require_read=True)
    assert answers(beside)==answers(alone)
    assert beside[1]["known"]==3071
    print("fetched beside a long prompt, equal words",flush=True)
    # All three requests are pending. While a writer holds the only slot,
    # the desk can fetch the next start. Compare with the same prompts resident.
    groups=[(s,64) for s in starts]
    plain=[group[k] for k in (2,3) for group in resident]
    busy, writes = during(large+stored+["--together"],groups*2,LOADING)
    assert answers(plain)==answers(busy)
    assert [r["known"] for r in busy] == [3071]*6
    if writes:
        a,b=[statistics.mean(map(elapsed,r)) for r in (plain,busy)]
        print(f"writing us/word, resident {a:.2f}, with copies {b:.2f}, change {100*(b/a-1):+.2f}%",flush=True)
    # Only time the first reply. The words door drains streams in request order.
    # Reading and saving the other prompts can overlap the first chat's writes.
    pair = [(tokens[100:116],128)] + [(p[:512],1) for p in starts]
    cold = run(large+["--together"], pair, chats=2)
    saving, writes = during(large+host+["--together"], pair, SAVING, chats=2)
    assert answers(cold)==answers(saving)
    if writes:
        a,b=elapsed(cold[0]),elapsed(saving[0])
        print(f"writer including three reads us/word, plain {a:.2f}, saving {b:.2f}, change {100*(b/a-1):+.2f}%",flush=True)
    path=pathlib.Path(folder)/"honeypot.pages"
    with path.open("r+b") as f:
        f.seek(-1,2)
        byte=f.read(1)
        f.seek(-1,2)
        f.write(bytes([byte[0]^1]))
    damaged=subprocess.run(program+["--chats","1"]+small+stored,input="",capture_output=True,text=True)
    assert damaged.returncode and "CRC32C mismatch" in damaged.stderr,damaged.stderr
    print("spoiled checkpoint rejected",flush=True)
