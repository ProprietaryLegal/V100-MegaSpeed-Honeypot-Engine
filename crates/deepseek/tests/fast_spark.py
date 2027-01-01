# SPDX-License-Identifier: Apache-2.0
"""DSpark adapters, published prompt. Arguments DATA LIBS [spoil]."""
from pathlib import Path
from statistics import median
import sys
import numpy as np
from card import Kind
from latent import card, home, put, zero, slots

op = Kind(card, Path(sys.argv[2]), "draft").door
data = np.load(home / "spark.npz")
def meta(start, rows):
    return put(np.array([1,start,0,0,73,4,0,rows],np.int32))

for first, rows, keep in [(0,6,1), (255,5,5), (1044484,4092,4000)]:
    positions = zero(rows,dtype=np.uint64)
    angles = zero(rows,64,dtype=np.float32)
    kept = zero(1,dtype=np.int32)
    clean = put(np.full(4162,-1,np.int32))
    op("spark_stamp", rows=rows, meta=meta(first,rows), following=meta(first+keep,5) if keep<rows else None,
       kept=kept, positions=positions, angles=angles, clear=clean)()
    card.wait()
    assert not clean.get().any() and kept.get()[0] == keep
    np.testing.assert_array_equal(positions.get(),np.arange(first,first+rows))
    theta = np.outer(np.arange(first,first+rows),10000.**(-np.arange(32)/32))
    np.testing.assert_allclose(angles.get(),np.hstack([np.cos(theta),np.sin(theta)]),atol=1e-7)

words = data["words"].astype(np.int32)
for n in range(1,7):
    wanted = min(int(data["kept"]),n)
    tokens = zero(n,dtype=np.uint64)
    logits = put(data["logits"][:n].astype(np.float16))
    start = meta(256,n)
    following = zero(8,dtype=np.int32)
    noise = zero(5,dtype=np.int32)
    report = zero(14,dtype=np.int32)
    op("spark_verify",rows=n,dead=-1,logits=logits,temperature=zero(1,dtype=np.float32),
       key=zero(1,dtype=np.uint64),positions=put(np.arange(256,256+n,dtype=np.uint64)),
       drafts=put(words[:n]),scratch=zero(n,64,2,dtype=np.int32),arrived=zero(1,dtype=np.int32),
       tokens=tokens,kept=kept)()
    op("spark_confirm",rows=n,meta=start,kept=kept,tokens=tokens,report=report,following=following,noise=noise)()
    card.wait()
    expected = np.full(14,-1,np.int32)
    expected[:3] = [73,4,wanted]
    expected[3:3+wanted] = data["target"][:wanted]
    if "spoil" in sys.argv:
        expected[2] += 1
    np.testing.assert_array_equal(report.get(),expected)
    np.testing.assert_array_equal(following.get(),[1,256+wanted,0,0,73,4,0,5])
    np.testing.assert_array_equal(noise.get(),[expected[wanted+2]]+[128799]*4)
print("six prefix receipts, positions, turns and clear state match")

# The recorded target and draft inputs have already been collapsed. Four
# identical streams, weighted by 1/4, give exactly that same residual.
rows = np.load(home / "residuals.npz")
matrix = np.load(home / "vocabulary.npy", mmap_mode="r")
if "export" in sys.argv:
    folder = Path(sys.argv[2]) / "cut-planes"
    folder.mkdir(exist_ok=True)
    matrix.tofile(folder / "head")
    rows["norm"].tofile(folder / "norm")
head = put(matrix)

def bf16(x):
    return (x.astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)

# Keep the transpose below the host budget too.
source = np.empty((129280,5120),np.uint16)
for i in range(0,len(source),1024):
    source[i:i+1024] = bf16(matrix[:,i:i+1024].T)
native = put(source)
del source
# A key, 0.7 and 0.05 as floats: spark_flat hands them on. The draws below are greedy and keep every guess.
dice = np.array([0x9abcdef0,0x12345678,0x3f333333,0x3d4ccccd],np.uint32)
for guess in (False,True):
    n = 5 if guess else 6
    wide = put(np.repeat(rows["draft" if guess else "target"][:,None,:],4,axis=1))
    pre = put(np.full((n,4),.25,np.float32))
    norm = rows["final" if guess else "norm"]
    start = meta(3,n)
    noise = put(np.array([words[0]]+[128799]*4,np.int32))
    hidden = zero(n,5120,dtype=np.float32)
    state = zero(16,dtype=np.int32)
    positions = zero(n,dtype=np.uint64)
    x = zero(n,5120)
    trust = zero(10,dtype=np.float32)
    logits = zero(n,129280)
    tokens = zero(n,dtype=np.uint64)
    report = zero(14,dtype=np.int32)
    old_report = zero(14,dtype=np.int32)
    conf = rows["projection"]
    calls = [
        op("spark_flat", rows=n, wide=wide, pre=pre, meta=start, dice=put(dice), anchor=noise if guess else None,
           hidden=hidden, positions=positions, control=state, trust=trust),
        op("spark_head",rows=n,input=hidden,norm=put(norm),projection=put(conf[:5120]) if guess else None,
           output=x,woven=None,trust=trust if guess else None),
        op("spark_logits",rows=n,columns=129280,input=x,matrix=head,output=logits)]
    shared = dict(logits=logits,temperature=zero(1,dtype=np.float32),key=zero(1,dtype=np.uint64),
                  positions=positions,dead=-1,arrived=zero(1,dtype=np.int32),tokens=tokens)
    baseline = dict(wide=wide,pre=pre,head=native,noise=noise,report=old_report,
                    logits=zero(n,129280,dtype=np.float32))
    if guess:
        params = {k:put(data[k]) for k in ("code","bounds","markov","embed","token","error")}
        price = put(np.array([-1],np.float32))
        calls.append(op("spark_chain",**shared,**params,anchor=put(words[:1].astype(np.uint64)),
                        floor=put(np.full(5,-2147483648,np.int32)),best=zero(43,2,dtype=np.int32),
                        flag=zero(2,dtype=np.int32),trust=trust,trust_embed=put(conf[5120:]),
                        row_cost=price))
        confidence = zero(5,dtype=np.float32)
        calls.append(op("spark_note",tokens=tokens,report=report,trust=trust,confidence=confidence))
        planes = np.concatenate([bf16(norm),bf16(data["embed"]).ravel(),data["markov"].view(np.uint16).ravel(),bf16(conf)])
        old = op("markov",**baseline,span=planes.nbytes,matrix=put(planes),confidence=zero(5,dtype=np.float32))
    else:
        calls.append(op("spark_verify",**shared,rows=n,drafts=put(words),scratch=zero(n,64,2,dtype=np.int32),kept=kept))
        calls.append(op("spark_confirm",rows=n,meta=start,kept=kept,tokens=tokens,report=report,following=following,noise=noise))
        old = op("verify",**baseline,rows=n,meta=start,words=put(words),norm=put(bf16(norm)),next=following)

    def fast():
        for call in calls:
            call()
    times = {old: [],fast: []}
    for pair in ((old,fast),(fast,old))*2:
        for fn in pair:
            times[fn].append(card.microseconds(fn,1))
    control = np.zeros(16,np.uint32)
    control[0] = words[0] if guess else 0
    control[2:6] = dice
    control[6:11] = 0x80000000
    np.testing.assert_array_equal(state.get().view(np.uint32),control)
    actual = logits.get().astype(np.float32)
    ref = data["base" if guess else "logits"].astype(np.float32)
    cos = np.sum(actual*ref,axis=1)/(np.linalg.norm(actual,axis=1)*np.linalg.norm(ref,axis=1))
    peak = np.max(abs(actual-ref),1)/np.max(abs(ref),1)
    print("minimum cosine",cos.min(),"maximum peak fraction",peak.max())
    assert cos.min() >= .9999 and peak.max() <= .02
    if guess:
        got_words = report.get()[9:] & 0x1ffff
        np.testing.assert_array_equal(got_words, words[1:])
        expected = rows["draft"] @ conf[:5120] + data["embed"][words[:-1]].astype(np.float32) @ conf[5120:]
        np.testing.assert_allclose(confidence.get(),expected,atol=2**-13,rtol=2**-13)
    else:
        np.testing.assert_array_equal(report.get(),expected)
        quarter = put(np.ascontiguousarray(matrix[:,:32320]))
        for width in range(1,7):
            output = zero(width,32320)
            op("spark_logits", rows=width, columns=32320, input=x, matrix=quarter, output=output)()
            card.wait()
            np.testing.assert_array_equal(output.get(),actual[:width,:32320])
    if guess:
        np.testing.assert_array_equal(report.get()[:9], old_report.get()[:9])
        np.testing.assert_array_equal(report.get()[9:] & 0x1ffff, old_report.get()[9:])
    else:
        np.testing.assert_array_equal(report.get(),old_report.get())
    if guess:
        # A row takes a part of a full round. All five guesses stay with bit 17 marking those kept by solo `worth`,
        # and bits 18..30 carrying the 12-bit quantized sigmoid(confidence).
        words_so_far = 1+np.concatenate([[0],np.cumsum(np.cumprod(1/(1+np.exp(-expected.astype(np.float64)))))])
        counts = set()
        for cost in (0.,.03,.05,.08,.12,.19):
            wanted = int(np.argmax(words_so_far/(1-np.arange(5,-1,-1)*cost)))
            counts.add(wanted)
            price.put(np.array([cost],np.float32))
            report.put(np.array([0,0,1]+[0]*11,np.int32))
            fast()
            card.wait()
            got = report.get()
            assert got[2] == 1
            packed = got[9:].view(np.uint32)
            assert np.all((packed >> 30) == 1)
            np.testing.assert_array_equal(packed & 0x1ffff, words[1:])
            kept_bits = (packed >> 17) & 1
            np.testing.assert_array_equal(kept_bits, [1] * wanted + [0] * (5 - wanted))
        print("guesses kept at six prices",sorted(counts))
        assert len(counts) > 1
    print(f"{n} rows native vs planes {median(times[old]):.2f} -> {median(times[fast]):.2f} us")
for buf in slots:
    buf.free()
