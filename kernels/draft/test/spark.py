# SPDX-License-Identifier: Apache-2.0
"""Check the same C doors as the runner, with all 129280 vocabulary entries."""
from __future__ import annotations

import ctypes as C
import sys

import numpy as np

from timing import Kind, replay
from latent import Room, card, checks, equal, home, old, pointers, ptr, put, run, zero

draft = Kind(card, home, "draft")
vocab = 129280


def noise(seed: int, place: int) -> np.ndarray:
    # coupled_draw.py: a uniform in the middle of each 23-bit bucket.
    def mix(value: np.ndarray) -> np.ndarray:
        x = np.asarray(value, np.uint32)
        x = (x ^ (x >> 16))*np.uint32(0x7FEB352D)
        x = (x ^ (x >> 15))*np.uint32(0x846CA68B)
        return x ^ (x >> 16)

    with np.errstate(over="ignore"):
        high = mix(np.uint32((seed >> 32) ^ 0x9E3779B9))
        row = mix(mix(np.uint32(seed & 0xffffffff) ^ high) ^ np.uint32(place))
        h = mix(mix(row ^ np.arange(vocab,dtype=np.uint32)) ^ (row + np.uint32(0x6A09E667)))
    return -np.log(-np.log(((h >> 9).astype(np.float32)+.5)/8388608))


def check_verify() -> None:
    assert "draft_spark_verify" in draft.forms, "missing ACCEPT_TEMP"
    data = np.load(home / "spark.npz")
    for n in (1,6,16):
        scores = np.resize(data["logits"],(n,vocab))
        proposal = np.resize(data["words"].astype(np.int32), n)
        for temp in (0., .75):
            key = int(data["words"][0])
            pos = np.arange(1048576-n,1048576,dtype=np.int64)
            expect = np.array([np.argmax(x.astype(np.float32)/temp + noise(key,int(p)+1) if temp else x)
                               for p,x in zip(pos,scores,strict=True)],np.int64)
            count = next((i+1 for i in range(n-1) if expect[i]!=proposal[i+1]),n)
            if n == 6 and temp == 0:
                assert np.array_equal(data["target"],expect) and count == int(data["kept"])
            for kept in (False, True):
                given = proposal.copy()
                if kept:
                    given[1:] = expect[:-1]
                words, accepted = zero(n,dtype=np.int64), zero(1,dtype=np.int32)
                draft.door("spark_verify",rows=n,dead=-1,logits=put(scores),temperature=put(np.array([temp],np.float32)),
                           key=put(np.array([key],np.int64)),positions=put(pos),drafts=put(given),
                           scratch=zero(n,64,2,dtype=np.int32),arrived=zero(1,dtype=np.int32),
                           tokens=words,kept=accepted)()
                card.wait()
                assert accepted.get()[0] == (n if kept else count)
                expected = expect.copy()
                if not kept:
                    expected[count:] = -1
                equal(f"verify {n} T={temp}",words.get(),expected)


def table(length: int) -> np.ndarray:
    freq = np.power(10000., -np.arange(32)/32)
    angles = np.outer(np.arange(length),freq)
    return np.concatenate((np.hstack((np.cos(angles),np.sin(angles))).ravel(),freq)).astype(np.float32)


def check_attend() -> None:
    assert "draft_spark_attend" in draft.forms, "missing spark_attend attention"
    source = np.load(home / "spark.npz")["source"]
    for layer in range(3):
        data = np.load(home / f"layer{layer}.npz")
        params = {k:put(data[k]) for name in ("qa","kv","qb","oa0","oa1","ob") for k in (name,name+"_scale")}
        x,qnorm,knorm,sink = (put(data[k]) for k in ("x","qnorm","knorm","sink"))
        rope = put(table(256))
        pages = put(np.zeros(4096,np.int32))
        pos = put(np.arange(len(source),len(source)+5,dtype=np.int64))
        slots = put(np.arange(len(source),len(source)+5,dtype=np.int64))
        cache = zero(256,512)
        # Use the same prompt window as the decoder for the committed keys.
        n = len(source)
        raw,window = zero(n,512),zero(n,512)
        angles = put(table(256)[:n*64])
        positions = put(np.arange(n,dtype=np.int64))
        attention.door("latent_few",input=put(source),matrix=put(data["rawkv"].T.copy()),rows=n,
                       inner=5120,columns=512,groups=1,tile=0,output=raw)()
        attention.door("latent_window",rows=n,input=raw,weight=knorm,angles=angles,output=window)()
        attention.door("latent_publish",rows=n,window=window,ring=cache,positions=positions)()
        card.wait()
        committed = cache.get()
        inputs = dict(input=x,qnorm=qnorm,knorm=knorm,positions=pos,slots=slots,rope=rope,cache=cache,table=pages,sink=sink)

        def work() -> dict[str,Room]:
            return dict(low=zero(5,1280),raw=zero(5,512),keys=zero(5,512),query=zero(5,8192),seen=zero(5,8192),
                        mid=zero(5,2048),output=zero(5,5120),turn=zero(5,64,dtype=np.float32),
                        scores=zero(5,16,4,160,dtype=np.float32),arrived=zero(1,dtype=np.uint32))

        old_work,ours = work(),work()
        args = pointers(*params.values(),*inputs.values(),*old_work.values())

        class Attend(C.Structure):
            _fields_ = [("p",type(args)),("stride",C.c_int64),("length",C.c_int64),("block",C.c_int)]

        call = Attend(args,256*512,256,256)
        old("draft5","original_attend",C.byref(call))
        del inputs["rope"]
        alone = dict(late=0,sums=None,half=None,pre=None,mix=None)  # without the coefficients that another block can make
        turns = table(256)[len(source)*64:(len(source)+5)*64]
        draft.door("spark_attend",angles=put(turns),block=256,pages=1,**params,**inputs,**ours,**alone)()
        card.wait()
        assert np.isfinite(old_work["output"].get()).all() and old_work["output"].get().any()
        for k in ("keys","query","seen","mid","output","arrived"):
            equal(f"draft {layer} {k}",ours[k].get(),old_work[k].get())
        # The rows' own keys lie behind the prompt's, the rest of the ring is as it was.
        ring, before = cache.get(), np.zeros((256,512),np.float16)
        before[:n] = committed[:n]
        before[n:n+5] = old_work["keys"].get()
        equal(f"draft {layer} ring",ring,before)
        # The guesses behind the last place of the longest text leave no key. What lies behind the table here is the number of a page too.
        edge = put(np.arange(1048574,1048579,dtype=np.int64))
        inputs.update(positions=edge,slots=edge,cache=zero(256,512),table=put(np.zeros(4097,np.int32)))
        draft.door("spark_attend",angles=put(turns),block=256,pages=1,**params,**inputs,**work(),**alone)()
        card.wait()
        left = inputs["cache"].get()
        assert left[254:].any(axis=1).all() and not left[:254].any(), f"draft {layer} left keys behind the last place"


def check_context() -> None:
    assert "draft_spark_context" in draft.forms, "missing spark_context context"
    data = np.load(home / "spark.npz")
    m = np.load(home / "merged.npy")
    order = np.arange(32).reshape(4,2,4).transpose(1,0,2).ravel()
    matrix = put(m.reshape(3,16,32,3,640,8)[:,:,order].transpose(0,3,1,4,2,5))
    norm = np.stack([np.load(home / f"layer{i}.npz")["knorm"] for i in range(3)])
    weight = put(norm)
    for rows,keep in ((1,1),(6,1),(16,15),(128,128),(4092,4092)):
        taps = np.resize(data["taps"], (rows,15360))
        sources = {f"tap{i}":put(taps[:,i*5120:(i+1)*5120]) for i in range(3)}
        pos = np.arange(1048576-rows,1048576,dtype=np.int64)
        ring = zero(3,256,512)
        theta = np.outer(pos.astype(np.float32),table(256)[-32:])
        angles = put(np.hstack((np.cos(theta),np.sin(theta))))
        draft.door("spark_context",rows=rows,**sources,matrix=matrix,norm=weight,angles=angles,
                   kept=put(np.array([keep],np.int32)),positions=put(pos),ring=ring,
                   sums=zero(22,3,3,6,512,dtype=np.float32),arrived=zero(22,3,dtype=np.int32))()
        card.wait()
        got = ring.get().astype(np.float32)
        places = pos[max(0,keep-128):keep]
        mask = np.ones(256,bool)
        mask[places%256] = False
        assert not got[:,mask].any()
        # Independent full projection and rotation. A quantization step
        # at a bin edge can differ across ordered MMA and CPU BLAS.
        ref = (taps[max(0,keep-128):keep].astype(np.float32) @ m.astype(np.float32).swapaxes(-1,-2))
        ref = (ref/np.sqrt(np.mean(ref**2,axis=2,keepdims=True)+1e-20)*norm[:,None]).astype(np.float16).astype(np.float32)
        angles = np.outer(places.astype(np.float32),table(256)[-32:])
        turn = np.exp(1j*angles)
        vector = ref[:,:,-64::2]+1j*ref[:,:,-63::2]
        ref[:,:,-64::2],ref[:,:,-63::2] = (vector*turn).real,(vector*turn).imag
        # Compare against pre-FP8 values. E4M3 has four fraction steps
        # per half-octave so its maximum normal relative error is 1/16.
        diff = np.linalg.norm(got[:,places%256]-ref,axis=2)/np.linalg.norm(ref,axis=2)
        assert diff.max() <= 1/16, (rows,diff.max())
        print("draft context",rows,"kept",keep,"max relative error",diff.max())


def check_chain() -> None:
    assert "draft_spark_chain" in draft.forms, "missing DRAFT_TOKENS"
    data = np.load(home / "spark.npz")
    seed = int(data["words"][0])
    pos = np.arange(4,9,dtype=np.int64)
    # The raw high 16 bits are BF16. CPU uses all 129280 exact rows.
    markov = (data["markov"].view(np.uint16).astype(np.uint32) << 16).view(np.float32)
    embed = data["embed"].astype(np.float32)
    args = {k:put(data[k]) for k in ("code","bounds","markov","embed","token","error")}
    floor = put(np.full(5,np.iinfo(np.int32).min,np.int32))
    flag,arrived = zero(2,dtype=np.int32),zero(1,dtype=np.int32)
    for t in (0.,.75,0.):
        words = [seed]
        for s,p in enumerate(pos):
            logits = data["base"][s].astype(np.float32)+markov @ embed[words[-1]]
            scores = logits if not t else logits/t+noise(seed,int(p))
            words.append(int(scores.argmax()))
        if not t:
            assert np.array_equal(data["words"],words), (words,data["words"])
        got = zero(5,dtype=np.int64)
        draft.door("spark_chain",**args,logits=put(data["base"]),anchor=put(data["words"][:1].astype(np.int64)),
                   temperature=put(np.array([t],np.float32)),key=put(np.array([seed],np.int64)),positions=put(pos),
                   floor=floor,best=zero(43,2,dtype=np.int32),flag=flag,arrived=arrived,tokens=got,
                   trust=None,trust_embed=None,row_cost=None,dead=-1)()
        card.wait()
        assert np.all(floor.get() == np.iinfo(np.int32).min) and not arrived.get().any()
        equal(f"chained {words} T={t}",got.get(),np.array(words[1:],np.int64))


def check_head() -> None:
    data = np.load(home / "layer2.npz")
    x = data["x"].astype(np.float32)
    norm, projection = data["router"][:2]
    output,trust = zero(5,5120),zero(5,dtype=np.float32)
    draft.door("spark_head",rows=5,input=put(x),norm=put(norm),projection=put(projection),
               output=output,woven=None,trust=trust)()
    card.wait()
    expected = x * norm / np.sqrt(np.mean(x*x,axis=1,keepdims=True) + 1e-20)
    np.testing.assert_allclose(output.get(),expected,rtol=2**-10,atol=2**-24)
    np.testing.assert_allclose(trust.get(),x.astype(np.float64) @ projection,atol=2**-16)
    print("RMS and five confidence dot products match")


def check_couple() -> None:
    assert "draft_spark_draw" in draft.forms, "missing MAX_COUPLING"
    data = np.load(home / "spark.npz")
    seed = int(data["words"][0])
    positions = np.arange(4,9,dtype=np.int64)
    temperature = .75
    # Decode the kit's Q4 rows independently. Dot products of bytes
    # fit exactly in float32.
    packed = data["code"].view(np.uint8).reshape(vocab,32,4)
    matrix = np.concatenate((packed&15,packed>>4),axis=2).reshape(vocab,256).astype(np.float32)-8
    prev = seed
    draws, laws = [], []
    for i,p in enumerate(positions):
        e = data["embed"][prev].astype(np.float32)
        se, inverse = data["token"][prev,:2]
        value = matrix @ np.rint(e*inverse)
        score = data["base"][i].astype(np.float32) + value*(se*data["bounds"][:,0])
        prev = int(np.argmax(score/temperature + noise(seed,int(p))))
        draws.append(prev)
        laws.append(score)
    q = np.stack(laws)
    args = {k:put(data[k]) for k in ("code","bounds","embed","token")}
    args.update(anchor=put(np.array([seed],np.int64)),positions=put(positions),
                logits=put(data["base"]),flag=zero(2,dtype=np.int32),best=zero(43,2,dtype=np.int32))
    common = dict(key=put(np.array([seed],np.int64)),temperature=put(np.array([temperature],np.float32)),
                  dead=-1,arrived=zero(1,dtype=np.int32),scores=zero(5,vocab,dtype=np.float32),
                  drawn=zero(5,2,dtype=np.int64))
    def law(logits: np.ndarray) -> np.ndarray:
        u = logits.astype(np.float64)/temperature
        v = np.exp(u-u.max())
        return v/v.sum()

    for case in ("refusal","bonus","foreign"):
        guesses = zero(5,dtype=np.int64)
        draft.door("spark_draw",**args,**common,tokens=guesses)()
        card.wait()
        equal("Q4 draw",guesses.get(),np.array(draws,np.int64))
        np.testing.assert_allclose(common["scores"].get(),q,rtol=2**-20,atol=2**-18)
        shown = np.array([seed]+draws,np.int32)
        if case == "foreign":
            shown[1] = data["words"][1]
            assert shown[1] != draws[0]
        p = data["logits"].copy()
        if case == "bonus":
            p[:5] = q.astype(np.float16)
        expected = []
        for i in range(6):
            prob = law(p[i])
            if i == 5 or shown[i+1] != draws[i]:
                break
            trial = law(q[i])
            u = np.exp(-np.exp(-noise(seed ^ 0x5D588B656C078965,int(positions[i]))[0]))
            if u >= prob[draws[i]] / trial[draws[i]]:
                prob = np.maximum(prob-trial,0)
                break
            expected.append(draws[i])
        with np.errstate(divide="ignore"):
            last = np.log(prob) + noise(seed ^ 0x27BB2EE687B0B0FD,4+len(expected))
        expected.append(int(np.argmax(last)))
        tokens, kept = zero(6,dtype=np.int64),zero(1,dtype=np.int32)
        state = zero(4,dtype=np.int32)
        verify = dict(rows=6,positions=put(np.arange(3,9,dtype=np.int64)),drafts=put(shown),
                      logits=put(p),state=state,norm=zero(2,dtype=np.float32),**common)
        draft.door("spark_weigh",**verify,part=zero(11,64,2,dtype=np.float32))()
        draft.door("spark_last",**verify,best=zero(64,4,dtype=np.int32),tokens=tokens,kept=kept)()
        card.wait()
        assert np.all(common["drawn"].get()[:,1]==-1)
        assert state.get()[2] == int(case=="foreign") and kept.get()[0] == len(expected)
        assert (len(expected)==6) == (case=="bonus")
        equal("coupled "+case,tokens.get()[:len(expected)],np.array(expected,np.int64))


def check_opening() -> None:
    assert "draft_spark_open" in draft.forms, "missing five-row draft router"
    for layer in range(3):
        data = np.load(home / f"layer{layer}.npz")
        weights = {k:put(data[k]) for k in ("gate","gate_scale","up","up_scale")}
        x = put(data["x"])
        router, bias = put(data["router"]), put(data["bias"])
        def rooms() -> dict[str,Room]:
            return dict(both=zero(5,1152),logits=zero(5,128,dtype=np.float32),probs=zero(5,3,dtype=np.float32),
                        perm=zero(15,dtype=np.int32),ids=zero(15,dtype=np.int32),off=zero(16,dtype=np.int32),
                        count=zero(1,dtype=np.int32))
        before, after = rooms(), rooms()
        old("draft5","original_open",pointers(*weights.values(),x,before["both"],router,bias,
                                              *list(before.values())[1:]))
        draft.door("spark_open",**weights,input=x,router=router,bias=bias,**after,late=0,sums=None,half=None,pre=None,mix=None)()
        card.wait()
        for key, value in after.items():
            equal(f"draft router {layer} {key}",value.get(),before[key].get())
        score = np.sqrt(np.logaddexp(0,after["logits"].get())) + data["bias"]
        expected = np.argsort(-score,kind="stable")[:,:3].ravel().astype(np.int32)
        ids = np.repeat(after["ids"].get(),np.diff(after["off"].get()))
        equal(f"draft router {layer} experts",ids,expected[after["perm"].get()])


def check_vocabulary() -> None:
    data = np.load(home / "spark.npz")
    rows = np.load(home / "residuals.npz")
    x, norm = put(rows["target"]),put(rows["norm"])
    final = zero(6,5120)
    conf = rows["projection"]
    # A partial confidence head must be rejected before the grid is launched.
    malformed = draft.door("spark_head",rows=6,input=x,norm=norm,projection=put(conf[:5120]),
                           trust=None,output=final,woven=None)
    try:
        malformed()
    except RuntimeError as exc:
        if "confidence" not in str(exc):
            raise
    else:
        raise AssertionError("accepted a partial confidence head")
    matrix = put(np.load(home / "vocabulary.npy",mmap_mode="r"))
    trust = zero(10,dtype=np.float32)
    guesses = zero(5,5120)
    draft.door("spark_head",rows=5,input=put(rows["draft"]),norm=put(rows["final"]),
               projection=put(conf[:5120]),output=guesses,woven=None,trust=trust)()
    draft.door("spark_head",rows=6,input=x,norm=norm,projection=None,output=final,woven=None,trust=None)()
    target, base = zero(6,vocab),zero(5,vocab)
    for n,input_rows,output in ((6,final,target),(5,guesses,base)):
        attention.door("latent_few",rows=n,inner=5120,columns=vocab,groups=1,tile=0,input=input_rows,
                       matrix=matrix,output=output)()
    card.wait()
    for label,produced,reference in (("target",target,data["logits"]),("draft",base,data["base"])):
        # paper.py compares direction and peak error against the BF16 reference.
        actual, expected = produced.get().astype(np.float32),reference.astype(np.float32)
        cos = np.sum(actual*expected,1)/(np.linalg.norm(actual,axis=1)*np.linalg.norm(expected,axis=1))
        peak = np.max(abs(actual-expected),1)/np.max(abs(expected),1)
        print(label,"minimum cosine",cos.min(),"peak error fraction",peak.max())
        assert cos.min() >= .9999 and peak.max() <= .02
    assert np.array_equal(target.get().argmax(1),data["target"])
    args = {k:put(data[k]) for k in ("code","bounds","markov","embed","token","error")}
    seed = put(data["words"][:1].astype(np.int64))
    t = zero(1,dtype=np.float32)
    proposed = zero(5,dtype=np.int64)
    draft.door("spark_chain",**args,logits=base,anchor=seed,temperature=t,key=seed,
               positions=put(np.arange(4,9,dtype=np.int64)),floor=put(np.full(5,-2147483648,np.int32)),
               best=zero(43,2,dtype=np.int32),flag=zero(2,dtype=np.int32),arrived=zero(1,dtype=np.int32),
               tokens=proposed,trust=trust,trust_embed=put(conf[5120:]),row_cost=put(np.array([-1],np.float32)),dead=-1)()
    card.wait()
    words = np.r_[data["words"][0],proposed.get()]
    equal("five proposals from the checkpoint head",words,data["words"].astype(np.int64))
    expected = rows["draft"] @ conf[:5120] + data["embed"][words[:-1]].astype(np.float32) @ conf[5120:]
    np.testing.assert_allclose(trust.get()[5:],expected,atol=2**-13,rtol=2**-13)
    out, kept = zero(6,dtype=np.int64),zero(1,dtype=np.int32)
    draft.door("spark_verify",rows=6,dead=-1,logits=target,temperature=t,key=seed,
               positions=put(np.arange(3,9,dtype=np.int64)),drafts=put(words.astype(np.int32)),
               scratch=zero(6,64,2,dtype=np.int32),arrived=zero(1,dtype=np.int32),tokens=out,kept=kept)()
    card.wait()
    n = int(data["kept"])
    assert kept.get()[0] == n
    equal("verified target from the checkpoint head",out.get()[:n],data["target"][:n].astype(np.int64))


checks.update(vocabulary=check_vocabulary, opening=check_opening, couple=check_couple, head=check_head, chain=check_chain, context=check_context, attend=check_attend, verify=check_verify)
if {"attend","vocabulary"}.intersection(sys.argv[3:]):
    attention = Kind(card, home, "attention")
for name in sys.argv[3:]:
    replay(name, lambda: run(name))
