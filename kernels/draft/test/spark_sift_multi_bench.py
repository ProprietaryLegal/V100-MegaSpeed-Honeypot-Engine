# SPDX-License-Identifier: Apache-2.0
"""spark_sift_multi_bench.py LIB_DIR [--times]

Checks and V100 alternating-lap CUDA-graph timer for Round 6/7 Step 2f-2:
  `draft_spark_sift_confirm_many` (2..=4 chats, total rows <= 8) vs `C x draft_spark_sift_confirm`.
Verifies 0 bytes other on tokens, kept, report, following, noise, ctx_kept, ctx_positions, ctx_angles,
ctx_arrived, and status==0 across all 4 ranks, permuted mixes of 2/3/4 chats, greedy + sampled (T=0.7/1.2),
low pos 7 / mid pos 12345 / near-1M pos 1048570, and partial vs full draft match prefixes.

Single-card TP4 loopback: `mail[k] = base + (k - rank) * 128` maps BOTH PickBoxes (offset 0 and 1280)
from `mail[k]->box[which].data[ep][rank][t]` onto `mail[rank]->box[which].data[ep][k][t]` (exact @16)!
"""
from __future__ import annotations

import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "kernels" / "test"))
from card import Card, Kind, Room  # noqa: E402
from compare import assert_same_bytes, time_pair  # noqa: E402

H = 5120
QUARTER = 32320
MAIL_BYTES = 2320  # 1280 + 1040 (two PickBoxes)
EMPTY = 0x7F7F7F7F


def make_control(key: int, temp: float) -> np.ndarray:
    c = np.zeros(16, dtype=np.int32)
    c[2] = np.uint64(key).astype(np.uint32).view(np.int32)
    c[3] = (np.uint64(key) >> np.uint64(32)).astype(np.uint32).view(np.int32)
    c[4] = np.float32(temp).view(np.int32)
    return c


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("usage: spark_sift_multi_bench.py LIB_DIR [--times]")
    lib_dir = Path(sys.argv[1]).resolve()
    do_times = "--times" in sys.argv[2:]
    card = Card(0)
    print(f"GPU: {card.name} | lib={lib_dir}", flush=True)
    lib = Kind(card, lib_dir, "draft")
    rng = np.random.default_rng(202701017)

    rooms: list[Room] = []
    mk = lambda arr: (rooms.append(Room(card, arr)), rooms[-1])[1]  # noqa: E731

    def view(base: Room, off_bytes: int, nbytes: int) -> Room:
        v = Room.__new__(Room)
        v.card, v.at, v.bytes, v.shape, v.dtype = card, base.at + off_bytes, nbytes, (nbytes,), np.uint8
        return v

    def make_loopback_mails(rank: int) -> list[Room]:
        # Two PickBoxes at offsets 0 and 1280: each needs epoch[0..3]=0 at +0, EMPTY at +16..+1040.
        raw = np.full((384 + MAIL_BYTES + 384) // 4, EMPTY, dtype=np.uint32)
        for box_off in (0, 1280):
            base_w = (384 + box_off) // 4
            raw[base_w : base_w + 4] = 0
        backing = mk(raw.view(np.uint8))
        return [view(backing, 384 + (k - rank) * 128, MAIL_BYTES) for k in range(4)]

    try:
        # Build real 5-bit panel + miss + chained words via spark_panel so rough scores & bounds are realistic!
        matrix_r = mk((rng.standard_normal((H, QUARTER)) * 0.04).astype(np.float16))
        room_p = mk(np.zeros((QUARTER, H), np.float16))
        panel_r = mk(np.zeros((1010, 80, 1344), np.uint8))
        miss_r = mk(np.zeros(QUARTER, np.float32))
        lib.door("spark_panel", matrix=matrix_r, room=room_p, panel=panel_r, miss=miss_r)()
        card.wait()
        words_r = matrix_r  # spark_panel transforms matrix in-place to [QUARTER, H] chained!
        room_p.free()
        rooms.remove(room_p)

        # Four chats (rows 2, 2, 2, 2 -> total <= 8 in every subset) with greedy + sampled, low + mid + 1M pos
        specs = [
            dict(rows=2, first=7, key=0x1111222233334444, temp=0.0, piece=101),
            dict(rows=2, first=1048570, key=0x5555666677778888, temp=0.7, piece=202),
            dict(rows=2, first=12345, key=0x9999AAAABBBBCCCC, temp=0.0, piece=303),
            dict(rows=2, first=180, key=0xDDDDEEEEFFFF0001, temp=1.2, piece=404),
        ]
        # Build 8 woven rows via spark_head (one row per input) and rough scores via spark_scan
        xs = [(rng.standard_normal((sp["rows"], H)) * 0.5).astype(np.float32) for sp in specs]
        norm_r = mk((rng.standard_normal(H) * 0.2 + 1.0).astype(np.float32))
        chats = []
        for idx, sp in enumerate(specs):
            rc = sp["rows"]
            w_r = mk(np.zeros((640, 8, 8), np.float16))
            r_r = mk(np.zeros((rc, QUARTER), np.float16))
            lib.door("spark_head", rows=rc, input=mk(xs[idx]), norm=norm_r, projection=None, output=None, woven=w_r, trust=None)()
            lib.door("spark_scan", rows=rc, barred=32304, input=w_r, panel=panel_r, output=r_r)()
            card.wait()
            pos = np.array([sp["first"] + r for r in range(rc)], dtype=np.uint64)
            meta = np.array([1, sp["first"], 0, 0, sp["piece"], 0, idx, rc], dtype=np.int32)
            # Drafts: put a plausible match on row 1 for even chats, mismatch for odd chats
            rough_np = r_r.get()
            top0 = int(np.argmax(rough_np[0]))
            drafts = np.array([99, top0 if idx % 2 == 0 else (top0 ^ 1)], dtype=np.int32)
            chats.append(dict(sp=sp, x=xs[idx], woven=w_r.get(), rough=rough_np, pos=pos, meta=meta, drafts=drafts))

        room1 = mk(np.zeros(838800, np.uint8))
        room_m = mk(np.zeros(1118400, np.uint8))
        status_r = mk(np.zeros(1, np.uint32))

        for rank in (0, 1, 2, 3):
            solo = []
            for c in range(4):
                ch = chats[c]
                rc = ch["sp"]["rows"]
                mails = make_loopback_mails(rank)
                ctrl = mk(make_control(ch["sp"]["key"], ch["sp"]["temp"]))
                tok_r = mk(np.zeros(rc, np.uint64))
                kp_r = mk(np.zeros(1, np.int32))
                rep_r = mk(np.zeros(14, np.int32))
                fol_r = mk(np.zeros(8, np.int32))
                nse_r = mk(np.zeros(5, np.int32))
                ckp_r = mk(np.zeros(1, np.int32))
                cpos_r = mk(np.zeros(rc, np.uint64))
                cang_r = mk(np.zeros((rc, 64), np.float32))
                carr_r = mk(np.full((22, 3), 7, np.int32))
                lib.door(
                    "spark_sift_confirm",
                    status=status_r, rank=rank, rows=rc,
                    mail0=mails[0], mail1=mails[1], mail2=mails[2], mail3=mails[3],
                    input=mk(ch["woven"]), rough=mk(ch["rough"]), words=words_r, miss=miss_r,
                    temperature=view(ctrl, 16, 4), key=view(ctrl, 8, 8), positions=mk(ch["pos"]),
                    drafts=mk(ch["drafts"]), counts=view(ctrl, 44, 20), room=room1,
                    tokens=tok_r, kept=kp_r, meta=mk(ch["meta"]),
                    report=rep_r, following=fol_r, noise=nse_r,
                    ctx_kept=ckp_r, ctx_positions=cpos_r, ctx_angles=cang_r, ctx_arrived=carr_r,
                )()
                card.wait()
                assert status_r.get()[0] == 0, f"solo sift fault rank={rank}"
                solo.append(dict(
                    tokens=tok_r.get(), kept=kp_r.get(), report=rep_r.get(), following=fol_r.get(),
                    noise=nse_r.get(), ctx_kept=ckp_r.get(), ctx_positions=cpos_r.get(), ctx_angles=cang_r.get(),
                ))

            for order in ((0, 1), (3, 0), (2, 1, 3), (0, 2, 1), (0, 1, 2, 3), (3, 2, 1, 0)):
                nc = len(order)
                tot = sum(chats[i]["sp"]["rows"] for i in order)
                # Weave all `tot` rows together with spark_head + spark_scan (exactly like finish_multi!)
                w_all = mk(np.zeros((640, 8, 8), np.float16))
                r_all = mk(np.zeros((tot, QUARTER), np.float16))
                x_all = mk(np.concatenate([chats[i]["x"] for i in order], axis=0))
                lib.door("spark_head", rows=tot, input=x_all, norm=norm_r, projection=None, output=None, woven=w_all, trust=None)()
                lib.door("spark_scan", rows=tot, barred=32304, input=w_all, panel=panel_r, output=r_all)()
                mails = make_loopback_mails(rank)
                ctrls = [mk(make_control(chats[i]["sp"]["key"], chats[i]["sp"]["temp"])) for i in order]
                poss = [mk(chats[i]["pos"]) for i in order]
                dr_all = mk(np.concatenate([chats[i]["drafts"] for i in order]))
                toks = [mk(np.zeros(chats[i]["sp"]["rows"], np.uint64)) for i in order]
                kps = [mk(np.zeros(1, np.int32)) for _ in order]
                metas = [mk(chats[i]["meta"]) for i in order]
                reps = [mk(np.zeros(14, np.int32)) for _ in order]
                fols = [mk(np.zeros(8, np.int32)) for _ in order]
                nses = [mk(np.zeros(5, np.int32)) for _ in order]
                ckps = [mk(np.zeros(1, np.int32)) for _ in order]
                cposs = [mk(np.zeros(chats[i]["sp"]["rows"], np.uint64)) for i in order]
                cangs = [mk(np.zeros((chats[i]["sp"]["rows"], 64), np.float32)) for i in order]
                carr = mk(np.full(3, 9, np.int32))
                lib.door(
                    "spark_sift_confirm_many",
                    status=status_r, rank=rank, chats=nc, rows=tot,
                    rows0=chats[order[0]]["sp"]["rows"], rows1=chats[order[1]]["sp"]["rows"],
                    rows2=chats[order[2]]["sp"]["rows"] if nc > 2 else 0,
                    rows3=chats[order[3]]["sp"]["rows"] if nc > 3 else 0,
                    mail0=mails[0], mail1=mails[1], mail2=mails[2], mail3=mails[3],
                    input=w_all, rough=r_all, words=words_r, miss=miss_r,
                    control0=ctrls[0], control1=ctrls[1],
                    control2=ctrls[2] if nc > 2 else None, control3=ctrls[3] if nc > 3 else None,
                    positions0=poss[0], positions1=poss[1],
                    positions2=poss[2] if nc > 2 else None, positions3=poss[3] if nc > 3 else None,
                    drafts=dr_all, room=room_m,
                    tokens0=toks[0], tokens1=toks[1],
                    tokens2=toks[2] if nc > 2 else None, tokens3=toks[3] if nc > 3 else None,
                    kept0=kps[0], kept1=kps[1], kept2=kps[2] if nc > 2 else None, kept3=kps[3] if nc > 3 else None,
                    meta0=metas[0], meta1=metas[1], meta2=metas[2] if nc > 2 else None, meta3=metas[3] if nc > 3 else None,
                    report0=reps[0], report1=reps[1], report2=reps[2] if nc > 2 else None, report3=reps[3] if nc > 3 else None,
                    following0=fols[0], following1=fols[1], following2=fols[2] if nc > 2 else None, following3=fols[3] if nc > 3 else None,
                    noise0=nses[0], noise1=nses[1], noise2=nses[2] if nc > 2 else None, noise3=nses[3] if nc > 3 else None,
                    ctx_kept0=ckps[0], ctx_kept1=ckps[1], ctx_kept2=ckps[2] if nc > 2 else None, ctx_kept3=ckps[3] if nc > 3 else None,
                    ctx_positions0=cposs[0], ctx_positions1=cposs[1],
                    ctx_positions2=cposs[2] if nc > 2 else None, ctx_positions3=cposs[3] if nc > 3 else None,
                    ctx_angles0=cangs[0], ctx_angles1=cangs[1],
                    ctx_angles2=cangs[2] if nc > 2 else None, ctx_angles3=cangs[3] if nc > 3 else None,
                    ctx_arrived=carr,
                )()
                card.wait()
                assert status_r.get()[0] == 0, f"many sift fault rank={rank} order={order}"
                assert not carr.get().any(), f"ctx_arrived not zeroed for {order}"
                assert not ctrls[0].get()[11:16].any(), f"counts not reset for {order}"
                for slot, idx in enumerate(order):
                    ref = solo[idx]
                    tag = f"r={rank} ord={order} slot={slot}(chat={idx})"
                    assert_same_bytes(f"{tag} tokens", toks[slot].get(), ref["tokens"])
                    assert_same_bytes(f"{tag} kept", kps[slot].get(), ref["kept"])
                    assert_same_bytes(f"{tag} report", reps[slot].get(), ref["report"])
                    assert_same_bytes(f"{tag} following", fols[slot].get(), ref["following"])
                    assert_same_bytes(f"{tag} noise", nses[slot].get(), ref["noise"])
                    assert_same_bytes(f"{tag} ctx_kept", ckps[slot].get(), ref["ctx_kept"])
                    assert_same_bytes(f"{tag} ctx_positions", cposs[slot].get(), ref["ctx_positions"])
                    assert_same_bytes(f"{tag} ctx_angles", cangs[slot].get(), ref["ctx_angles"])

        print("PASS  2f-2 spark_sift_confirm_many: 0 bytes other vs solo (4 ranks, 2/3/4 chats, permuted, greedy+temp, low+1M pos)", flush=True)

        if not do_times:
            print("ALL HELD", flush=True)
            return

        # V100 cold alternating timing for 2, 3, and 4 chats (8 total rows: 4+4, 3+3+2, 2+2+2+2)
        for nc, dist in ((2, (4, 4)), (3, (3, 3, 2)), (4, (2, 2, 2, 2))):
            tot = sum(dist)
            x_all = mk((rng.standard_normal((tot, H)) * 0.5).astype(np.float32))
            w_all = mk(np.zeros((640, 8, 8), np.float16))
            r_all = mk(np.zeros((tot, QUARTER), np.float16))
            lib.door("spark_head", rows=tot, input=x_all, norm=norm_r, projection=None, output=None, woven=w_all, trust=None)()
            lib.door("spark_scan", rows=tot, barred=32304, input=w_all, panel=panel_r, output=r_all)()
            card.wait()
            mails_old = [make_loopback_mails(0) for _ in range(nc)]
            mails_new = make_loopback_mails(0)
            ctrls_old = [mk(make_control(0x1234 + c, 0.0 if c % 2 == 0 else 0.7)) for c in range(nc)]
            ctrls_new = [mk(make_control(0x1234 + c, 0.0 if c % 2 == 0 else 0.7)) for c in range(nc)]
            poss = [mk(np.arange(100 + c * 50, 100 + c * 50 + rc, dtype=np.uint64)) for c, rc in enumerate(dist)]
            dr_all = mk(np.zeros(tot, np.int32))
            toks = [mk(np.zeros(rc, np.uint64)) for rc in dist]
            kps = [mk(np.zeros(1, np.int32)) for _ in dist]
            metas = [mk(np.array([1, 100 + c * 50, 0, 0, c, 0, c, rc], np.int32)) for c, rc in enumerate(dist)]
            reps = [mk(np.zeros(14, np.int32)) for _ in dist]
            fols = [mk(np.zeros(8, np.int32)) for _ in dist]
            nses = [mk(np.zeros(5, np.int32)) for _ in dist]
            ckps = [mk(np.zeros(1, np.int32)) for _ in dist]
            cposs = [mk(np.zeros(rc, np.uint64)) for rc in dist]
            cangs = [mk(np.zeros((rc, 64), np.float32)) for rc in dist]
            carrs_old = [mk(np.zeros((22, 3), np.int32)) for _ in dist]
            carr_new = mk(np.zeros(3, np.int32))
            # Note: old spark_sift_confirm does NOT zero its own counts[0..4]; zero via cuMemsetD32Async or separate zero room
            zero5 = mk(np.zeros(5, np.uint32))
            import ctypes as C

            old_c: list[Callable[[], None]] = []
            off = 0
            for c, rc in enumerate(dist):
                cnt_v = view(ctrls_old[c], 44, 20)
                old_c.append(lambda dst=cnt_v: card("cuMemcpyDtoDAsync_v2", C.c_uint64(dst.at), C.c_uint64(zero5.at), C.c_size_t(20), card.queue))
                old_c.append(lib.door(
                    "spark_sift_confirm",
                    status=status_r, rank=0, rows=rc,
                    mail0=mails_old[c][0], mail1=mails_old[c][1], mail2=mails_old[c][2], mail3=mails_old[c][3],
                    input=view(w_all, off * 16, 81920), rough=view(r_all, off * QUARTER * 2, rc * QUARTER * 2),
                    words=words_r, miss=miss_r,
                    temperature=view(ctrls_old[c], 16, 4), key=view(ctrls_old[c], 8, 8), positions=poss[c],
                    drafts=view(dr_all, off * 4, rc * 4), counts=cnt_v, room=room1,
                    tokens=toks[c], kept=kps[c], meta=metas[c],
                    report=reps[c], following=fols[c], noise=nses[c],
                    ctx_kept=ckps[c], ctx_positions=cposs[c], ctx_angles=cangs[c], ctx_arrived=carrs_old[c],
                ))
                off += rc
            new_c: list[Callable[[], None]] = [lib.door(
                "spark_sift_confirm_many",
                status=status_r, rank=0, chats=nc, rows=tot,
                rows0=dist[0], rows1=dist[1],
                rows2=dist[2] if nc > 2 else 0, rows3=dist[3] if nc > 3 else 0,
                mail0=mails_new[0], mail1=mails_new[1], mail2=mails_new[2], mail3=mails_new[3],
                input=w_all, rough=r_all, words=words_r, miss=miss_r,
                control0=ctrls_new[0], control1=ctrls_new[1],
                control2=ctrls_new[2] if nc > 2 else None, control3=ctrls_new[3] if nc > 3 else None,
                positions0=poss[0], positions1=poss[1],
                positions2=poss[2] if nc > 2 else None, positions3=poss[3] if nc > 3 else None,
                drafts=dr_all, room=room_m,
                tokens0=toks[0], tokens1=toks[1],
                tokens2=toks[2] if nc > 2 else None, tokens3=toks[3] if nc > 3 else None,
                kept0=kps[0], kept1=kps[1], kept2=kps[2] if nc > 2 else None, kept3=kps[3] if nc > 3 else None,
                meta0=metas[0], meta1=metas[1], meta2=metas[2] if nc > 2 else None, meta3=metas[3] if nc > 3 else None,
                report0=reps[0], report1=reps[1], report2=reps[2] if nc > 2 else None, report3=reps[3] if nc > 3 else None,
                following0=fols[0], following1=fols[1], following2=fols[2] if nc > 2 else None, following3=fols[3] if nc > 3 else None,
                noise0=nses[0], noise1=nses[1], noise2=nses[2] if nc > 2 else None, noise3=nses[3] if nc > 3 else None,
                ctx_kept0=ckps[0], ctx_kept1=ckps[1], ctx_kept2=ckps[2] if nc > 2 else None, ctx_kept3=ckps[3] if nc > 3 else None,
                ctx_positions0=cposs[0], ctx_positions1=cposs[1],
                ctx_positions2=cposs[2] if nc > 2 else None, ctx_positions3=cposs[3] if nc > 3 else None,
                ctx_angles0=cangs[0], ctx_angles1=cangs[1],
                ctx_angles2=cangs[2] if nc > 2 else None, ctx_angles3=cangs[3] if nc > 3 else None,
                ctx_arrived=carr_new,
            )]
            time_pair(card, f"2f-2 {nc} chats ({dist}) Cx(sift_confirm) -> sift_confirm_many", old_c, new_c, 1, reps=20, laps=12)
    finally:
        for r in rooms:
            r.free()
    print("ALL HELD", flush=True)


if __name__ == "__main__":
    main()
