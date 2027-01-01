# SPDX-License-Identifier: Apache-2.0
"""spark_chain_multi_bench.py LIB_DIR [--times]

Checks and V100 alternating-lap CUDA-graph timer for Round 6/7 Step 2e:
  `draft_spark_chain_four_many` (with fused `spark_note`) for 2, 3, 4 chats
  vs `C x (draft_spark_chain_four + draft_spark_note)`.
Verifies 0 bytes other on tokens, trust, report, and confidence across all 4 ranks, permuted chat
orders, mixed greedy & sampled (T=0.7/1.2), low pos 7 / mid pos 12345 / near-1M pos 1048570,
keep-all (`row_cost=-1`) & pruning (`row_cost=0.12`), and nonfinite trust (`-2`).

Single-card TP4 loopback: passing `box[k] = base + (k - rank) * 128` inside an 1808-byte buffer
maps `box[k]->data[ep][rank][t]` onto `box[rank]->data[ep][k][t]` (exact 16-byte alignment), so all
five `exchange()` calls per launch execute end-to-end and reset cleanly across unlimited launches.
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

VOCAB = 129280
QUARTER = 32320
RANK_DIM = 256
EMPTY = 0x7F7F7F7F
PICK_BYTES = 1040


def pack_q4(markov_f32: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    bf16_u16 = (markov_f32.view(np.uint32) >> 16).astype(np.uint16)
    w = (bf16_u16.astype(np.uint32) << 16).view(np.float32)
    amax = np.max(np.abs(w), axis=1)
    scale = np.where(amax > 0, amax / 7.0, 1.0).astype(np.float32)
    q = np.clip(np.rint(w / scale[:, None]), -7, 7).astype(np.int32)
    w_q = q.astype(np.float32) * scale[:, None]
    err_norm = np.linalg.norm(w - w_q, axis=1).astype(np.float32)
    w_norm = np.maximum(np.linalg.norm(w, axis=1), np.linalg.norm(w_q, axis=1)).astype(np.float32)
    bounds = np.stack([scale, err_norm, w_norm, np.zeros_like(scale)], axis=1).astype(np.float32)
    q_u8 = (q + 8).astype(np.uint8).reshape(QUARTER, 32, 8)
    code = (q_u8[:, :, :4] | (q_u8[:, :, 4:] << 4)).reshape(QUARTER, 128)
    return code, bounds, bf16_u16


def pack_embed(embed_f16: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    e = embed_f16.astype(np.float32)
    amax = np.max(np.abs(e), axis=1)
    se = np.where(amax > 0, amax / 127.0, 1.0).astype(np.float32)
    inv_se = (1.0 / se).astype(np.float32)
    e8 = np.clip(np.rint(e * inv_se[:, None]), -127, 127).astype(np.float32)
    e_norm = np.linalg.norm(e, axis=1).astype(np.float32)
    e_sum = np.sum(e8, axis=1).astype(np.float32)
    tok = np.stack([se, inv_se, e_norm, e_sum], axis=1).astype(np.float32)
    err = np.linalg.norm(e - e8 * se[:, None], axis=1).astype(np.float32)
    return tok, err


def make_control(anchor: int, key: int, temp: float, row_cost: float) -> np.ndarray:
    c = np.zeros(16, dtype=np.int32)
    c[0] = anchor
    c[1] = 0
    c[2] = np.uint64(key).astype(np.uint32).view(np.int32)
    c[3] = (np.uint64(key) >> np.uint64(32)).astype(np.uint32).view(np.int32)
    c[4] = np.float32(temp).view(np.int32)
    c[5] = np.float32(row_cost).view(np.int32)
    c[6:11] = -2147483648  # INT_MIN
    return c


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("usage: spark_chain_multi_bench.py LIB_DIR [--times]")
    lib_dir = Path(sys.argv[1]).resolve()
    do_times = "--times" in sys.argv[2:]
    card = Card(0)
    print(f"GPU: {card.name} | lib={lib_dir}", flush=True)
    lib = Kind(card, lib_dir, "draft")
    rng = np.random.default_rng(202701015)

    rooms: list[Room] = []
    mk = lambda arr: (rooms.append(Room(card, arr)), rooms[-1])[1]  # noqa: E731

    def view(base: Room, off_bytes: int, nbytes: int) -> Room:
        v = Room.__new__(Room)
        v.card, v.at, v.bytes, v.shape, v.dtype = card, base.at + off_bytes, nbytes, (nbytes,), np.uint8
        return v

    def make_loopback_boxes(rank: int) -> list[Room]:
        # 384 bytes padding before `base` (at +384) and 384 bytes after so box[k] = base + (k - rank) * 128 stays in-bounds
        raw = np.full((384 + PICK_BYTES + 384) // 4, EMPTY, dtype=np.uint32)
        raw[384 // 4 : 384 // 4 + 4] = 0  # epoch header at box[rank] = 0
        backing = mk(raw.view(np.uint8))
        return [view(backing, 384 + (k - rank) * 128, PICK_BYTES) for k in range(4)]

    try:
        markov_f32 = (rng.standard_normal((QUARTER, RANK_DIM)) * 0.15).astype(np.float32)
        code_np, bounds_np, bf16_np = pack_q4(markov_f32)
        embed_f16 = (rng.standard_normal((VOCAB, RANK_DIM)) * 0.15).astype(np.float16)
        tok_np, err_np = pack_embed(embed_f16)
        trust_embed_r = mk((rng.standard_normal(RANK_DIM) * 0.1).astype(np.float32))

        code_r = mk(code_np)
        bounds_r = mk(bounds_np)
        markov_r = mk(bf16_np)
        embed_r = mk(embed_f16)
        tok_r = mk(tok_np)
        err_r = mk(err_np)

        chat_cfg = [
            dict(anchor=123, key=0x1111222233334444, temp=0.0, cost=-1.0, pos0=7, nan_row=None),
            dict(anchor=50000, key=0x5555666677778888, temp=0.7, cost=0.12, pos0=1048570, nan_row=None),
            dict(anchor=99999, key=0x9999AAAABBBBCCCC, temp=0.0, cost=0.15, pos0=12345, nan_row=None),
            dict(anchor=42, key=0xDDDDEEEEFFFF0001, temp=1.2, cost=0.10, pos0=180, nan_row=3),
        ]
        chats = []
        for idx, cfg in enumerate(chat_cfg):
            logits = (rng.standard_normal((5, QUARTER)) * 1.5).astype(np.float16)
            for s in range(5):
                logits[s, (idx * 1000 + s * 73 + 19) % QUARTER] = np.float16(6.0)
            pos = np.array([cfg["pos0"] + s for s in range(5)], dtype=np.uint64)
            tr = np.zeros(10, dtype=np.float32)
            tr[:5] = (rng.standard_normal(5) * 0.5 + 0.5).astype(np.float32)
            if cfg["nan_row"] is not None:
                tr[cfg["nan_row"]] = np.float32("nan")
            rep = np.full(14, -1, dtype=np.int32)
            rep[0], rep[1], rep[2] = 100 + idx, 0, 2
            rep[3], rep[4] = 500 + idx, 600 + idx
            chats.append(dict(cfg=cfg, logits=logits, pos=pos, trust=tr, report=rep))

        # 1. Exact bit verification across all 4 ranks and permuted 2/3/4-chat mixes
        for rank in (0, 1, 2, 3):
            solo = []
            for c in range(4):
                ch = chats[c]
                boxes = make_loopback_boxes(rank)
                ctrl = mk(make_control(ch["cfg"]["anchor"], ch["cfg"]["key"], ch["cfg"]["temp"], ch["cfg"]["cost"]))
                pos_r = mk(ch["pos"])
                log_r = mk(ch["logits"])
                best_r = mk(np.zeros((43, 2), np.int32))
                tok_out = mk(np.zeros(5, np.uint64))
                tr_r = mk(ch["trust"].copy())
                rep_r = mk(ch["report"].copy())
                conf_r = mk(np.zeros(5, np.float32))
                lib.door(
                    "spark_chain_four",
                    rank=rank, box0=boxes[0], box1=boxes[1], box2=boxes[2], box3=boxes[3],
                    dead=-1, logits=log_r, code=code_r, bounds=bounds_r, markov=markov_r,
                    embed=embed_r, token=tok_r, error=err_r,
                    anchor=view(ctrl, 0, 8), temperature=view(ctrl, 16, 4), key=view(ctrl, 8, 8),
                    positions=pos_r, floor=view(ctrl, 24, 20), best=best_r,
                    arrived=view(ctrl, 44, 4), flag=view(ctrl, 48, 8),
                    tokens=tok_out, trust=tr_r, trust_embed=trust_embed_r, row_cost=view(ctrl, 20, 4),
                )()
                lib.door("spark_note", tokens=tok_out, trust=tr_r, report=rep_r, confidence=conf_r)()
                card.wait()
                solo.append(dict(tokens=tok_out.get(), trust=tr_r.get(), report=rep_r.get(), conf=conf_r.get()))

            for order in ((0, 1), (3, 0), (2, 0, 1), (0, 1, 2, 3), (3, 1, 2, 0)):
                nc = len(order)
                boxes = make_loopback_boxes(rank)
                ctrls = [mk(make_control(chats[i]["cfg"]["anchor"], chats[i]["cfg"]["key"], chats[i]["cfg"]["temp"], chats[i]["cfg"]["cost"])) for i in order]
                poss = [mk(chats[i]["pos"]) for i in order]
                log_all = mk(np.concatenate([chats[i]["logits"] for i in order], axis=0))
                best_r = mk(np.zeros((43, 2), np.int32))
                toks = [mk(np.zeros(5, np.uint64)) for _ in range(nc)]
                trs = [mk(chats[i]["trust"].copy()) for i in order]
                reps = [mk(chats[i]["report"].copy()) for i in order]
                conf_r = mk(np.zeros(5, np.float32))
                lib.door(
                    "spark_chain_four_many",
                    chats=nc, rank=rank, box0=boxes[0], box1=boxes[1], box2=boxes[2], box3=boxes[3],
                    dead=-1, logits=log_all, code=code_r, bounds=bounds_r, markov=markov_r,
                    embed=embed_r, token=tok_r, error=err_r,
                    control0=ctrls[0], control1=ctrls[1],
                    control2=ctrls[2] if nc > 2 else None, control3=ctrls[3] if nc > 3 else None,
                    positions0=poss[0], positions1=poss[1],
                    positions2=poss[2] if nc > 2 else None, positions3=poss[3] if nc > 3 else None,
                    best=best_r,
                    tokens0=toks[0], tokens1=toks[1],
                    tokens2=toks[2] if nc > 2 else None, tokens3=toks[3] if nc > 3 else None,
                    trust0=trs[0], trust1=trs[1],
                    trust2=trs[2] if nc > 2 else None, trust3=trs[3] if nc > 3 else None,
                    trust_embed=trust_embed_r,
                    report0=reps[0], report1=reps[1],
                    report2=reps[2] if nc > 2 else None, report3=reps[3] if nc > 3 else None,
                    confidence=conf_r,
                )()
                card.wait()
                for slot, idx in enumerate(order):
                    ref = solo[idx]
                    tag = f"r={rank} ord={order} slot={slot}(chat={idx})"
                    got_rep = reps[slot].get()
                    assert_same_bytes(f"{tag} tokens", toks[slot].get(), ref["tokens"])
                    assert_same_bytes(f"{tag} trust", trs[slot].get(), ref["trust"])
                    assert_same_bytes(f"{tag} report", got_rep, ref["report"])
                    # Multi-chat reports must carry packed chances (bit 30) on every finite draft slot.
                    if chats[idx]["cfg"]["nan_row"] is None:
                        for d in range(5):
                            packed = int(got_rep[9 + d])
                            assert packed > 0 and (packed & (1 << 30)) != 0, (
                                f"{tag} draft[{d}] missing packed chance bit: {packed:#x}"
                            )
                assert_same_bytes(f"r={rank} ord={order} conf", conf_r.get(), solo[order[-1]]["conf"])

        # Also verify confidence=None is safe on spark_chain_four_many.
        boxes = make_loopback_boxes(0)
        ctrls = [mk(make_control(chats[i]["cfg"]["anchor"], chats[i]["cfg"]["key"], chats[i]["cfg"]["temp"], chats[i]["cfg"]["cost"])) for i in (0, 1)]
        poss = [mk(chats[i]["pos"]) for i in (0, 1)]
        log_all = mk(np.concatenate([chats[i]["logits"] for i in (0, 1)], axis=0))
        best_r = mk(np.zeros((43, 2), np.int32))
        toks = [mk(np.zeros(5, np.uint64)) for _ in range(2)]
        trs = [mk(chats[i]["trust"].copy()) for i in (0, 1)]
        reps = [mk(chats[i]["report"].copy()) for i in (0, 1)]
        lib.door(
            "spark_chain_four_many",
            chats=2, rank=0, box0=boxes[0], box1=boxes[1], box2=boxes[2], box3=boxes[3],
            dead=-1, logits=log_all, code=code_r, bounds=bounds_r, markov=markov_r,
            embed=embed_r, token=tok_r, error=err_r,
            control0=ctrls[0], control1=ctrls[1], control2=None, control3=None,
            positions0=poss[0], positions1=poss[1], positions2=None, positions3=None,
            best=best_r,
            tokens0=toks[0], tokens1=toks[1], tokens2=None, tokens3=None,
            trust0=trs[0], trust1=trs[1], trust2=None, trust3=None,
            trust_embed=trust_embed_r,
            report0=reps[0], report1=reps[1], report2=None, report3=None,
            confidence=None,
        )()
        card.wait()
        for slot in (0, 1):
            got_rep = reps[slot].get()
            for d in range(5):
                packed = int(got_rep[9 + d])
                assert packed > 0 and (packed & (1 << 30)) != 0, f"null-conf chat {slot} draft[{d}] not packed: {packed:#x}"

        print("PASS  2e spark_chain_four_many (+note): 0 bytes other vs solo (4 ranks, 2/3/4 chats, permuted, greedy+temp, pruning+NaN, packed chances, null confidence)", flush=True)

        if not do_times:
            print("ALL HELD", flush=True)
            return

        # 2. V100 cold alternating timing for 2, 3, and 4 chats
        for nc in (2, 3, 4):
            boxes_old = [make_loopback_boxes(0) for _ in range(nc)]
            boxes_new = make_loopback_boxes(0)
            c_old = [mk(make_control(chats[c]["cfg"]["anchor"], chats[c]["cfg"]["key"], chats[c]["cfg"]["temp"], chats[c]["cfg"]["cost"])) for c in range(nc)]
            c_new = [mk(make_control(chats[c]["cfg"]["anchor"], chats[c]["cfg"]["key"], chats[c]["cfg"]["temp"], chats[c]["cfg"]["cost"])) for c in range(nc)]
            p_r = [mk(chats[c]["pos"]) for c in range(nc)]
            l_old = [mk(chats[c]["logits"]) for c in range(nc)]
            l_new = mk(np.concatenate([chats[c]["logits"] for c in range(nc)], axis=0))
            b_old = mk(np.zeros((43, 2), np.int32))
            b_new = mk(np.zeros((43, 2), np.int32))
            t_old = [mk(np.zeros(5, np.uint64)) for _ in range(nc)]
            t_new = [mk(np.zeros(5, np.uint64)) for _ in range(nc)]
            tr_old = [mk(chats[c]["trust"].copy()) for c in range(nc)]
            tr_new = [mk(chats[c]["trust"].copy()) for c in range(nc)]
            rp_old = [mk(chats[c]["report"].copy()) for c in range(nc)]
            rp_new = [mk(chats[c]["report"].copy()) for c in range(nc)]
            cf_old = mk(np.zeros(5, np.float32))
            cf_new = mk(np.zeros(5, np.float32))
            old_c: list[Callable[[], None]] = []
            for c in range(nc):
                old_c.append(lib.door(
                    "spark_chain_four",
                    rank=0, box0=boxes_old[c][0], box1=boxes_old[c][1], box2=boxes_old[c][2], box3=boxes_old[c][3],
                    dead=-1, logits=l_old[c], code=code_r, bounds=bounds_r, markov=markov_r,
                    embed=embed_r, token=tok_r, error=err_r,
                    anchor=view(c_old[c], 0, 8), temperature=view(c_old[c], 16, 4), key=view(c_old[c], 8, 8),
                    positions=p_r[c], floor=view(c_old[c], 24, 20), best=b_old,
                    arrived=view(c_old[c], 44, 4), flag=view(c_old[c], 48, 8),
                    tokens=t_old[c], trust=tr_old[c], trust_embed=trust_embed_r, row_cost=view(c_old[c], 20, 4),
                ))
                old_c.append(lib.door("spark_note", tokens=t_old[c], trust=tr_old[c], report=rp_old[c], confidence=cf_old))
            new_c: list[Callable[[], None]] = [lib.door(
                "spark_chain_four_many",
                chats=nc, rank=0, box0=boxes_new[0], box1=boxes_new[1], box2=boxes_new[2], box3=boxes_new[3],
                dead=-1, logits=l_new, code=code_r, bounds=bounds_r, markov=markov_r,
                embed=embed_r, token=tok_r, error=err_r,
                control0=c_new[0], control1=c_new[1],
                control2=c_new[2] if nc > 2 else None, control3=c_new[3] if nc > 3 else None,
                positions0=p_r[0], positions1=p_r[1],
                positions2=p_r[2] if nc > 2 else None, positions3=p_r[3] if nc > 3 else None,
                best=b_new,
                tokens0=t_new[0], tokens1=t_new[1],
                tokens2=t_new[2] if nc > 2 else None, tokens3=t_new[3] if nc > 3 else None,
                trust0=tr_new[0], trust1=tr_new[1],
                trust2=tr_new[2] if nc > 2 else None, trust3=tr_new[3] if nc > 3 else None,
                trust_embed=trust_embed_r,
                report0=rp_new[0], report1=rp_new[1],
                report2=rp_new[2] if nc > 2 else None, report3=rp_new[3] if nc > 3 else None,
                confidence=cf_new,
            )]
            time_pair(card, f"2e {nc} chats Cx(chain_four+note) -> chain_four_many", old_c, new_c, 1, reps=20, laps=12)
    finally:
        for r in rooms:
            r.free()
    print("ALL HELD", flush=True)


if __name__ == "__main__":
    main()
