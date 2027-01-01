# SPDX-License-Identifier: Apache-2.0
"""Compare separated vs joined attention launches (`latent_queries`, `latent_attend`) inside Form A (12 cold 24-expert layers).

Variants (all checked bit-for-bit identical across 12 cold layers, 0 faults, exact 24 distinct experts/layer):
  sep:     latent_split + latent_query + latent_mixed + latent_groups + latent_back + settle_a + six_moe + settle_e
  queries: latent_queries              + latent_mixed + latent_groups + latent_back + settle_a + six_moe + settle_e
  attend:  latent_split + latent_query + latent_attend                              + settle_a + six_moe + settle_e
  both:    latent_queries              + latent_attend                              + settle_a + six_moe + settle_e

Usage: python3 kernels/test/layer_together.py LIBDIR [--times]
"""
from __future__ import annotations

import ctypes as C
from pathlib import Path
import struct
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from card import Card, Kind, Room  # noqa: E402
from compare import assert_same_bytes  # noqa: E402
from layer_text import (  # noqa: E402
    EMPTY_U16,
    EMPTY_U32,
    H,
    MAIL_BYTES,
    N_LAYERS,
    ROWS,
    alloc_tiled_bank,
    finite_no_empty_fp16,
    make_bf16_router_for,
    make_next_half,
    make_target_ids,
    q5_rooms,
    time_pair_steady,
)


def main() -> None:
    libdir = Path(sys.argv[1]).resolve()
    do_times = "--times" in sys.argv[2:]
    card = Card(0)
    print(f"GPU: {card.name} | lib={libdir}", flush=True)
    attn = Kind(card, libdir, "attention")
    links = Kind(card, libdir, "links")
    experts = Kind(card, libdir, "experts")
    rng = np.random.default_rng(20270101)

    rooms: list[Room] = []
    raw_ptrs: list[int] = []
    mk = lambda arr: (rooms.append(Room(card, np.ascontiguousarray(arr))), rooms[-1])[1]  # noqa: E731

    try:
        status_r = mk(np.zeros(256, np.uint8))
        status_u32_r = mk(np.zeros(1, np.uint32))
        hidden0_host = (rng.standard_normal((ROWS, H)) * 0.25).astype(np.float16)
        hidden0_r = mk(hidden0_host)
        hidden_r = mk(np.zeros((ROWS, H), np.float16))
        low_r = mk(np.zeros((ROWS, 1280), np.float16))
        raw_r = mk(np.zeros((ROWS, 512), np.float16))
        q_r = mk(np.zeros((ROWS, 8192), np.float16))
        seen_r = mk(np.zeros((ROWS, 8192), np.float16))
        mid_r = mk(np.zeros((ROWS, 2048), np.float16))
        part_r = mk(np.zeros((ROWS, H), np.float16))
        wide0_r = mk((rng.standard_normal((ROWS, 4, H)) * 0.25).astype(np.float32))
        wide_r = mk(np.zeros((ROWS, 4, H), np.float32))
        pre0_r = mk(np.full((ROWS, 4), 0.25, np.float32))
        pre_r = mk(np.full((ROWS, 4), 0.25, np.float32))
        mix0_r = mk(np.full((ROWS, 20), 0.1, np.float32))
        mix_r = mk(np.full((ROWS, 20), 0.1, np.float32))
        sums0_r = mk(np.zeros((ROWS, 80, 32), np.float32))
        sums_r = mk(np.zeros((ROWS, 80, 32), np.float32))
        told0_r = mk(np.zeros((60, 64), np.uint32))
        told_r = mk(np.zeros((60, 64), np.uint32))

        # Extra scratch required by latent_queries and latent_attend
        work_q_r = mk(np.zeros(4, np.uint32))
        seen_att_r = mk(np.full((ROWS, 8192), 0xFFFF, np.uint16))
        mid_att_r = mk(np.full((ROWS, 2048), 0xFFFF, np.uint16))
        laid_att_r = mk(np.zeros(1, np.uint32))

        split_ready = finite_no_empty_fp16(rng, (ROWS, 1792), 0.15)
        split_ready[:, :448] = EMPTY_U16
        split_ready_r = mk(split_ready)
        split_boxes = [mk(np.full((ROWS, 1792), EMPTY_U16, np.uint16)) for _ in range(4)]

        mail_ready = np.full((2, 4, ROWS, H), EMPTY_U16, np.uint16)
        for bank in (0, 1):
            for peer in (1, 2, 3):
                mail_ready[bank, peer] = finite_no_empty_fp16(rng, (ROWS, H), 0.12)
        mail_ready_r = mk(mail_ready.view(np.uint32).reshape(-1))
        settle_mails = [mk(np.full(MAIL_BYTES // 4, EMPTY_U32, np.uint32)) for _ in range(4)]

        ring0_r = mk((rng.standard_normal((256, 512)) * 0.1).astype(np.float16))
        ring_r = mk(np.zeros((256, 512), np.float16))
        pos_r = mk(np.arange(1000, 1000 + ROWS, dtype=np.uint64))
        valid_r = mk(np.ones(ROWS, np.uint8))
        sink_attn_r = mk(np.zeros(16, np.float32))
        angles_r = mk(rng.uniform(-1.0, 1.0, size=(ROWS, 64)).astype(np.float32))
        chosen_r = mk(np.tile(np.arange(512, dtype=np.int32), (ROWS, 1)))
        scores_r = mk(np.full((ROWS, 16, 640), 0xFFFFFFFF, np.uint32))
        taken_r = mk(np.zeros((ROWS, 2, 4), np.uint32))
        made_r = mk(np.zeros((7, 512), np.float16))
        knorm_r = mk(np.ones(512, np.float32))
        qnorm_r = mk(np.ones(1280, np.float32))

        up_sl = rng.integers(0, 256, size=(32, 1152, 2560), dtype=np.uint8)
        us_sl = rng.integers(115, 121, size=(32, 1152, 160), dtype=np.uint8)
        dn_sl = rng.integers(0, 256, size=(32, H, 288), dtype=np.uint8)
        ds_sl = rng.integers(115, 121, size=(32, H, 18), dtype=np.uint8)
        up_ptr = alloc_tiled_bank(card, up_sl, N_LAYERS)
        us_ptr = alloc_tiled_bank(card, us_sl, N_LAYERS)
        dn_ptr = alloc_tiled_bank(card, dn_sl, N_LAYERS)
        ds_ptr = alloc_tiled_bank(card, ds_sl, N_LAYERS)
        raw_ptrs.extend([up_ptr, us_ptr, dn_ptr, ds_ptr])

        scores_moe_r = mk(np.zeros((5, ROWS, 384), np.float32))
        weights_moe_r = mk(np.full((ROWS, 6), 1.0 / 6.0, np.float32))
        ids_moe_r = mk(np.zeros((ROWS, 6), np.int32))
        jobs_moe_r = mk(np.zeros((37, 4), np.uint32))
        work_moe_r = mk(np.zeros(64, np.uint32))
        middle_moe_r = mk(np.zeros((42, 1152), np.float16))
        routes_moe_r = mk(np.zeros((ROWS * 6, H), np.float16))
        shared_moe_r = mk(np.zeros((ROWS, H), np.float16))
        card.wait()

        def reset_state() -> None:
            card("cuMemcpyDtoDAsync_v2", C.c_uint64(hidden_r.at), C.c_uint64(hidden0_r.at), C.c_size_t(hidden0_r.bytes), card.queue)
            card("cuMemcpyDtoDAsync_v2", C.c_uint64(wide_r.at), C.c_uint64(wide0_r.at), C.c_size_t(wide0_r.bytes), card.queue)
            card("cuMemcpyDtoDAsync_v2", C.c_uint64(pre_r.at), C.c_uint64(pre0_r.at), C.c_size_t(pre0_r.bytes), card.queue)
            card("cuMemcpyDtoDAsync_v2", C.c_uint64(mix_r.at), C.c_uint64(mix0_r.at), C.c_size_t(mix0_r.bytes), card.queue)
            card("cuMemcpyDtoDAsync_v2", C.c_uint64(ring_r.at), C.c_uint64(ring0_r.at), C.c_size_t(ring0_r.bytes), card.queue)
            card("cuMemcpyDtoDAsync_v2", C.c_uint64(sums_r.at), C.c_uint64(sums0_r.at), C.c_size_t(sums0_r.bytes), card.queue)
            card("cuMemcpyDtoDAsync_v2", C.c_uint64(told_r.at), C.c_uint64(told0_r.at), C.c_size_t(told0_r.bytes), card.queue)

        def refill_split() -> None:
            card("cuMemcpyDtoDAsync_v2", C.c_uint64(split_boxes[0].at), C.c_uint64(split_ready_r.at), C.c_size_t(split_ready_r.bytes), card.queue)

        def refill_settle() -> None:
            card("cuMemcpyDtoDAsync_v2", C.c_uint64(settle_mails[0].at), C.c_uint64(mail_ready_r.at), C.c_size_t(mail_ready_r.bytes), card.queue)

        layers = []
        for L in range(N_LAYERS):
            qa_r = mk(rng.integers(0, 256, size=(1280, H), dtype=np.uint8))
            qas_r = mk(rng.uniform(0.005, 0.02, size=(1280, 160, 2)).astype(np.float16))
            kv_r = mk(rng.integers(0, 256, size=(512, H), dtype=np.uint8))
            kvs_r = mk(rng.uniform(0.005, 0.02, size=(512, 160, 2)).astype(np.float16))
            qc, qh, qs = q5_rooms(mk, rng, 8192, 1280)
            cache_r = mk(rng.integers(1, 118, size=(1024, 356), dtype=np.uint8))
            gc0, gh0, gs0 = q5_rooms(mk, rng, 1024, 4096)
            gc1, gh1, gs1 = q5_rooms(mk, rng, 1024, 4096)
            bc, bh, bs = q5_rooms(mk, rng, H, 2048)
            half_attn_r = mk(make_next_half(rng))
            half_ffn_r = mk(make_next_half(rng))
            sc0, sh0, ss0 = q5_rooms(mk, rng, 576, 5120)
            sc1, sh1, ss1 = q5_rooms(mk, rng, 576, 5120)
            low_m_r = mk(rng.integers(0, 2**32, size=(160, 18, 32, 4), dtype=np.uint32))
            step_m_r = mk(rng.uniform(0.001, 0.01, size=(160, 18, 32, 2)).astype(np.float32))
            top_m_r = mk(rng.integers(0, 2**32, size=(160, 18, 32), dtype=np.uint32))
            router_r = mk(np.zeros((384, H), dtype=np.uint16))
            bias_r = mk(np.zeros(384, dtype=np.float32))

            op_split = attn.door(
                "latent_split", status=status_u32_r, rows=ROWS, rank=0, hidden=hidden_r,
                qa=qa_r, qa_scale=qas_r, kv=kv_r, kv_scale=kvs_r, norm=qnorm_r,
                box0=split_boxes[0], box1=split_boxes[1], box2=split_boxes[2], box3=split_boxes[3],
                low=low_r, raw=raw_r,
            )
            op_query = attn.door("latent_query", hidden=low_r, codes0=qc, high0=qh, scale0=qs, output=q_r)
            op_queries = attn.door(
                "latent_queries", status=status_u32_r, rows=ROWS, rank=0, hidden=hidden_r,
                qa=qa_r, qa_scale=qas_r, kv=kv_r, kv_scale=kvs_r, norm=qnorm_r,
                codes0=qc, high0=qh, scale0=qs,
                box0=split_boxes[0], box1=split_boxes[1], box2=split_boxes[2], box3=split_boxes[3],
                work=work_q_r, low=low_r, raw=raw_r, output=q_r,
            )
            op_mixed = attn.door(
                "latent_mixed", status=status_u32_r, query=q_r, raw=raw_r, norm=knorm_r, ring=ring_r,
                positions=pos_r, valid=valid_r, sink=sink_attn_r, angles=angles_r,
                groups=1024, ratio=2, chosen=chosen_r, cache=cache_r,
                scores=scores_r, taken=taken_r, made=made_r, output=seen_r,
                late=ROWS, sums=sums_r, half=half_attn_r, pre=pre_r, mix=mix_r,
            )
            op_groups = attn.door("latent_groups", hidden=seen_r, codes0=gc0, high0=gh0, scale0=gs0, codes1=gc1, high1=gh1, scale1=gs1, output=mid_r)
            op_back = attn.door("latent_back", hidden=mid_r, codes0=bc, high0=bh, scale0=bs, output=part_r)
            op_attend = attn.door(
                "latent_attend", status=status_u32_r, query=q_r, raw=raw_r, norm=knorm_r, ring=ring_r,
                positions=pos_r, valid=valid_r, sink=sink_attn_r, angles=angles_r,
                groups=1024, ratio=2, chosen=chosen_r, cache=cache_r,
                scores=scores_r, taken=taken_r, made=made_r,
                codes0=gc0, high0=gh0, scale0=gs0, codes1=gc1, high1=gh1, scale1=gs1,
                codes2=bc, high2=bh, scale2=bs,
                seen=seen_att_r, mid=mid_att_r, laid=laid_att_r, output=part_r,
                late=ROWS, sums=sums_r, half=half_attn_r, pre=pre_r, mix=mix_r,
            )
            op_settle_a = links.door(
                "six_settle", rows=ROWS, rank=0, status=status_r,
                mail0=settle_mails[0], mail1=settle_mails[1], mail2=settle_mails[2], mail3=settle_mails[3],
                part=part_r, routes=None, weights=None, mix=mix_r, pre=pre_r, next=half_ffn_r,
                wide=wide_r, hidden=hidden_r, sums=sums_r, told=told_r,
            )
            op_moe = experts.door(
                "six_moe", status=status_u32_r, rows=ROWS, hidden=hidden_r, router=router_r, bias=bias_r,
                sums=sums_r, half=half_ffn_r, pre=pre_r, mix=mix_r,
                up=up_ptr, up_scale=us_ptr, down=dn_ptr, down_scale=ds_ptr,
                codes0=sc0, high0=sh0, scale0=ss0, codes1=sc1, high1=sh1, scale1=ss1,
                low=low_m_r, step=step_m_r, top=top_m_r,
                scores=scores_moe_r, weights=weights_moe_r, ids=ids_moe_r, jobs=jobs_moe_r,
                work=work_moe_r, middle=middle_moe_r, routes=routes_moe_r, shared=shared_moe_r,
            )
            op_settle_e = links.door(
                "six_settle", rows=ROWS, rank=0, status=status_r,
                mail0=settle_mails[0], mail1=settle_mails[1], mail2=settle_mails[2], mail3=settle_mails[3],
                part=shared_moe_r, routes=routes_moe_r, weights=weights_moe_r, mix=mix_r, pre=pre_r, next=half_attn_r,
                wide=wide_r, hidden=hidden_r, sums=sums_r, told=told_r,
            )
            layers.append((op_split, op_query, op_queries, op_mixed, op_groups, op_back, op_attend, op_settle_a, op_moe, op_settle_e, router_r, bias_r))

        # Fit exact 24-expert BF16 routers on sep pass
        reset_state()
        targets = []
        for L, (op_split, op_query, _, op_mixed, op_groups, op_back, _, op_settle_a, op_moe, op_settle_e, router_r, bias_r) in enumerate(layers):
            refill_split(); op_split(); op_query(); op_mixed(); op_groups(); op_back()
            refill_settle(); op_settle_a()
            card.wait()
            tgt = make_target_ids(32 * L)
            targets.append(tgt)
            r_bf16, b_f32 = make_bf16_router_for(rng, tgt, hidden_r.get(), hidden0_host)
            router_r.put(r_bf16)
            bias_r.put(b_f32)
            op_moe(); refill_settle(); op_settle_e()
            card.wait()
            assert np.array_equal(ids_moe_r.get(), tgt)

        def build_variant(use_queries: bool, use_attend: bool) -> list:
            calls: list = [reset_state]
            for (op_split, op_query, op_queries, op_mixed, op_groups, op_back, op_attend, op_settle_a, op_moe, op_settle_e, _, _) in layers:
                calls.append(refill_split)
                calls.extend([op_queries] if use_queries else [op_split, op_query])
                calls.extend([op_attend] if use_attend else [op_mixed, op_groups, op_back])
                calls.extend([refill_settle, op_settle_a, op_moe, refill_settle, op_settle_e])
            return calls

        variants = {
            "sep": build_variant(False, False),
            "queries": build_variant(True, False),
            "attend": build_variant(False, True),
            "both": build_variant(True, True),
        }

        ref_out = None
        for name, calls in variants.items():
            for fn in calls:
                fn()
            card.wait()
            assert int(status_u32_r.get()[0]) == 0 and struct.unpack("<I", status_r.get().tobytes()[:4])[0] == 0, f"{name} fault"
            assert not work_q_r.get().any() and not laid_att_r.get().any(), f"{name} counters not zeroed"
            assert (seen_att_r.get() == 0xFFFF).all() and (mid_att_r.get() == 0xFFFF).all(), f"{name} attend scratch not cleared"
            got = {
                "hidden": hidden_r.get(), "wide": wide_r.get(), "ids": ids_moe_r.get(),
                "weights": weights_moe_r.get(), "routes": routes_moe_r.get(), "shared": shared_moe_r.get(),
                "ring": ring_r.get(), "made": made_r.get(),
            }
            if ref_out is None:
                ref_out = got
            else:
                for k in ref_out:
                    assert_same_bytes(f"{name} vs sep {k}", got[k], ref_out[k])
        print("PASS  sep / queries / attend / both: 12 cold layers, 24 experts/L, 0 faults, 0 bytes differ", flush=True)

        if not do_times:
            return

        for name in ("queries", "attend", "both"):
            time_pair_steady(card, f"Form A: sep vs {name:7s} (12 cold layers)", variants["sep"], variants[name], N_LAYERS, reps=3, laps=24, warm_s=2.0)
    finally:
        for rm in rooms:
            rm.free()
        for ptr in raw_ptrs:
            card("cuMemFree", C.c_uint64(ptr))


if __name__ == "__main__":
    main()
