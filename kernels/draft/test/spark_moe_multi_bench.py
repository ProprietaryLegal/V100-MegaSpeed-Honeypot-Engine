# SPDX-License-Identifier: Apache-2.0
"""spark_moe_multi_bench.py LIB_DIR [--times]

Checks and V100 alternating-lap CUDA-graph timer for Round 6/7 Step 2c:
  `draft_spark_open_many + draft_spark_up_many + draft_spark_down_many` (10, 15, 20 rows across 2, 3, 4 chats)
  vs `C x (draft_spark_open + draft_spark_up + draft_spark_down)`.
Verifies 0 bytes other on router logits, probs, shared+routed outputs (per-chat [chat][20][5120]),
and late pre/mix across permuted mixes of 2..4 chats, including BOTH realistic random routing AND
extreme hot-expert collisions (where all 20 rows share the same 3 experts -> Bands=3 in up & down!).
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
INNER = 576
EXPERTS = 128
HALF_BYTES = 1976832


def make_dense(rng: np.random.Generator, out_dim: int, in_dim: int) -> tuple[np.ndarray, np.ndarray]:
    codes = rng.integers(0, 256, size=(out_dim // 32, in_dim // 16, 32, 16), dtype=np.uint8)
    codes = np.where((codes & 0x7F) == 0x7F, codes ^ 1, codes).astype(np.uint8)
    scale = rng.integers(116, 126, size=(out_dim // 32, in_dim // 32), dtype=np.uint8)
    return codes, scale


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("usage: spark_moe_multi_bench.py LIB_DIR [--times]")
    lib_dir = Path(sys.argv[1]).resolve()
    do_times = "--times" in sys.argv[2:]
    card = Card(0)
    print(f"GPU: {card.name} | lib={lib_dir}", flush=True)
    lib = Kind(card, lib_dir, "draft")
    rng = np.random.default_rng(202701013)

    rooms: list[Room] = []
    mk = lambda arr: (rooms.append(Room(card, arr)), rooms[-1])[1]  # noqa: E731

    try:
        gate_c, gate_s = make_dense(rng, INNER, H)
        up_s_c, up_s_s = make_dense(rng, INNER, H)
        sh_c, sh_s = make_dense(rng, H, INNER)

        # Routed MX4 weights (128 experts): up [128, 1152, 2560] u8 + scales [128, 1152, 160] u8,
        # down [128, 5120, 288] u8 + scales [128, 5120, 18] u8.
        up_codes = mk(rng.integers(0, 256, size=(EXPERTS, 2 * INNER, H // 2), dtype=np.uint8))
        up_scales = mk(rng.integers(118, 128, size=(EXPERTS, 2 * INNER, H // 32), dtype=np.uint8))
        down_codes = mk(rng.integers(0, 256, size=(EXPERTS, H, INNER // 2), dtype=np.uint8))
        down_scales = mk(rng.integers(118, 128, size=(EXPERTS, H, INNER // 32), dtype=np.uint8))

        gate_r, gate_sr = mk(gate_c), mk(gate_s)
        ups_r, ups_sr = mk(up_s_c), mk(up_s_s)
        sh_r, sh_sr = mk(sh_c), mk(sh_s)
        router_r = mk((rng.standard_normal((EXPERTS, H)) * 0.05).astype(np.float32))
        # Biased router: normal realistic distribution (some shared experts across chats) AND hot-collision bias
        bias_normal = (rng.standard_normal(EXPERTS) * 0.3).astype(np.float32)
        bias_hot = np.full(EXPERTS, -20.0, np.float32)
        bias_hot[[7, 42, 99]] = 10.0  # forces all 20 rows onto the exact same 3 experts (Bands=3!)
        bias_normal_r = mk(bias_normal)
        bias_hot_r = mk(bias_hot)

        half_host = np.zeros(HALF_BYTES // 4, dtype=np.float32)
        half_host[24 * 4 * H : 24 * 4 * H + 3] = np.array([0.05, 0.05, 0.05], dtype=np.float32)
        half_host[24 * 4 * H + 64 : 24 * 4 * H + 64 + 24] = rng.standard_normal(24).astype(np.float32) * 0.1
        half_r = mk(half_host.view(np.uint8))

        xs = [(rng.standard_normal((5, H)) * 0.25).astype(np.float16) for _ in range(4)]
        sumss = []
        for _ in range(4):
            s = (rng.standard_normal((5, 80, 32)) * 0.1).astype(np.float32)
            s[:, :, 24] = np.abs(s[:, :, 24]) + 1.0
            sumss.append(s)

        count_r = mk(np.zeros(1, np.int32))

        for label, bias_r in (("normal", bias_normal_r), ("hot-collision-20r", bias_hot_r)):
            # Solo reference for each of the 4 chats
            solo = []
            for c in range(4):
                x_r = mk(xs[c])
                s_r = mk(sumss[c])
                mid_r = mk(np.zeros((20, 2 * INNER), np.float16))
                # Shared `both` lives at rows 15..19 of `mid_r`
                sh_both_r = Room(card, np.zeros((5, 2 * INNER), np.float16))
                rooms.append(sh_both_r)
                log_r = mk(np.zeros((5, EXPERTS), np.float32))
                pr_r = mk(np.zeros((5, 3), np.float32))
                pm_r = mk(np.zeros(15, np.int32))
                id_r = mk(np.zeros(15, np.int32))
                of_r = mk(np.zeros(16, np.int32))
                pre_r = mk(np.zeros((5, 4), np.float32))
                mix_r = mk(np.zeros((5, 20), np.float32))
                out_r = mk(np.zeros((20, H), np.float16))
                # Run open writing shared both into mid_r[15..20], up writing mid_r[0..15], down reading mid_r[0..20]
                lib.door(
                    "spark_open",
                    gate=gate_r, gate_scale=gate_sr, up=ups_r, up_scale=ups_sr,
                    input=x_r, router=router_r, bias=bias_r, both=sh_both_r,
                    logits=log_r, probs=pr_r, perm=pm_r, ids=id_r, off=of_r, count=count_r,
                    late=5, sums=s_r, half=half_r, pre=pre_r, mix=mix_r,
                )()
                routed_r = mk(np.zeros((15, 2 * INNER), np.float16))
                lib.door(
                    "spark_up",
                    experts=EXPERTS, input=x_r, codes=up_codes, scales=up_scales,
                    perm=pm_r, ids=id_r, off=of_r, output=routed_r,
                )()
                card.wait()
                mid_r.put(np.concatenate([routed_r.get(), sh_both_r.get()], axis=0))
                lib.door(
                    "spark_down",
                    experts=EXPERTS, both=mid_r, probs=pr_r, perm=pm_r, ids=id_r, off=of_r,
                    codes=down_codes, scales=down_scales, shared=sh_r, shared_scale=sh_sr,
                    output=out_r,
                )()
                card.wait()
                solo.append(dict(
                    logits=log_r.get(), probs=pr_r.get(), routed=routed_r.get(), shared_both=sh_both_r.get(),
                    out=out_r.get(), pre=pre_r.get(), mix=mix_r.get(),
                ))

            for order in ((0, 1), (3, 0), (2, 0, 1), (0, 1, 2, 3), (3, 1, 2, 0)):
                nc = len(order)
                rows = nc * 5
                routes = rows * 3
                x_all = mk(np.concatenate([xs[i] for i in order], axis=0))
                s_all = mk(np.concatenate([sumss[i] for i in order], axis=0))
                sh_both_all = mk(np.zeros((rows, 2 * INNER), np.float16))
                routed_all = mk(np.zeros((routes, 2 * INNER), np.float16))
                mid_all = mk(np.zeros((rows * 4, 2 * INNER), np.float16))
                log_all = mk(np.zeros((rows, EXPERTS), np.float32))
                pr_all = mk(np.zeros((rows, 3), np.float32))
                pm_all = mk(np.zeros(routes, np.int32))
                id_all = mk(np.zeros(routes, np.int32))
                of_all = mk(np.zeros(routes + 1, np.int32))
                pre_all = mk(np.zeros((rows, 4), np.float32))
                mix_all = mk(np.zeros((rows, 20), np.float32))
                out_all = mk(np.zeros((rows * 4, H), np.float16))

                lib.door(
                    "spark_open_many",
                    rows=rows, gate=gate_r, gate_scale=gate_sr, up=ups_r, up_scale=ups_sr,
                    input=x_all, router=router_r, bias=bias_r, both=sh_both_all,
                    logits=log_all, probs=pr_all, perm=pm_all, ids=id_all, off=of_all, count=count_r,
                    late=rows, sums=s_all, half=half_r, pre=pre_all, mix=mix_all,
                )()
                lib.door(
                    "spark_up_many",
                    rows=rows, experts=EXPERTS, input=x_all, codes=up_codes, scales=up_scales,
                    perm=pm_all, ids=id_all, off=of_all, output=routed_all,
                )()
                card.wait()
                mid_all.put(np.concatenate([routed_all.get(), sh_both_all.get()], axis=0))
                lib.door(
                    "spark_down_many",
                    rows=rows, experts=EXPERTS, both=mid_all, probs=pr_all, perm=pm_all, ids=id_all, off=of_all,
                    codes=down_codes, scales=down_scales, shared=sh_r, shared_scale=sh_sr,
                    output=out_all,
                )()
                card.wait()

                got_log, got_pr = log_all.get(), pr_all.get()
                got_routed, got_sh = routed_all.get(), sh_both_all.get()
                got_out, got_pre, got_mix = out_all.get(), pre_all.get(), mix_all.get()
                for slot, idx in enumerate(order):
                    ref = solo[idx]
                    tag = f"{label} ord={order} slot={slot}(chat={idx})"
                    sl5 = slice(slot * 5, (slot + 1) * 5)
                    sl15 = slice(slot * 15, (slot + 1) * 15)
                    sl20 = slice(slot * 20, (slot + 1) * 20)
                    assert_same_bytes(f"{tag} logits", got_log[sl5], ref["logits"])
                    assert_same_bytes(f"{tag} probs", got_pr[sl5], ref["probs"])
                    assert_same_bytes(f"{tag} shared_both", got_sh[sl5], ref["shared_both"])
                    assert_same_bytes(f"{tag} routed", got_routed[sl15], ref["routed"])
                    assert_same_bytes(f"{tag} out", got_out[sl20], ref["out"])
                    assert_same_bytes(f"{tag} pre", got_pre[sl5], ref["pre"])
                    assert_same_bytes(f"{tag} mix", got_mix[sl5], ref["mix"])

        print("PASS  2c spark_open_many + spark_up_many + spark_down_many: 0 bytes other vs solo (normal + 20-row hot collision, 2/3/4 chats, permuted)", flush=True)

        if not do_times:
            print("ALL HELD", flush=True)
            return

        # Timing on V100 with realistic normal routing (bias_normal_r) for 2, 3, and 4 chats (1 layer; x3 per round)
        x1 = [mk(xs[c]) for c in range(4)]
        s1 = [mk(sumss[c]) for c in range(4)]
        m1 = [mk(np.zeros((20, 2 * INNER), np.float16)) for c in range(4)]
        l1 = [mk(np.zeros((5, EXPERTS), np.float32)) for c in range(4)]
        p1 = [mk(np.zeros((5, 3), np.float32)) for c in range(4)]
        pm1 = [mk(np.zeros(15, np.int32)) for c in range(4)]
        id1 = [mk(np.zeros(15, np.int32)) for c in range(4)]
        of1 = [mk(np.zeros(16, np.int32)) for c in range(4)]
        pr1 = [mk(np.zeros((5, 4), np.float32)) for c in range(4)]
        mx1 = [mk(np.zeros((5, 20), np.float32)) for c in range(4)]
        o1 = [mk(np.zeros((20, H), np.float16)) for c in range(4)]

        for nc in (2, 3, 4):
            rows = nc * 5
            routes = rows * 3
            x_all = mk(np.concatenate(xs[:nc], axis=0))
            s_all = mk(np.concatenate(sumss[:nc], axis=0))
            mid_all = mk(np.zeros((rows * 4, 2 * INNER), np.float16))
            log_all = mk(np.zeros((rows, EXPERTS), np.float32))
            pr_all = mk(np.zeros((rows, 3), np.float32))
            pm_all = mk(np.zeros(routes, np.int32))
            id_all = mk(np.zeros(routes, np.int32))
            of_all = mk(np.zeros(routes + 1, np.int32))
            pre_all = mk(np.zeros((rows, 4), np.float32))
            mix_all = mk(np.zeros((rows, 20), np.float32))
            out_all = mk(np.zeros((rows * 4, H), np.float16))
            # Create sub-views for `mid_all` (routed at 0..routes, shared at routes..routes+rows) and `m1[c]`
            # Note: Room.at + offset works via a lightweight Room view
            def view(base: Room, off_bytes: int, nbytes: int) -> Room:
                v = Room.__new__(Room)
                v.card, v.at, v.bytes, v.shape, v.dtype = card, base.at + off_bytes, nbytes, (nbytes,), np.uint8
                return v

            old_c: list[Callable[[], None]] = []
            for c in range(nc):
                old_c.append(lib.door(
                    "spark_open",
                    gate=gate_r, gate_scale=gate_sr, up=ups_r, up_scale=ups_sr,
                    input=x1[c], router=router_r, bias=bias_normal_r,
                    both=view(m1[c], 15 * 2 * INNER * 2, 5 * 2 * INNER * 2),
                    logits=l1[c], probs=p1[c], perm=pm1[c], ids=id1[c], off=of1[c], count=count_r,
                    late=5, sums=s1[c], half=half_r, pre=pr1[c], mix=mx1[c],
                ))
            for c in range(nc):
                old_c.append(lib.door(
                    "spark_up",
                    experts=EXPERTS, input=x1[c], codes=up_codes, scales=up_scales,
                    perm=pm1[c], ids=id1[c], off=of1[c],
                    output=view(m1[c], 0, 15 * 2 * INNER * 2),
                ))
            for c in range(nc):
                old_c.append(lib.door(
                    "spark_down",
                    experts=EXPERTS, both=m1[c], probs=p1[c], perm=pm1[c], ids=id1[c], off=of1[c],
                    codes=down_codes, scales=down_scales, shared=sh_r, shared_scale=sh_sr,
                    output=o1[c],
                ))
            new_c: list[Callable[[], None]] = [
                lib.door(
                    "spark_open_many",
                    rows=rows, gate=gate_r, gate_scale=gate_sr, up=ups_r, up_scale=ups_sr,
                    input=x_all, router=router_r, bias=bias_normal_r,
                    both=view(mid_all, routes * 2 * INNER * 2, rows * 2 * INNER * 2),
                    logits=log_all, probs=pr_all, perm=pm_all, ids=id_all, off=of_all, count=count_r,
                    late=rows, sums=s_all, half=half_r, pre=pre_all, mix=mix_all,
                ),
                lib.door(
                    "spark_up_many",
                    rows=rows, experts=EXPERTS, input=x_all, codes=up_codes, scales=up_scales,
                    perm=pm_all, ids=id_all, off=of_all,
                    output=view(mid_all, 0, routes * 2 * INNER * 2),
                ),
                lib.door(
                    "spark_down_many",
                    rows=rows, experts=EXPERTS, both=mid_all, probs=pr_all, perm=pm_all, ids=id_all, off=of_all,
                    codes=down_codes, scales=down_scales, shared=sh_r, shared_scale=sh_sr,
                    output=out_all,
                ),
            ]
            time_pair(card, f"2c {nc} chats ({rows}r) Cx(open+up+down) -> open_many+up_many+down_many (1 layer)", old_c, new_c, 1, reps=20, laps=12)
    finally:
        for r in rooms:
            r.free()
    print("ALL HELD", flush=True)


if __name__ == "__main__":
    main()
