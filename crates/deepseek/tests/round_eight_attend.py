# SPDX-License-Identifier: Apache-2.0
"""Verify and time multi-chat attention (eight_mixed and eight_near) against per-chat latent_mixed/latent_near.

PYTHONPATH=kernels/test python3 crates/deepseek/tests/round_eight_attend.py BUILD_DIR [--times]
"""
from __future__ import annotations

from pathlib import Path
from statistics import median
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "kernels/test"))
from card import Card, Kind, Room


def make_angles(rng: np.random.Generator, rows: int = 6) -> np.ndarray:
    theta = rng.uniform(-np.pi, np.pi, (rows, 32)).astype(np.float32)
    return np.concatenate([np.cos(theta), np.sin(theta)], axis=1).astype(np.float32)


def make_cache(rng: np.random.Generator, groups: int) -> np.ndarray:
    """Valid 356-byte interleaved compressed cache rows (256 B FP4 codes, 32 B finite E4M3 scales, 68 B index)."""
    raw = rng.integers(0, 256, (groups, 356), dtype=np.uint8)
    # Finite positive E4M3 scales (0x08..0x60) avoid inf/nan while exercising a wide exponent range.
    raw[:, 256:288] = rng.integers(0x10, 0x58, (groups, 32), dtype=np.uint8)
    return raw


def make_chosen(rng: np.random.Generator, rows: int, pos0: int, ratio: int, groups: int) -> np.ndarray:
    out = np.full((rows, 512), -1, dtype=np.int32)
    for r in range(rows):
        seen = min(groups, (pos0 + r + 1) >> (ratio - 1))
        if seen <= 0:
            continue
        k = min(512, seen)
        if seen <= 512:
            picks = np.arange(seen, dtype=np.int32)
        else:
            picks = rng.choice(seen, size=k, replace=False).astype(np.int32)
        out[r, :k] = picks
        # Sprinkle a few -1 holes when seen > 16 to exercise sparse masks.
        if k == 512 and r % 2 == 1:
            out[r, 480:] = -1
    return out


def pad6(arr: np.ndarray, fill: float = 0.0) -> np.ndarray:
    if arr.shape[0] == 6:
        return arr.copy()
    out = np.full((6,) + arr.shape[1:], fill, dtype=arr.dtype)
    out[: arr.shape[0]] = arr
    return out


def equal_bytes(label: str, got: np.ndarray, want: np.ndarray) -> None:
    assert got.shape == want.shape and got.dtype == want.dtype, (label, got.shape, want.shape, got.dtype, want.dtype)
    bad = np.flatnonzero(got.ravel().view(np.uint8) != want.ravel().view(np.uint8))
    assert not len(bad), f"{label}: {len(bad)} differing bytes starting at offset {int(bad[0])}"


def check_mix(
    card: Card,
    attn: Kind,
    label: str,
    specs: list[tuple[int, int, int | None]],
    groups: int,
    ratio: int,
    seed: int,
    caches_host: list[np.ndarray] | None = None,
) -> None:
    """Compare eight_mixed and eight_near against per-chat latent_mixed and latent_near.

    specs: list of (rows_in_chat, start_pos, cancel_mask) per chat (1..4 chats, sum(rows) <= 8).
      cancel_mask: None => all rows valid; int bitmask => bit r sets valid[r].
    """
    rng = np.random.default_rng(seed)
    total_rows = sum(s[0] for s in specs)
    assert 1 <= len(specs) <= 4 and 1 <= total_rows <= 8
    counts = tuple([s[0] for s in specs] + [0] * (4 - len(specs)))

    norm_h = rng.uniform(0.5, 1.5, (512,)).astype(np.float32)
    sink_h = rng.uniform(-2.0, 2.0, (16,)).astype(np.float32)
    q_parts, raw_parts, chosen_parts = [], [], []
    chat_data = []

    for ci, (rc, pos0, mask) in enumerate(specs):
        q_c = rng.normal(0.0, 0.4, (rc, 16, 512)).astype(np.float16)
        raw_c = rng.normal(0.0, 0.5, (rc, 512)).astype(np.float16)
        ring_c = rng.normal(0.0, 0.5, (256, 512)).astype(np.float16)
        pos_c = np.zeros(6, dtype=np.int64)
        valid_c = np.zeros(6, dtype=np.uint8)
        for r in range(rc):
            pos_c[r] = pos0 + r
            valid_c[r] = 1 if (mask is None or ((mask >> r) & 1)) else 0
        # Poison trailing angle slots with NaN to prove eight_mixed/eight_near never touch them.
        ang_c = np.full((6, 64), np.nan, dtype=np.float32)
        ang_c[:rc] = make_angles(rng, rc)
        ch_c = make_chosen(rng, rc, pos0, ratio, groups)
        cache_c = caches_host[ci] if caches_host is not None else make_cache(rng, groups)

        q_parts.append(q_c)
        raw_parts.append(raw_c)
        chosen_parts.append(ch_c)
        chat_data.append((rc, q_c, raw_c, ring_c, pos_c, valid_c, ang_c, ch_c, cache_c))

    q_all = np.concatenate(q_parts, axis=0)
    raw_all = np.concatenate(raw_parts, axis=0)
    chosen_all = np.concatenate(chosen_parts, axis=0)

    rooms: list[Room] = []
    def put(a: np.ndarray) -> Room:
        r = Room(card, a)
        rooms.append(r)
        return r

    try:
        norm = put(norm_h)
        sink = put(sink_h)
        status = put(np.zeros(1, dtype=np.uint32))
        q_dev = put(q_all)
        raw_dev = put(raw_all)
        chosen_dev = put(chosen_all)
        scores8 = put(np.full((8, 16, 640), 0xFFFFFFFF, dtype=np.uint32))
        taken8 = put(np.zeros((8, 2, 4), dtype=np.uint32))
        zero512 = put(np.zeros((512,), dtype=np.float16))
        out_m8 = put(np.full((8, 16, 512), 0x7E00, dtype=np.uint16).view(np.float16))
        out_n8 = put(np.full((8, 16, 512), 0x7E00, dtype=np.uint16).view(np.float16))

        scores6 = put(np.full((6, 16, 640), 0xFFFFFFFF, dtype=np.uint32))
        taken6 = put(np.zeros((6, 2, 4), dtype=np.uint32))
        made6 = put(np.zeros((7, 512), dtype=np.float16))

        ring_m8, ring_n8 = [None] * 4, [None] * 4
        ring_m6, ring_n6 = [], []
        pos_d, val_d, ang_d, cache_d = [None] * 4, [None] * 4, [None] * 4, [None] * 4

        exp_m_parts, exp_n_parts = [], []

        for ci, (rc, q_c, raw_c, ring_c, pos_c, valid_c, ang_c, ch_c, cache_c) in enumerate(chat_data):
            ring_m8[ci] = put(ring_c.copy())
            ring_n8[ci] = put(ring_c.copy())
            rm6 = put(ring_c.copy())
            rn6 = put(ring_c.copy())
            ring_m6.append(rm6)
            ring_n6.append(rn6)

            pos_d[ci] = put(pos_c)
            val_d[ci] = put(valid_c)
            ang_d[ci] = put(ang_c)
            # Single-chat latent_mixed/latent_near read all 6 angle/raw slots (even invalid ones), so pass clean padded copies for reference.
            ang_ref = put(np.where(np.isnan(ang_c), 0.0, ang_c).astype(np.float32))
            q_ref = put(pad6(q_c))
            raw_ref = put(pad6(raw_c))
            ch_ref = put(pad6(ch_c, fill=-1))
            cache_d[ci] = put(cache_c)
            out_m6 = put(np.zeros((6, 16, 512), dtype=np.float16))
            out_n6 = put(np.zeros((6, 16, 512), dtype=np.float16))

            attn.door(
                "latent_mixed",
                status=status,
                query=q_ref,
                raw=raw_ref,
                norm=norm,
                ring=rm6,
                positions=pos_d[ci],
                valid=val_d[ci],
                sink=sink,
                angles=ang_ref,
                groups=groups,
                ratio=ratio,
                chosen=ch_ref,
                cache=cache_d[ci],
                scores=scores6,
                taken=taken6,
                made=made6,
                output=out_m6,
                late=0,
                sums=None,
                half=None,
                pre=None,
                mix=None,
            )()
            attn.door(
                "latent_near",
                status=status,
                query=q_ref,
                raw=raw_ref,
                norm=norm,
                ring=rn6,
                positions=pos_d[ci],
                valid=val_d[ci],
                sink=sink,
                angles=ang_ref,
                output=out_n6,
                late=0,
                sums=None,
                half=None,
                pre=None,
                mix=None,
            )()
            card.wait()
            np.testing.assert_array_equal(status.get(), [0])
            exp_m_parts.append(out_m6.get()[:rc].copy())
            exp_n_parts.append(out_n6.get()[:rc].copy())

        exp_m = np.concatenate(exp_m_parts, axis=0)
        exp_n = np.concatenate(exp_n_parts, axis=0)

        attn.door(
            "eight_mixed",
            status=status,
            rows=total_rows,
            counts=counts,
            groups=groups,
            ratio=ratio,
            query=q_dev,
            raw=raw_dev,
            norm=norm,
            sink=sink,
            chosen=chosen_dev,
            ring0=ring_m8[0],
            ring1=ring_m8[1],
            ring2=ring_m8[2],
            ring3=ring_m8[3],
            positions0=pos_d[0],
            positions1=pos_d[1],
            positions2=pos_d[2],
            positions3=pos_d[3],
            valid0=val_d[0],
            valid1=val_d[1],
            valid2=val_d[2],
            valid3=val_d[3],
            angles0=ang_d[0],
            angles1=ang_d[1],
            angles2=ang_d[2],
            angles3=ang_d[3],
            cache0=cache_d[0],
            cache1=cache_d[1],
            cache2=cache_d[2],
            cache3=cache_d[3],
            scores=scores8,
            taken=taken8,
            zero=zero512,
            output=out_m8,
        )()
        attn.door(
            "eight_near",
            status=status,
            rows=total_rows,
            counts=counts,
            query=q_dev,
            raw=raw_dev,
            norm=norm,
            sink=sink,
            ring0=ring_n8[0],
            ring1=ring_n8[1],
            ring2=ring_n8[2],
            ring3=ring_n8[3],
            positions0=pos_d[0],
            positions1=pos_d[1],
            positions2=pos_d[2],
            positions3=pos_d[3],
            valid0=val_d[0],
            valid1=val_d[1],
            valid2=val_d[2],
            valid3=val_d[3],
            angles0=ang_d[0],
            angles1=ang_d[1],
            angles2=ang_d[2],
            angles3=ang_d[3],
            output=out_n8,
        )()
        card.wait()
        np.testing.assert_array_equal(status.get(), [0])

        got_m = out_m8.get()
        got_n = out_n8.get()
        assert np.isfinite(got_m).all() and np.isfinite(got_n).all(), f"{label}: non-finite output"
        if any(s[2] != 0 for s in specs):
            assert np.any(got_m[:total_rows]) and np.any(got_n[:total_rows]), f"{label}: all-zero output"

        equal_bytes(f"{label} eight_mixed.output", got_m[:total_rows], exp_m)
        equal_bytes(f"{label} eight_near.output", got_n[:total_rows], exp_n)
        if total_rows < 8:
            assert not got_m[total_rows:].view(np.uint16).any(), f"{label}: trailing mixed rows not zeroed"
            assert not got_n[total_rows:].view(np.uint16).any(), f"{label}: trailing near rows not zeroed"
        for ci, (rc, _, _, ring_orig, _, valid_c, _, _, _) in enumerate(chat_data):
            equal_bytes(f"{label} eight_mixed.ring[{ci}]", ring_m8[ci].get(), ring_m6[ci].get())
            equal_bytes(f"{label} eight_near.ring[{ci}]", ring_n8[ci].get(), ring_n6[ci].get())
            if not valid_c[:rc].any():
                equal_bytes(f"{label} cancelled ring[{ci}] untouched (mixed)", ring_m8[ci].get(), ring_orig)
                equal_bytes(f"{label} cancelled ring[{ci}] untouched (near)", ring_n8[ci].get(), ring_orig)
        assert (scores8.get() == 0xFFFFFFFF).all(), f"{label}: scores8 not restored to Empty"
        assert not taken8.get().any(), f"{label}: taken8 not restored to 0"
        print(f"OK {label}: rows={total_rows} counts={counts} ratio={ratio} groups={groups}")
    finally:
        for r in rooms:
            r.free()


def check_invariance(card: Card, attn: Kind) -> None:
    """Verify a target chat's output and ring are bit-identical alone and in every slot (0..3) beside other chats."""
    rng = np.random.default_rng(777)
    groups, ratio = 4096, 1
    norm_h = rng.uniform(0.6, 1.4, (512,)).astype(np.float32)
    sink_h = rng.uniform(-1.5, 1.5, (16,)).astype(np.float32)

    target_rc, target_pos = 2, 3100
    t_q = rng.normal(0.0, 0.4, (target_rc, 16, 512)).astype(np.float16)
    t_raw = rng.normal(0.0, 0.5, (target_rc, 512)).astype(np.float16)
    t_ring = rng.normal(0.0, 0.5, (256, 512)).astype(np.float16)
    t_pos = np.array([target_pos, target_pos + 1, 0, 0, 0, 0], dtype=np.int64)
    t_val = np.array([1, 1, 0, 0, 0, 0], dtype=np.uint8)
    t_ang = np.zeros((6, 64), dtype=np.float32)
    t_ang[:target_rc] = make_angles(rng, target_rc)
    t_ch = make_chosen(rng, target_rc, target_pos, ratio, groups)
    t_cache = make_cache(rng, groups)

    # Reference alone via latent_mixed and latent_near.
    rooms: list[Room] = []
    def put(a: np.ndarray) -> Room:
        r = Room(card, a)
        rooms.append(r)
        return r

    try:
        norm = put(norm_h)
        sink = put(sink_h)
        status = put(np.zeros(1, dtype=np.uint32))
        ref_rm = put(t_ring.copy())
        ref_rn = put(t_ring.copy())
        ref_om = put(np.zeros((6, 16, 512), dtype=np.float16))
        ref_on = put(np.zeros((6, 16, 512), dtype=np.float16))
        attn.door(
            "latent_mixed",
            status=status,
            query=put(pad6(t_q)),
            raw=put(pad6(t_raw)),
            norm=norm,
            ring=ref_rm,
            positions=put(t_pos),
            valid=put(t_val),
            sink=sink,
            angles=put(t_ang),
            groups=groups,
            ratio=ratio,
            chosen=put(pad6(t_ch, -1)),
            cache=put(t_cache),
            scores=put(np.full((6, 16, 640), 0xFFFFFFFF, dtype=np.uint32)),
            taken=put(np.zeros((6, 2, 4), dtype=np.uint32)),
            made=put(np.zeros((7, 512), dtype=np.float16)),
            output=ref_om,
            late=0,
            sums=None,
            half=None,
            pre=None,
            mix=None,
        )()
        attn.door(
            "latent_near",
            status=status,
            query=put(pad6(t_q)),
            raw=put(pad6(t_raw)),
            norm=norm,
            ring=ref_rn,
            positions=put(t_pos),
            valid=put(t_val),
            sink=sink,
            angles=put(t_ang),
            output=ref_on,
            late=0,
            sums=None,
            half=None,
            pre=None,
            mix=None,
        )()
        card.wait()
        alone_m = ref_om.get()[:target_rc].copy()
        alone_n = ref_on.get()[:target_rc].copy()
        alone_rm = ref_rm.get().copy()
        alone_rn = ref_rn.get().copy()

        # Place target in every slot 0, 1, 2, 3 beside 3 distinct decoy chats (2+2+2+2 = 8 rows).
        scores8 = put(np.full((8, 16, 640), 0xFFFFFFFF, dtype=np.uint32))
        taken8 = put(np.zeros((8, 2, 4), dtype=np.uint32))
        zero512 = put(np.zeros((512,), dtype=np.float16))
        for slot in range(4):
            qs, raws, chs = [], [], []
            r_m, r_n, ps, vs, ans, cs = [], [], [], [], [], []
            for k in range(4):
                if k == slot:
                    qs.append(t_q)
                    raws.append(t_raw)
                    chs.append(t_ch)
                    r_m.append(put(t_ring.copy()))
                    r_n.append(put(t_ring.copy()))
                    ps.append(put(t_pos))
                    vs.append(put(t_val))
                    ans.append(put(t_ang))
                    cs.append(put(t_cache))
                else:
                    dp = [5, 800, 3900][k % 3]
                    qs.append(rng.normal(0.0, 0.4, (2, 16, 512)).astype(np.float16))
                    raws.append(rng.normal(0.0, 0.5, (2, 512)).astype(np.float16))
                    chs.append(make_chosen(rng, 2, dp, ratio, groups))
                    r_m.append(put(rng.normal(0.0, 0.5, (256, 512)).astype(np.float16)))
                    r_n.append(put(rng.normal(0.0, 0.5, (256, 512)).astype(np.float16)))
                    ps.append(put(np.array([dp, dp + 1, 0, 0, 0, 0], dtype=np.int64)))
                    vs.append(put(np.array([1, 1, 0, 0, 0, 0], dtype=np.uint8)))
                    da = np.zeros((6, 64), dtype=np.float32)
                    da[:2] = make_angles(rng, 2)
                    ans.append(put(da))
                    cs.append(put(make_cache(rng, groups)))
            om8 = put(np.zeros((8, 16, 512), dtype=np.float16))
            on8 = put(np.zeros((8, 16, 512), dtype=np.float16))
            attn.door(
                "eight_mixed",
                status=status,
                rows=8,
                counts=(2, 2, 2, 2),
                groups=groups,
                ratio=ratio,
                query=put(np.concatenate(qs, axis=0)),
                raw=put(np.concatenate(raws, axis=0)),
                norm=norm,
                sink=sink,
                chosen=put(np.concatenate(chs, axis=0)),
                ring0=r_m[0],
                ring1=r_m[1],
                ring2=r_m[2],
                ring3=r_m[3],
                positions0=ps[0],
                positions1=ps[1],
                positions2=ps[2],
                positions3=ps[3],
                valid0=vs[0],
                valid1=vs[1],
                valid2=vs[2],
                valid3=vs[3],
                angles0=ans[0],
                angles1=ans[1],
                angles2=ans[2],
                angles3=ans[3],
                cache0=cs[0],
                cache1=cs[1],
                cache2=cs[2],
                cache3=cs[3],
                scores=scores8,
                taken=taken8,
                zero=zero512,
                output=om8,
            )()
            attn.door(
                "eight_near",
                status=status,
                rows=8,
                counts=(2, 2, 2, 2),
                query=put(np.concatenate(qs, axis=0)),
                raw=put(np.concatenate(raws, axis=0)),
                norm=norm,
                sink=sink,
                ring0=r_n[0],
                ring1=r_n[1],
                ring2=r_n[2],
                ring3=r_n[3],
                positions0=ps[0],
                positions1=ps[1],
                positions2=ps[2],
                positions3=ps[3],
                valid0=vs[0],
                valid1=vs[1],
                valid2=vs[2],
                valid3=vs[3],
                angles0=ans[0],
                angles1=ans[1],
                angles2=ans[2],
                angles3=ans[3],
                output=on8,
            )()
            card.wait()
            np.testing.assert_array_equal(status.get(), [0])
            off = slot * 2
            equal_bytes(f"invariance mixed slot {slot}", om8.get()[off : off + 2], alone_m)
            equal_bytes(f"invariance near slot {slot}", on8.get()[off : off + 2], alone_n)
            equal_bytes(f"invariance mixed ring slot {slot}", r_m[slot].get(), alone_rm)
            equal_bytes(f"invariance near ring slot {slot}", r_n[slot].get(), alone_rn)
        print("OK invariance: target chat bit-identical alone and in slots 0..3")
    finally:
        for r in rooms:
            r.free()


def check_faults(card: Card, attn: Kind) -> None:
    """Planted faults: every bad input must be refused or set the exact status code."""
    rng = np.random.default_rng(9001)
    groups, ratio = 1024, 1
    rooms: list[Room] = []
    def put(a: np.ndarray) -> Room:
        r = Room(card, a)
        rooms.append(r)
        return r

    try:
        status = put(np.zeros(1, dtype=np.uint32))
        q = put(rng.normal(0, 0.3, (6, 16, 512)).astype(np.float16))
        raw = put(rng.normal(0, 0.4, (6, 512)).astype(np.float16))
        norm = put(rng.uniform(0.5, 1.5, (512,)).astype(np.float32))
        sink = put(rng.uniform(-1, 1, (16,)).astype(np.float32))
        ch_h = make_chosen(rng, 6, 500, ratio, groups)
        ch = put(ch_h.copy())
        rings = [put(rng.normal(0, 0.3, (256, 512)).astype(np.float16)) for _ in range(3)]
        pos_h = [np.array([500, 501, 0, 0, 0, 0], dtype=np.int64) for _ in range(3)]
        ps = [put(p.copy()) for p in pos_h]
        vs = [put(np.array([1, 1, 0, 0, 0, 0], dtype=np.uint8)) for _ in range(3)]
        ans = [put(make_angles(rng, 6)) for _ in range(3)]
        cs = [put(make_cache(rng, groups)) for _ in range(3)]
        scores8 = put(np.full((8, 16, 640), 0xFFFFFFFF, dtype=np.uint32))
        taken8 = put(np.zeros((8, 2, 4), dtype=np.uint32))
        zero512 = put(np.zeros((512,), dtype=np.float16))
        out = put(np.zeros((8, 16, 512), dtype=np.float16))

        base_m = dict(
            status=status,
            rows=6,
            counts=(2, 2, 2, 0),
            groups=groups,
            ratio=ratio,
            query=q,
            raw=raw,
            norm=norm,
            sink=sink,
            chosen=ch,
            ring0=rings[0],
            ring1=rings[1],
            ring2=rings[2],
            ring3=None,
            positions0=ps[0],
            positions1=ps[1],
            positions2=ps[2],
            positions3=None,
            valid0=vs[0],
            valid1=vs[1],
            valid2=vs[2],
            valid3=None,
            angles0=ans[0],
            angles1=ans[1],
            angles2=ans[2],
            angles3=None,
            cache0=cs[0],
            cache1=cs[1],
            cache2=cs[2],
            cache3=None,
            scores=scores8,
            taken=taken8,
            zero=zero512,
            output=out,
        )
        base_n = {k: v for k, v in base_m.items() if k not in ("groups", "ratio", "chosen", "cache0", "cache1", "cache2", "cache3", "scores", "taken", "zero")}

        # 1. Host refusal: sum(counts) != rows
        for door_name, kw in (("eight_mixed", {**base_m, "counts": (2, 2, 1, 0)}), ("eight_near", {**base_n, "counts": (3, 3, 1, 0)})):
            try:
                attn.door(door_name, **kw)()
                raise AssertionError(f"{door_name} accepted mismatched counts sum")
            except RuntimeError:
                pass

        # 2. Host refusal: nonzero count after zero
        try:
            attn.door("eight_mixed", **{**base_m, "counts": (2, 0, 4, 0)})()
            raise AssertionError("eight_mixed accepted gap in counts")
        except RuntimeError:
            pass

        # 3. Host refusal: missing pointer for active chat
        for missing in ("ring1", "cache2", "angles1"):
            try:
                attn.door("eight_mixed", **{**base_m, missing: None})()
                raise AssertionError(f"eight_mixed accepted missing {missing}")
            except RuntimeError:
                pass
        try:
            attn.door("eight_near", **{**base_n, "ring2": None})()
            raise AssertionError("eight_near accepted missing ring2")
        except RuntimeError:
            pass

        # 4. Device fault: OOB position on chat 2 -> status 14 (mixed & near)
        bad_p = pos_h[2].copy()
        bad_p[0] = 1048576
        ps[2].put(bad_p)
        status.put(np.zeros(1, dtype=np.uint32))
        attn.door("eight_mixed", **base_m)()
        card.wait()
        np.testing.assert_array_equal(status.get(), [14])
        status.put(np.zeros(1, dtype=np.uint32))
        attn.door("eight_near", **base_n)()
        card.wait()
        np.testing.assert_array_equal(status.get(), [14])
        ps[2].put(pos_h[2])

        # 5. Device fault: non-consecutive position on chat 1 -> status 14
        bad_p = pos_h[1].copy()
        bad_p[1] = bad_p[0] + 2
        ps[1].put(bad_p)
        status.put(np.zeros(1, dtype=np.uint32))
        attn.door("eight_mixed", **base_m)()
        card.wait()
        np.testing.assert_array_equal(status.get(), [14])
        ps[1].put(pos_h[1])

        # 6. Device fault: OOB chosen index on chat 2 -> status 16
        bad_ch = ch_h.copy()
        bad_ch[5, 7] = groups
        ch.put(bad_ch)
        status.put(np.zeros(1, dtype=np.uint32))
        attn.door("eight_mixed", **base_m)()
        card.wait()
        np.testing.assert_array_equal(status.get(), [16])
        ch.put(ch_h)

        # 7. Isolation fault: corrupt chat 1's cache -> ONLY chat 1's output changes, chats 0 and 2 stay bit-identical.
        status.put(np.zeros(1, dtype=np.uint32))
        attn.door("eight_mixed", **base_m)()
        card.wait()
        clean_out = out.get().copy()
        c1 = cs[1].get()
        c1[:, :256] ^= 0xFF
        cs[1].put(c1)
        attn.door("eight_mixed", **base_m)()
        card.wait()
        corrupt_out = out.get().copy()
        equal_bytes("fault isolation chat 0", corrupt_out[0:2], clean_out[0:2])
        equal_bytes("fault isolation chat 2", corrupt_out[4:6], clean_out[4:6])
        assert not np.array_equal(corrupt_out[2:4].view(np.uint16), clean_out[2:4].view(np.uint16)), "corrupted chat 1 cache not detected"

        print("OK faults: all 8 planted fault classes caught")
    finally:
        for r in rooms:
            r.free()


def bench_v100(card: Card, attn: Kind) -> None:
    """Alternating-lap timing on V100 across 12 cold layers for 2, 3, and 4 chats (8 rows total)."""
    layers = 12
    groups = 32768
    ratio = 1
    rng = np.random.default_rng(2027)
    print(f"V100 cold-layer timing: {layers} layers, groups={groups}, ratio={ratio}", flush=True)

    for label, specs in (
        ("2chats(4+4)", [(4, 24000), (4, 12000)]),
        ("3chats(3+3+2)", [(3, 28000), (3, 14000), (2, 1800)]),
        ("4chats(2+2+2+2)", [(2, 30000), (2, 18000), (2, 6000), (2, 900)]),
    ):
        total_rows = sum(rc for rc, _ in specs)
        counts = tuple([rc for rc, _ in specs] + [0] * (4 - len(specs)))
        rooms: list[Room] = []
        def put(a: np.ndarray) -> Room:
            r = Room(card, a)
            rooms.append(r)
            return r

        try:
            status = put(np.zeros(1, dtype=np.uint32))
            scores6 = put(np.full((6, 16, 640), 0xFFFFFFFF, dtype=np.uint32))
            taken6 = put(np.zeros((6, 2, 4), dtype=np.uint32))
            made6 = put(np.zeros((7, 512), dtype=np.float16))
            scores8 = put(np.full((8, 16, 640), 0xFFFFFFFF, dtype=np.uint32))
            taken8 = put(np.zeros((8, 2, 4), dtype=np.uint32))
            zero512 = put(np.zeros((512,), dtype=np.float16))

            # Share 4 distinct realistic cold caches across chats per layer group (4 x 32768 x 356 B = 46 MB per 4-chat set,
            # use 4 distinct sets of 32768 groups = 186 MB total so every layer reads cold DRAM).
            layer_caches = [
                [put(make_cache(rng, groups)) for _ in range(len(specs))]
                for _ in range(4)
            ]

            old_mixed_calls, new_mixed_calls = [], []
            old_near_calls, new_near_calls = [], []
            check_pairs_m, check_pairs_n = [], []

            for l in range(layers):
                norm = put(rng.uniform(0.5, 1.5, (512,)).astype(np.float32))
                sink = put(rng.uniform(-2.0, 2.0, (16,)).astype(np.float32))
                q_parts, raw_parts, ch_parts = [], [], []
                rm8, rn8, ps, vs, ans, cs = [None] * 4, [None] * 4, [None] * 4, [None] * 4, [None] * 4, [None] * 4
                q_refs, raw_refs, ch_refs, rm6s, rn6s, om6s, on6s = [], [], [], [], [], [], []
                for ci, (rc, pos0) in enumerate(specs):
                    q_c = rng.normal(0.0, 0.4, (rc, 16, 512)).astype(np.float16)
                    raw_c = rng.normal(0.0, 0.5, (rc, 512)).astype(np.float16)
                    ring_c = rng.normal(0.0, 0.5, (256, 512)).astype(np.float16)
                    pos_c = np.zeros(6, dtype=np.int64)
                    val_c = np.zeros(6, dtype=np.uint8)
                    for r in range(rc):
                        pos_c[r] = pos0 + r
                        val_c[r] = 1
                    ang_c = make_angles(rng, 6)
                    ch_c = make_chosen(rng, rc, pos0, ratio, groups)

                    q_parts.append(q_c)
                    raw_parts.append(raw_c)
                    ch_parts.append(ch_c)
                    rm8[ci] = put(ring_c.copy())
                    rn8[ci] = put(ring_c.copy())
                    rm6s.append(put(ring_c.copy()))
                    rn6s.append(put(ring_c.copy()))
                    ps[ci] = put(pos_c)
                    vs[ci] = put(val_c)
                    ans[ci] = put(ang_c)
                    cs[ci] = layer_caches[l % 4][ci]
                    q_refs.append(put(pad6(q_c)))
                    raw_refs.append(put(pad6(raw_c)))
                    ch_refs.append(put(pad6(ch_c, -1)))
                    om6s.append(put(np.zeros((6, 16, 512), dtype=np.float16)))
                    on6s.append(put(np.zeros((6, 16, 512), dtype=np.float16)))

                q_dev = put(np.concatenate(q_parts, axis=0))
                raw_dev = put(np.concatenate(raw_parts, axis=0))
                ch_dev = put(np.concatenate(ch_parts, axis=0))
                om8 = put(np.zeros((total_rows, 16, 512), dtype=np.float16))
                on8 = put(np.zeros((total_rows, 16, 512), dtype=np.float16))

                for ci in range(len(specs)):
                    old_mixed_calls.append(
                        attn.door(
                            "latent_mixed",
                            status=status,
                            query=q_refs[ci],
                            raw=raw_refs[ci],
                            norm=norm,
                            ring=rm6s[ci],
                            positions=ps[ci],
                            valid=vs[ci],
                            sink=sink,
                            angles=ans[ci],
                            groups=groups,
                            ratio=ratio,
                            chosen=ch_refs[ci],
                            cache=cs[ci],
                            scores=scores6,
                            taken=taken6,
                            made=made6,
                            output=om6s[ci],
                            late=0,
                            sums=None,
                            half=None,
                            pre=None,
                            mix=None,
                        )
                    )
                    old_near_calls.append(
                        attn.door(
                            "latent_near",
                            status=status,
                            query=q_refs[ci],
                            raw=raw_refs[ci],
                            norm=norm,
                            ring=rn6s[ci],
                            positions=ps[ci],
                            valid=vs[ci],
                            sink=sink,
                            angles=ans[ci],
                            output=on6s[ci],
                            late=0,
                            sums=None,
                            half=None,
                            pre=None,
                            mix=None,
                        )
                    )

                new_mixed_calls.append(
                    attn.door(
                        "eight_mixed",
                        status=status,
                        rows=total_rows,
                        counts=counts,
                        groups=groups,
                        ratio=ratio,
                        query=q_dev,
                        raw=raw_dev,
                        norm=norm,
                        sink=sink,
                        chosen=ch_dev,
                        ring0=rm8[0],
                        ring1=rm8[1],
                        ring2=rm8[2],
                        ring3=rm8[3],
                        positions0=ps[0],
                        positions1=ps[1],
                        positions2=ps[2],
                        positions3=ps[3],
                        valid0=vs[0],
                        valid1=vs[1],
                        valid2=vs[2],
                        valid3=vs[3],
                        angles0=ans[0],
                        angles1=ans[1],
                        angles2=ans[2],
                        angles3=ans[3],
                        cache0=cs[0],
                        cache1=cs[1],
                        cache2=cs[2],
                        cache3=cs[3],
                        scores=scores8,
                        taken=taken8,
                        zero=zero512,
                        output=om8,
                    )
                )
                new_near_calls.append(
                    attn.door(
                        "eight_near",
                        status=status,
                        rows=total_rows,
                        counts=counts,
                        query=q_dev,
                        raw=raw_dev,
                        norm=norm,
                        sink=sink,
                        ring0=rn8[0],
                        ring1=rn8[1],
                        ring2=rn8[2],
                        ring3=rn8[3],
                        positions0=ps[0],
                        positions1=ps[1],
                        positions2=ps[2],
                        positions3=ps[3],
                        valid0=vs[0],
                        valid1=vs[1],
                        valid2=vs[2],
                        valid3=vs[3],
                        angles0=ans[0],
                        angles1=ans[1],
                        angles2=ans[2],
                        angles3=ans[3],
                        output=on8,
                    )
                )
                if l == 0:
                    check_pairs_m.append((om8, om6s, specs))
                    check_pairs_n.append((on8, on6s, specs))

            def run_all(fns: list) -> None:
                for fn in fns:
                    fn()

            for kind, old_fns, new_fns, pairs in (
                ("mixed", old_mixed_calls, new_mixed_calls, check_pairs_m),
                ("near", old_near_calls, new_near_calls, check_pairs_n),
            ):
                # Warm up + verify exact bytes.
                run_all(old_fns)
                run_all(new_fns)
                card.wait()
                np.testing.assert_array_equal(status.get(), [0])
                for out8, out6s, sp in pairs:
                    exp = np.concatenate([o.get()[:rc] for o, (rc, _) in zip(out6s, sp)], axis=0)
                    equal_bytes(f"bench {label} {kind}", out8.get(), exp)

                t_old, t_new = [], []
                for lap in range(7):
                    order = ((0, old_fns, t_old), (1, new_fns, t_new)) if lap % 2 == 0 else ((1, new_fns, t_new), (0, old_fns, t_old))
                    for _, fns, dst in order:
                        dst.append(card.microseconds(lambda f=fns: run_all(f), 5) / layers)
                mo, mn = median(t_old), median(t_new)
                print(
                    f"TIME {kind:5s} {label:16s} old={mo:6.2f} us/L  new={mn:6.2f} us/L  delta={mo - mn:+6.2f} us/L ({mo / mn:.2f}x)  "
                    f"old_laps={[round(x, 2) for x in t_old]}  new_laps={[round(x, 2) for x in t_new]}",
                    flush=True,
                )
        finally:
            for r in rooms:
                r.free()


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("usage: round_eight_attend.py BUILD_DIR [--times]")
    build = Path(sys.argv[1])
    times = "--times" in sys.argv[2:]
    card = Card(0)
    print(f"{card.name} {build}", flush=True)
    attn = Kind(card, build, "attention")

    # Core mixes: 1, 2, 3, 4 chats with diverse lengths, ratios, cancellations, and boundary positions.
    check_mix(card, attn, "2chats_extreme_r1", [(4, 5, None), (4, 4000, None)], groups=4096, ratio=1, seed=101)
    check_mix(card, attn, "3chats_mix_r2", [(3, 0, None), (3, 180, None), (2, 7500, None)], groups=4096, ratio=2, seed=102)
    check_mix(card, attn, "4chats_2222_r1", [(2, 12, None), (2, 255, None), (2, 256, None), (2, 3900, None)], groups=4096, ratio=1, seed=103)
    check_mix(card, attn, "2chats_6_2_endroom_r2", [(6, 1048570, None), (2, 3, None)], groups=524288, ratio=2, seed=104)
    check_mix(card, attn, "4chats_5111_r2", [(5, 900, None), (1, 0, None), (1, 127, None), (1, 2000, None)], groups=2048, ratio=2, seed=105)
    check_mix(card, attn, "3chats_161_cancel", [(1, 40, 0), (6, 500, None), (1, 1500, None)], groups=2048, ratio=1, seed=106)
    check_mix(card, attn, "4chats_partial_valid", [(2, 50, 0b01), (2, 300, 0b10), (2, 1000, 0b00), (2, 2500, 0b11)], groups=4096, ratio=1, seed=107)
    check_mix(card, attn, "1chat_6rows", [(6, 1200, None)], groups=2048, ratio=1, seed=108)
    check_mix(card, attn, "1chat_1row", [(1, 0, None)], groups=512, ratio=2, seed=109)
    # Huge 500,000-group cache beside a tiny 100-token chat (verifies 64-bit pointer stride & mixed lengths).
    rng_big = np.random.default_rng(202)
    big_cache = make_cache(rng_big, 500000)
    small_cache = make_cache(rng_big, 500000)
    check_mix(
        card,
        attn,
        "2chats_500k_vs_100",
        [(3, 100, None), (5, 499990, None)],
        groups=500000,
        ratio=1,
        seed=203,
        caches_host=[small_cache, big_cache],
    )
    del big_cache, small_cache

    check_invariance(card, attn)
    check_faults(card, attn)

    if times:
        if "V100" not in card.name:
            raise SystemExit("--times requires a V100")
        bench_v100(card, attn)
    print("ALL PASS", flush=True)


if __name__ == "__main__":
    main()
