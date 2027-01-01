# SPDX-License-Identifier: Apache-2.0
"""trellis.py LIB_DIR [DATA_DIR] [--v8 EXL3_SPLIT_PROMPT_SO] [--spoil sign|scale|width] [--times]

Test `experts.crew_six`, `experts.exl3_read` and `experts.mixed_read` against an independent FP64
NumPy reference built directly from the EXL3 (`exl3-8r-v3`) and NVFP4 (`words.rs`) format
specifications, and against bit-exact SHA-256 checksums recorded from the superseded
`mixed_six + exl3_six` pair before its removal.

Covers all five legal EXL3 width pairs (2/2, 2/3, 3/3, 3/4, 4/4), both 4-block and 5-block expert
parts, one to six rows across four mixes (all-native, 3/4 native, half, all-EXL3), real L14-tp0
experts, sentinel checks for uncomputed routes, spoiled sign/scale/width checks, corrupt-word
house fault codes (22/26/31/32) with no out-of-bounds reads, and 200 back-to-back random launches.
"""
from __future__ import annotations

import ctypes as C
import hashlib
import json
import os
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "kernels" / "test"))
from card import Card, Kind, Room  # noqa: E402

H = 5120
TOP = 6
EXPERTS = 384
BLOCK = 128
MOST = 5
WIDE = MOST * BLOCK
SCALES = H + WIDE
UNIT_WORDS = H * BLOCK // 32
INDEX_BYTES = 2048
ROUTE_BYTES = 4 * H + 2 * 16 * WIDE + 2 * WIDE

READ_INDEX_BYTES = 524288
READ_PART_BYTES = 4 * H + 2 * WIDE
READ_MAX_SLOTS = 8448

NATIVE_COLUMN = np.array([8 * ((l >> 2) & 3) + (l & 3) + 4 * (l >> 4) for l in range(32)], np.int32)
NATIVE_ORDER = np.array([0, 2, 4, 6, 1, 3, 5, 7, 8, 10, 12, 14, 9, 11, 13, 15], np.int32)
E2M1_LUT = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], np.float64)
QUARTER_BYTES = 4538368
SENTINEL_U16 = np.uint16(0x7BFF)  # 65504.0 (max finite FP16), impossible for any valid route

# House local expert fault codes (crates/card/src/peers.rs).
FAULT_BAD_EXPERT = 22
FAULT_BAD_PLACEMENT = 26
FAULT_BAD_BLOCKS = 31
FAULT_BAD_BITS = 32

# Exact SHA-256 sums of `(ids, weights, routes, shared, pre, mix)` recorded from the superseded
# two-launch pair (`mixed_six + exl3_six`, commit e73e212e, `build_crew_fixture(seed=31337)`,
# RTX 3090 running `compute_70` PTX, lane job 21). Keyed by GPU model because Volta `sm_70`
# native `mma.m8n8k4` and `MUFU.EX2` differ by ~1 ULP from Ampere `sm_86` PTX emulation (seen in
# FP64 relative errors 0.000585 vs 0.000586 on `shared` and 0.000531 vs 0.000532 on `exl3`).
PAIR_SHA256: dict[str, dict[tuple[str, int], str]] = {
    "NVIDIA GeForce RTX 3090": {
        ("all_native", 1): "80b6467a8c220490186a2b6092f485cc36267859a91bcf02d5b7e3b0175a9232",
        ("all_native", 2): "12c1e4b74aa1c9b2035ff5538e69324d4d54e1c30d216f1209e6b9dc480b6507",
        ("all_native", 3): "9486d6d13bba16ee65ae13b45576f4147729ad53a87e70c8cd69c4040712be37",
        ("all_native", 4): "46c211b0e0eeecb1c661346f5d01fe9b2281b00e3ad24994adb29b63fe32e59d",
        ("all_native", 5): "fcba99848c603d919ea5e0f8aee82c48d889d46692e9ef062b9201baaf3e4057",
        ("all_native", 6): "2877f6a97a4b917f36defb220082e4f7892478561ceef1579e1562fe38887fc3",
        ("three_quarter_native", 1): "c15eaf1646aef06b026c16c4a181b60ff5fb8b2d7b5e4e22185d33c9182a552a",
        ("three_quarter_native", 2): "57eef7cf8e169e87a9c99d5e3fc1874f6c63b0ae9b316e107d788bf5cee03813",
        ("three_quarter_native", 3): "4b424f1ce665f3f6e3db515c42eaf065dc8504eb05c7aaab84f7ea24efc74675",
        ("three_quarter_native", 4): "7ab230df50ab4fafdc5221d72394e9d45e8a22cd1c04273adefa76833fc233b8",
        ("three_quarter_native", 5): "d688aabb931fab0f7228860a08e076a28b2eb276f5eda4812c769a44ba47627a",
        ("three_quarter_native", 6): "ae73b9ae0573b667e6a6c4bbd65c2c2592d142f08a8d67055bacb221a74b7afc",
        ("half_native", 1): "bb9e49107542374a875fe5b02929451e6e6926143caa284008a9db5173808287",
        ("half_native", 2): "2ce226a1fe9a28da574f2508eb968d6cf0679829bc71648dff9b9ba9ed65dd3d",
        ("half_native", 3): "1a9a6dadc303a344a8631139e682e308087458396be106f04189b4261e887e6e",
        ("half_native", 4): "33f8a007b684c4947d4fd1f24cf19cd7dbf4bd268fc91216519e9bff700e4ac0",
        ("half_native", 5): "9bb8788da4177d3d81af786c0370934d360bbe92907362ba2edb108e64e459d8",
        ("half_native", 6): "aa700499f2185aa9505e50a20c16ba0aaade448759e8a134082fb18b3a31178b",
        ("all_exl3", 1): "1644fbab8a7ccc3684f76407b22b9424efa84d9679480a8ff4d73a6803703c1a",
        ("all_exl3", 2): "0748832425ee78c5175609a94d8d168bf4dda6471078a85941653767de8596b0",
        ("all_exl3", 3): "550766f26b9daa001376d4d035b312c123f7ed830ac914d86f0927c8a3cbfad2",
        ("all_exl3", 4): "3d357c35e0971bb3ac946dc1cfbbaf82a2645de24d02a1432958ed828ede6109",
        ("all_exl3", 5): "86e88d90757adf0c0a610673133bd2dd857f06ab9bd3bd58face9ec4c638753e",
        ("all_exl3", 6): "130ce752e5aadae49159e787c23d91f7a4b4802689a4bc9f30e26960eceb02a6",
    },
}


def mul1_table() -> np.ndarray:
    """ExLlamaV3 `mul1` codebook from the specification: [65536] float64."""
    x = (np.arange(65536, dtype=np.uint64) * np.uint64(0x83DCD12D)) & np.uint64(0xFFFFFFFF)
    total = sum(((x >> np.uint64(s)) & np.uint64(255)).astype(np.float64) for s in (0, 8, 16, 24))
    step, bias = (float(np.array(v, np.uint16).view(np.float16)) for v in (0x1EEE, 0xC931))
    return ((1024.0 + total) * step + bias).astype(np.float16).astype(np.float64)


def tile_slots() -> np.ndarray:
    """Row-major position inside a 16x16 tile for ring index 0..255."""
    t, j = np.divmod(np.arange(256), 8)
    return ((t % 4) * 2 + (j & 1) + np.where(j & 2, 8, 0)) * 16 + t // 4 + np.where(j & 4, 8, 0)


def sylvester128() -> np.ndarray:
    """Normalized 128x128 Sylvester Walsh-Hadamard matrix in FP64."""
    h = np.ones((1, 1), np.float64)
    while len(h) < 128:
        h = np.block([[h, h], [h, -h]])
    return h / np.sqrt(128.0)


TABLE = mul1_table()
SLOTS = tile_slots()
H128 = sylvester128()


def decode_matrix_f64(tr_u32: np.ndarray, suh: np.ndarray, svh: np.ndarray, bits: int) -> np.ndarray:
    """Decode one strip-major EXL3 matrix part into FP64 `[inputs, outputs]` from the format spec."""
    inp, outp = len(suh), len(svh)
    strips = tr_u32.reshape(outp // 32, inp // 16, 2, 8 * bits)
    # Rearrange to [inp/16, outp/16, 8*bits] of u32 tiles.
    tiles_u32 = strips.transpose(1, 0, 2, 3).reshape(-1, 8 * bits).astype(np.uint64)
    w_idx, off = np.divmod(((np.arange(1, 257) * bits) - 16) % (256 * bits), 32)
    pair = (tiles_u32[:, w_idx] << np.uint64(32)) | tiles_u32[:, (w_idx + 1) % (8 * bits)]
    states = ((pair >> (np.uint64(48) - off.astype(np.uint64))) & np.uint64(0xFFFF)).astype(np.int64)
    vals = TABLE[states]
    mat = np.empty_like(vals)
    mat[:, SLOTS] = vals
    w = mat.reshape(inp // 16, outp // 16, 16, 16).transpose(0, 2, 1, 3).reshape(inp, outp)
    w = np.matmul(H128, w.reshape(inp // 128, 128, outp)).reshape(inp, outp)
    w = np.matmul(w.reshape(inp, outp // 128, 128), H128).reshape(inp, outp)
    return w * suh.astype(np.float64)[:, None] * svh.astype(np.float64)[None, :]


def build_synthetic_bank(seed: int = 20261231) -> tuple[dict[str, np.ndarray], list[tuple[np.ndarray, np.ndarray, np.ndarray]]]:
    """Synthetic `exl3-8r-v3` bank (rank 0) covering all 5 widths x {4, 5} blocks with real-scale values."""
    rng = np.random.default_rng(seed)
    spec = [
        (2, 2, 2), (3, 2, 2),
        (8, 2, 3), (9, 2, 3),
        (12, 3, 3), (15, 3, 3),
        (30, 3, 4), (31, 3, 4),
        (40, 4, 4), (41, 4, 4),
    ]
    held = len(spec)
    local = np.full(EXPERTS, -1, np.int32)
    blocks = np.empty(held, np.int32)
    bits = np.empty((2, held), np.int32)
    for slot, (eid, gbits, dbits) in enumerate(spec):
        local[eid] = slot
        blocks[slot] = 5 if eid % 2 == 0 else 4
        bits[0, slot] = gbits
        bits[1, slot] = dbits
    lengths = bits[[0, 0, 1]].astype(np.int64) * blocks[None, :] * UNIT_WORDS
    off = (lengths.cumsum() - lengths.ravel()).reshape(3, held).astype(np.uint64)
    total_words = int(lengths.sum())
    tr = rng.integers(0, 1 << 32, size=total_words, dtype=np.uint32)
    scales = np.zeros((3, held, SCALES), np.float16)
    decoded: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for slot in range(held):
        hidden = int(blocks[slot]) * BLOCK
        for j in range(3):
            inp, outp = (hidden, H) if j == 2 else (H, hidden)
            suh = (rng.standard_normal(inp) * 0.023).astype(np.float16)
            svh = (rng.choice([-1.0, 1.0], size=outp) * (1.0 + 0.05 * rng.standard_normal(outp))).astype(np.float16)
            scales[j, slot, :inp] = suh
            out_off = WIDE if j == 2 else H
            scales[j, slot, out_off : out_off + outp] = svh
        mats = []
        for j in range(3):
            inp, outp = (hidden, H) if j == 2 else (H, hidden)
            b = int(bits[1 if j == 2 else 0, slot])
            st = int(off[j, slot])
            ln = b * int(blocks[slot]) * UNIT_WORDS
            out_off = WIDE if j == 2 else H
            mats.append(decode_matrix_f64(tr[st : st + ln], scales[j, slot, :inp], scales[j, slot, out_off : out_off + outp], b))
        decoded.append((mats[0], mats[1], mats[2]))
    bank = {"local": local, "blocks": blocks, "bits": bits, "off": off, "scales": scales, "tr": tr}
    return bank, decoded


def read_safetensors(path: Path) -> dict[str, np.ndarray]:
    dtypes = {"I16": "<i2", "F16": "<f2", "I32": "<i4", "I64": "<i8", "U8": "u1", "F32": "<f4"}
    raw = path.read_bytes()
    n = struct.unpack("<Q", raw[:8])[0]
    head = json.loads(raw[8 : 8 + n])
    head.pop("__metadata__", None)
    return {
        k: np.frombuffer(raw[8 + n + v["data_offsets"][0] : 8 + n + v["data_offsets"][1]], dtypes[v["dtype"]]).reshape(v["shape"]).copy()
        for k, v in head.items()
    }


def reference_read(
    x_f16: np.ndarray,
    ids: np.ndarray,
    gains: np.ndarray,
    local: np.ndarray,
    decoded: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
) -> np.ndarray:
    """Vectorized independent FP64 reference for `exl3_read`: weighted sum per row `[rows, 5120]`."""
    x = x_f16.astype(np.float64)
    rows = x.shape[0]
    out = np.zeros((rows, H), np.float64)
    flat_ids = ids.reshape(-1)
    flat_gains = gains.reshape(-1).astype(np.float64)
    flat_slots = local[flat_ids]
    for slot in np.unique(flat_slots):
        if slot < 0:
            continue
        idxs = np.flatnonzero(flat_slots == slot)
        toks = idxs // TOP
        wg, wu, wd = decoded[int(slot)]
        xr = x[toks]
        g = np.minimum(xr @ wg, 10.0)
        u = np.clip(xr @ wu, -10.0, 10.0)
        mid = (g / (1.0 + np.exp(-g))) * u
        y = (mid @ wd) * flat_gains[idxs, None]
        np.add.at(out, toks, y)
    return out


class V8SplitPrompt:
    """Wrapper around V-8's own `exl3_split_prompt.so` for side-by-side read error and timing."""

    def __init__(self, card: Card, path: Path, scratch_bytes: int) -> None:
        self.card = card
        self.lib = C.CDLL(str(path))
        p, i = C.c_void_p, C.c_int
        self.lib.exl3_split_prompt_run.argtypes = [p] * 7 + [i] + [p] * 5 + [i, i]
        self.lib.exl3_split_prompt_run.restype = i
        self.scratch = Room(card, np.zeros(scratch_bytes, np.uint8))

    def run_once(
        self, dev: dict[str, Room], held: int, x: Room, ids: Room, gains: Room, out: Room, rows: int, capacity: int = 1024
    ) -> None:
        code = self.lib.exl3_split_prompt_run(
            self.card.queue,
            dev["tr"].at, dev["scales"].at, dev["off_i64"].at, dev["bits"].at, dev["blocks"].at, dev["local"].at,
            held, x.at, ids.at, gains.at, out.at, self.scratch.at, capacity, rows,
        )
        assert code == 0, f"V-8 exl3_split_prompt_run failed with CUDA error {code}"

    def free(self) -> None:
        self.scratch.free()


def replace_at(arr: np.ndarray, idx, val) -> np.ndarray:
    """Return a copy of `arr` with `out[idx] = val`, preserving `arr.dtype`."""
    out = arr.copy()
    out[idx] = val
    return out


def rel_err(got: np.ndarray, ref: np.ndarray) -> float:
    diff = got.astype(np.float64) - ref
    denom = float(np.linalg.norm(ref))
    return float(np.linalg.norm(diff)) / max(denom, 1e-12)


def upload_bank(card: Card, bank: dict[str, np.ndarray], spoil: str | None) -> dict[str, Room]:
    scales = bank["scales"].copy()
    bits = bank["bits"].copy()
    if spoil == "scale":
        scales[2, 0, WIDE : WIDE + 128] = (scales[2, 0, WIDE : WIDE + 128].astype(np.float32) * 1.25).astype(np.float16)
    elif spoil == "width":
        slot = int(np.flatnonzero(bits[0] >= 3)[0])
        bits[0, slot] = 2
    return {
        "local": Room(card, bank["local"]),
        "blocks": Room(card, bank["blocks"]),
        "bits": Room(card, bits),
        "off": Room(card, bank["off"].astype(np.uint64)),
        "off_i64": Room(card, bank["off"].astype(np.int64)),
        "scales": Room(card, scales),
        "tr": Room(card, bank["tr"]),
    }


def check_read_cases(
    card: Card,
    ours: Kind,
    v8p: V8SplitPrompt | None,
    bank: dict[str, np.ndarray],
    decoded: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    spoil: str | None,
    label: str,
) -> None:
    held = len(bank["blocks"])
    words = len(bank["tr"])
    dev = upload_bank(card, bank, spoil)
    dev_clean = upload_bank(card, bank, None) if (v8p is not None and spoil is not None) else dev
    exl3_ids = np.flatnonzero(bank["local"] >= 0).astype(np.int32)
    nat_ids = np.flatnonzero(bank["local"] < 0).astype(np.int32)
    rng = np.random.default_rng(4092)
    specs: list[tuple[str, int, bool]] = [
        ("7rows_mixed", 7, False),
        ("31rows_mixed", 31, False),
        ("64rows_mixed", 64, False),
        ("129rows_mixed", 129, False),
        ("1500rows_multipiece_all_exl3", 1500, False),
        ("16rows_all_native", 16, True),
    ]
    if spoil is not None:
        specs = [specs[0]]
    worst_ours, worst_v8 = 0.0, 0.0
    try:
        for name, rows, all_native in specs:
            x_host = (rng.standard_normal((rows, H)) * 0.9).astype(np.float16)
            if all_native:
                ids = np.tile(nat_ids[:TOP], (rows, 1)).astype(np.int32)
            elif rows == 1500:
                ids = np.array([[exl3_ids[(r * 3 + p) % len(exl3_ids)] for p in range(TOP)] for r in range(rows)], np.int32)
            else:
                ids = np.empty((rows, TOP), np.int32)
                for r in range(rows):
                    picks = list(exl3_ids[(r + np.arange(5)) % len(exl3_ids)])
                    picks.append(int(nat_ids[r % len(nat_ids)]))
                    ids[r] = picks
            gains = rng.uniform(0.1, 0.5, size=(rows, TOP)).astype(np.float32)
            ref = reference_read(x_host, ids, gains, bank["local"], decoded)

            scratch_bytes = READ_INDEX_BYTES + min(rows * TOP, READ_MAX_SLOTS) * READ_PART_BYTES
            x_room = Room(card, x_host)
            ids_room = Room(card, ids)
            gains_room = Room(card, gains)
            status_room = Room(card, np.zeros(1, np.uint32))
            scratch_room = Room(card, np.zeros(scratch_bytes, np.uint8))
            out_room = Room(card, np.full((rows, H), 77.0, np.float16))
            v8_out_room = Room(card, np.full((rows, H), -77.0, np.float16)) if v8p is not None else None
            exl3_has_slots = any(n == "slots" for n, *_ in ours.forms["experts_exl3_read"]._fields_)
            extra_slots = {"slots": READ_MAX_SLOTS} if exl3_has_slots else {}
            try:
                ours.door(
                    "exl3_read",
                    status=status_room, rows=rows, held=held, words=words, add=0,
                    **extra_slots,
                    hidden=x_room, ids=ids_room, gains=gains_room,
                    local=dev["local"], blocks=dev["blocks"], bits=dev["bits"],
                    off=dev["off"], scales=dev["scales"], tr=dev["tr"],
                    scratch=scratch_room, output=out_room,
                )()
                card.wait()
                fault_code = int(status_room.get()[0])
                assert fault_code == 0, f"{label}/{name}: exl3_read reported fault {fault_code}"
                got = out_room.get()
                scratch_room.get()
                if spoil == "sign":
                    got[0] = -got[0]
                v8_got = None
                if v8p is not None and v8_out_room is not None:
                    v8p.run_once(dev_clean, held, x_room, ids_room, gains_room, v8_out_room, rows)
                    card.wait()
                    v8_got = v8_out_room.get()
                if all_native:
                    assert np.array_equal(got, np.zeros((rows, H), np.float16)), f"{label}/{name}: all-native read non-zero"
                    print(f"== {label} :: {name} (rows={rows}): exact zero ==")
                    continue
                errs_o = [rel_err(got[r], ref[r]) for r in range(rows)]
                max_o, mean_o = max(errs_o), float(np.mean(errs_o))
                worst_ours = max(worst_ours, max_o)
                if v8_got is not None:
                    errs_v = [rel_err(v8_got[r], ref[r]) for r in range(rows)]
                    max_v, mean_v = max(errs_v), float(np.mean(errs_v))
                    worst_v8 = max(worst_v8, max_v)
                    limit = max(3e-3, 1.5 * max_v + 1e-3)
                    print(f"== {label} :: {name} (rows={rows}): ours max={max_o:.6f} mean={mean_o:.6f} | v8 max={max_v:.6f} mean={mean_v:.6f} ==")
                else:
                    limit = 3e-3
                    print(f"== {label} :: {name} (rows={rows}): ours max={max_o:.6f} mean={mean_o:.6f} ==")
                assert np.isfinite(got).all(), f"{label}/{name}: non-finite read output"
                assert max_o <= limit, f"{label}/{name}: max rel_err={max_o:.6f} exceeds {limit:.6f}"
            finally:
                for room in (x_room, ids_room, gains_room, status_room, scratch_room, out_room):
                    room.free()
                if v8_out_room is not None:
                    v8_out_room.free()

        # FP32 split_join add=1 cancellation check: routed sum exceeds FP16 max (65504) while
        # shared + routed stays finite. Old split_join rounded routed sum to FP16 (+-Inf) first.
        if spoil is None:
            rows = 7
            rng_ov = np.random.default_rng(4093)
            x_ov = (rng_ov.standard_normal((rows, H)) * 0.9).astype(np.float16)
            ids_ov = np.tile(exl3_ids[:TOP], (rows, 1)).astype(np.int32)
            unit_ref = reference_read(x_ov, ids_ov, np.ones((rows, TOP), np.float32), bank["local"], decoded)
            row_max = np.max(np.abs(unit_ref), axis=1)
            assert (row_max > 1e-6).all(), f"{label}: degenerate unit reference"
            gains_ov = np.repeat((75000.0 / row_max).astype(np.float32)[:, None], TOP, axis=1)
            ref_sum = reference_read(x_ov, ids_ov, gains_ov, bank["local"], decoded)
            overflow_mask = np.abs(ref_sum) > 65504.0
            assert overflow_mask.any(), f"{label}: expected routed sum above 65504"
            prev_f16 = (-0.5 * ref_sum).astype(np.float16)
            assert np.isfinite(prev_f16).all(), f"{label}: shared seed must be finite"
            ref_total = prev_f16.astype(np.float64) + ref_sum
            assert (np.abs(ref_total) < 50000.0).all(), f"{label}: combined total must fit FP16"
            x_r = Room(card, x_ov)
            ids_r = Room(card, ids_ov)
            gains_r = Room(card, gains_ov)
            st_r = Room(card, np.zeros(1, np.uint32))
            scratch_r = Room(card, np.zeros(READ_INDEX_BYTES + rows * TOP * READ_PART_BYTES, np.uint8))
            out_r = Room(card, prev_f16)
            extra_slots = {"slots": READ_MAX_SLOTS} if any(n == "slots" for n, *_ in ours.forms["experts_exl3_read"]._fields_) else {}
            try:
                ours.door(
                    "exl3_read",
                    status=st_r, rows=rows, held=held, words=words, add=1,
                    **extra_slots,
                    hidden=x_r, ids=ids_r, gains=gains_r,
                    local=dev["local"], blocks=dev["blocks"], bits=dev["bits"],
                    off=dev["off"], scales=dev["scales"], tr=dev["tr"],
                    scratch=scratch_r, output=out_r,
                )()
                card.wait()
                assert int(st_r.get()[0]) == 0, f"{label}/split_join_fp32_add: fault {int(st_r.get()[0])}"
                got_ov = out_r.get()
                assert np.isfinite(got_ov).all(), f"{label}/split_join_fp32_add: routed sum > 65504 overflowed to Inf before add"
                err_ov = rel_err(got_ov[overflow_mask], ref_total[overflow_mask])
                assert err_ov <= 5e-3, f"{label}/split_join_fp32_add: rel_err={err_ov:.6f}"
                print(f"== {label} :: split_join_fp32_add (>65504 cancelled to finite, {int(overflow_mask.sum())} elems): rel_err={err_ov:.6f} ==")
            finally:
                for rm in (x_r, ids_r, gains_r, st_r, scratch_r, out_r):
                    rm.free()

            # NaN preservation in exl3_read activation clamps (gate > 10 and wide in [-10, 10]).
            # Old fminf/fmaxf silently turned NaN into +-10.0 and produced finite outputs.
            rows = 7
            rng_nan = np.random.default_rng(4094)
            x_nan = (rng_nan.standard_normal((rows, H)) * 0.9).astype(np.float16)
            x_nan[0, 0] = np.float16(np.nan)
            ids_nan = np.tile(exl3_ids[:TOP], (rows, 1)).astype(np.int32)
            gains_nan = np.full((rows, TOP), 0.25, np.float32)
            x_r = Room(card, x_nan)
            ids_r = Room(card, ids_nan)
            gains_r = Room(card, gains_nan)
            st_r = Room(card, np.zeros(1, np.uint32))
            scratch_r = Room(card, np.zeros(READ_INDEX_BYTES + rows * TOP * READ_PART_BYTES, np.uint8))
            out_r = Room(card, np.zeros((rows, H), np.float16))
            extra_slots = {"slots": READ_MAX_SLOTS} if any(n == "slots" for n, *_ in ours.forms["experts_exl3_read"]._fields_) else {}
            try:
                ours.door(
                    "exl3_read",
                    status=st_r, rows=rows, held=held, words=words, add=0,
                    **extra_slots,
                    hidden=x_r, ids=ids_r, gains=gains_r,
                    local=dev["local"], blocks=dev["blocks"], bits=dev["bits"],
                    off=dev["off"], scales=dev["scales"], tr=dev["tr"],
                    scratch=scratch_r, output=out_r,
                )()
                card.wait()
                assert int(st_r.get()[0]) == 0, f"{label}/nan_clamp: fault {int(st_r.get()[0])}"
                got_nan = out_r.get()
                assert np.isnan(got_nan[0]).all(), f"{label}/nan_clamp: NaN activation was clamped to a finite number"
                assert np.isfinite(got_nan[1:]).all(), f"{label}/nan_clamp: NaN leaked into clean rows"
                print(f"== {label} :: nan_clamp (exl3_read preserves NaN on row 0, rows 1..6 finite) ==")
            finally:
                for rm in (x_r, ids_r, gains_r, st_r, scratch_r, out_r):
                    rm.free()

        # Corrupt-word fault-code and OOB-safety checks on exl3_read (7 rows).
        if spoil is None:
            rows = 7
            good_ids = np.tile(exl3_ids[:TOP], (rows, 1)).astype(np.int32)
            slot0 = int(bank["local"][int(exl3_ids[0])])
            fault_tests = [
                ("bad_expert", FAULT_BAD_EXPERT, "ids", replace_at(good_ids, (0, 0), EXPERTS)),
                ("bad_local", FAULT_BAD_PLACEMENT, "local", replace_at(bank["local"], int(exl3_ids[0]), held)),
                ("bad_off_up", FAULT_BAD_PLACEMENT, "off", replace_at(bank["off"], (0, slot0), np.uint64(words - 10))),
                ("bad_off_down", FAULT_BAD_PLACEMENT, "off", replace_at(bank["off"], (2, slot0), np.uint64(words - 10))),
                ("bad_blocks", FAULT_BAD_BLOCKS, "blocks", replace_at(bank["blocks"], slot0, 6)),
                ("bad_bits", FAULT_BAD_BITS, "bits", replace_at(bank["bits"], (0, slot0), 5)),
            ]
            for tag, want, field, bad_arr in fault_tests:
                x_r = Room(card, np.zeros((rows, H), np.float16))
                gains_r = Room(card, np.full((rows, TOP), 0.2, np.float32))
                scratch_r = Room(card, np.zeros(READ_INDEX_BYTES + rows * TOP * READ_PART_BYTES, np.uint8))
                out_r = Room(card, np.zeros((rows, H), np.float16))
                ids_r = Room(card, bad_arr if field == "ids" else good_ids)
                st_r = Room(card, np.zeros(1, np.uint32))
                override = Room(card, bad_arr) if field != "ids" else None
                extra_slots = {"slots": READ_MAX_SLOTS} if any(n == "slots" for n, *_ in ours.forms["experts_exl3_read"]._fields_) else {}
                try:
                    ours.door(
                        "exl3_read",
                        status=st_r, rows=rows, held=held, words=words, add=0,
                        **extra_slots,
                        hidden=x_r, ids=ids_r, gains=gains_r,
                        local=override if field == "local" else dev["local"],
                        blocks=override if field == "blocks" else dev["blocks"],
                        bits=override if field == "bits" else dev["bits"],
                        off=override if field == "off" else dev["off"],
                        scales=dev["scales"], tr=dev["tr"],
                        scratch=scratch_r, output=out_r,
                    )()
                    card.wait()
                    got_code = int(st_r.get()[0])
                    assert got_code == want, f"exl3_read {tag}: got fault {got_code}, expected {want}"
                finally:
                    for rm in (x_r, gains_r, scratch_r, out_r, ids_r, st_r):
                        rm.free()
                    if override is not None:
                        override.free()
            print("== exl3_read corrupt-word fault checks OK (22/26/31/32, zero OOB) ==")
    finally:
        for room in dev.values():
            room.free()
        if dev_clean is not dev:
            for room in dev_clean.values():
                room.free()
    print(f"[{label}] OK: worst ours rel_err={worst_ours:.6f}" + (f", worst v8 rel_err={worst_v8:.6f}" if v8p is not None else ""))


def time_read(card: Card, ours: Kind, v8p: V8SplitPrompt | None, bank: dict[str, np.ndarray]) -> None:
    held = len(bank["blocks"])
    words = len(bank["tr"])
    dev = upload_bank(card, bank, None)
    exl3_ids = np.flatnonzero(bank["local"] >= 0).astype(np.int32)
    nat_ids = np.flatnonzero(bank["local"] < 0).astype(np.int32)
    has_slots = any(n == "slots" for n, *_ in ours.forms["experts_exl3_read"]._fields_)
    try:
        for rows in (900, 4092):
            rng = np.random.default_rng(900 + rows)
            x_room = Room(card, (rng.standard_normal((rows, H)) * 0.9).astype(np.float16))
            ids = np.array([
                [exl3_ids[(r + p) % len(exl3_ids)] if p < 3 else nat_ids[(r + p) % len(nat_ids)] for p in range(TOP)]
                for r in range(rows)
            ], np.int32)
            ids_room = Room(card, ids)
            gains_room = Room(card, np.full((rows, TOP), 0.25, np.float32))
            status_room = Room(card, np.zeros(1, np.uint32))
            out_room = Room(card, np.zeros((rows, H), np.float16))
            slot_list = [READ_MAX_SLOTS, 19200] if (has_slots and rows == 4092) else [READ_MAX_SLOTS]
            prev_digest = None
            try:
                for slot_cap in slot_list:
                    scratch_room = Room(card, np.zeros(READ_INDEX_BYTES + min(rows * TOP, slot_cap) * READ_PART_BYTES, np.uint8))
                    try:
                        extra = {"slots": slot_cap} if has_slots else {}
                        launch = ours.door(
                            "exl3_read",
                            status=status_room, rows=rows, held=held, words=words, add=0,
                            **extra,
                            hidden=x_room, ids=ids_room, gains=gains_room,
                            local=dev["local"], blocks=dev["blocks"], bits=dev["bits"],
                            off=dev["off"], scales=dev["scales"], tr=dev["tr"],
                            scratch=scratch_room, output=out_room,
                        )
                        for _ in range(3):
                            launch()
                            if v8p is not None and slot_cap == READ_MAX_SLOTS:
                                v8p.run_once(dev, held, x_room, ids_room, gains_room, out_room, rows)
                        card.wait()
                        assert int(status_room.get()[0]) == 0
                        digest = round_sha256(out_room.get())[:16]
                        if prev_digest is not None:
                            assert digest == prev_digest, f"slots={slot_cap} digest {digest} != {prev_digest}"
                        prev_digest = digest
                        ours_laps, v8_laps = [], []
                        for _ in range(4):
                            ours_laps.append(card.microseconds(launch, 6))
                            if v8p is not None and slot_cap == READ_MAX_SLOTS:
                                v8_laps.append(card.microseconds(lambda: v8p.run_once(dev, held, x_room, ids_room, gains_room, out_room, rows), 6))
                        tag = f"read_{rows}_half_mixed_slots{slot_cap}" if has_slots else f"read_{rows}_half_mixed"
                        msg = f"TIME {tag} ({card.name}): ours={min(ours_laps):.1f} us (laps {[round(t, 1) for t in ours_laps]}) sha256={digest}"
                        if v8_laps:
                            msg += f" | v8={min(v8_laps):.1f} us (laps {[round(t, 1) for t in v8_laps]})"
                        print(msg)
                    finally:
                        scratch_room.free()
            finally:
                for room in (x_room, ids_room, gains_room, status_room, out_room):
                    room.free()
    finally:
        for room in dev.values():
            room.free()


def pack_native_panels(codes: np.ndarray, scales: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pack [N, K/2] E2M1 codes and [N, K/32] E8M0 scales into six_moe panel order."""
    n, k = len(codes), codes.shape[1] * 2
    nibble = np.stack((codes & 15, codes >> 4), -1).reshape(n // 32, 32, k // 16, 16)[:, NATIVE_COLUMN][..., NATIVE_ORDER]
    packed = (nibble[..., 0::2] | (nibble[..., 1::2] << 4)).astype(np.uint8)
    s_panel = scales.reshape(n // 32, 32, -1)[:, NATIVE_COLUMN].transpose(0, 2, 1).reshape(-1).astype(np.uint8)
    return packed.transpose(0, 2, 1, 3).reshape(-1), s_panel


def pack_scale_words(scales_panel: np.ndarray, columns: int, n_scales: int) -> np.ndarray:
    """Pack [tiles, n_scales, 32] E8M0 bytes into words.rs 20-scales-per-u64 words."""
    tiles = columns // 32
    stretches = (n_scales + 19) // 20
    src = scales_panel.reshape(tiles, n_scales, 32)
    out = np.zeros((tiles, stretches, 32), np.uint64)
    for st in range(stretches):
        sl = src[:, st * 20 : min((st + 1) * 20, n_scales), :]
        least = sl.min(axis=1)
        assert (least >= 113).all() and (least <= 127).all() and (sl.max(axis=1) - least <= 7).all() and (sl.max(axis=1) <= 128).all()
        w = (least - 112).astype(np.uint64)
        for j in range(sl.shape[1]):
            w |= (sl[:, j, :] - least).astype(np.uint64) << np.uint64(4 + 3 * j)
        out[:, st, :] = w
    return out.reshape(-1).view(np.uint8)


def decode_native_f64(codes: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """Decode [N, K/2] E2M1 codes and [N, K/32] E8M0 scales to FP64 [N, K]."""
    n, half_k = codes.shape
    nib = np.empty((n, half_k * 2), np.uint8)
    nib[:, 0::2] = codes & 15
    nib[:, 1::2] = codes >> 4
    vals = E2M1_LUT[nib].reshape(n, half_k // 16, 32)
    s = np.ldexp(1.0, scales.astype(np.int32) - 127)[:, :, None]
    return (vals * s).reshape(n, half_k * 2)


def pack_q5_plane(codes: np.ndarray, step: np.ndarray, offset: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pack [N, K] 5-bit codes + [N, K/32] step/offset into five.cuh planes and return FP64 weight matrix."""
    n, k = codes.shape
    n_tiles, n_groups = n // 32, k // 128
    c = codes.reshape(n_tiles, 32, n_groups, 4, 32)[:, NATIVE_COLUMN]  # [tiles, 32, groups, 4, 32]
    st_h = step.astype(np.float16)
    of_h = offset.astype(np.float16)
    w_ref = (codes.reshape(n, k // 32, 32).astype(np.float64) * st_h.astype(np.float64)[:, :, None] + of_h.astype(np.float64)[:, :, None]).reshape(n, k)
    st_p = st_h.reshape(n_tiles, 32, n_groups, 4)[:, NATIVE_COLUMN]
    of_p = of_h.reshape(n_tiles, 32, n_groups, 4)[:, NATIVE_COLUMN]
    # low: [tiles][groups][4 steps][32 lanes][4 words]
    c_words = c.transpose(0, 2, 3, 1, 4).reshape(n_tiles, n_groups, 4, 32, 4, 8)
    low = np.zeros((n_tiles, n_groups, 4, 32, 4), np.uint32)
    for j in range(8):
        shift = np.uint32(16 * (j % 2) + 4 * (j // 2))
        low |= (c_words[..., j].astype(np.uint32) & np.uint32(15)) << shift
    # high: [tiles][groups][32 lanes][4 steps]
    c_hi = c.transpose(0, 2, 1, 3, 4)  # [tiles, groups, 32, 4, 32]
    high = np.zeros((n_tiles, n_groups, 32, 4), np.uint32)
    for j in range(32):
        shift = np.uint32(16 * (j % 2) + j // 2)
        high |= (c_hi[..., j].astype(np.uint32) >> np.uint32(4)) << shift
    # pairs: [tiles][groups][32 lanes][4 steps][2] float16
    pairs = np.stack((st_p.transpose(0, 2, 1, 3), of_p.transpose(0, 2, 1, 3)), axis=-1).astype(np.float16)
    return low.reshape(-1).view(np.uint8), high.reshape(-1), pairs.reshape(-1), w_ref


def pack_third_plane(codes: np.ndarray, step: np.ndarray, offset: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pack [5120, 576] 5-bit codes + [5120, 18] step/offset into six_moe SharedDown planes and return FP64 matrix."""
    n, k = codes.shape
    n_tiles, n_groups = n // 32, k // 32
    c = codes.reshape(n_tiles, 32, n_groups, 32)[:, NATIVE_COLUMN].transpose(0, 2, 1, 3).astype(np.uint32)  # [tiles, 18, 32, 32]
    st_f = step.astype(np.float32)
    of_f = offset.astype(np.float32)
    w_ref = (codes.reshape(n, n_groups, 32).astype(np.float64) * st_f.astype(np.float64)[:, :, None] + of_f.astype(np.float64)[:, :, None]).reshape(n, k)
    words = np.zeros((n_tiles, n_groups, 32, 5), np.uint32)
    for w in range(5):
        for s in range(6):
            words[..., w] |= c[..., 6 * w + s] << np.uint32(2 + 5 * s)
    words[..., 0] |= c[..., 30] & np.uint32(3)
    words[..., 1] |= (c[..., 30] >> np.uint32(2)) & np.uint32(3)
    words[..., 2] |= (c[..., 30] >> np.uint32(4)) | ((c[..., 31] & np.uint32(1)) << np.uint32(1))
    words[..., 3] |= (c[..., 31] >> np.uint32(1)) & np.uint32(3)
    words[..., 4] |= c[..., 31] >> np.uint32(3)
    st_p = st_f.reshape(n_tiles, 32, n_groups)[:, NATIVE_COLUMN].transpose(0, 2, 1) * np.float32(2.0**65) * np.float32(2.0**65)
    of_p = of_f.reshape(n_tiles, 32, n_groups)[:, NATIVE_COLUMN].transpose(0, 2, 1)
    pairs = np.stack((st_p, of_p), axis=-1).astype(np.float32)
    return words[..., :4].reshape(-1), pairs.reshape(-1), words[..., 4].reshape(-1), w_ref


def reference_router_f64(x_f16: np.ndarray, router_bf16_u16: np.ndarray, bias_f32: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """FP64 DeepSeek router reference: u = sqrt(softplus(router @ x)), top-6 by u + bias, weights = 1.5 * u / (sum(u) + 1e-20)."""
    x = x_f16.astype(np.float64)
    w = (router_bf16_u16.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
    logits = x @ w.T
    softplus = np.where(logits > 20.0, logits, np.log1p(np.exp(np.minimum(logits, 20.0))))
    u = np.sqrt(softplus)
    key = u + bias_f32.astype(np.float64)[None, :]
    rows = x.shape[0]
    ids = np.empty((rows, TOP), np.int32)
    weights = np.empty((rows, TOP), np.float32)
    for r in range(rows):
        order = sorted(range(EXPERTS), key=lambda e: (-key[r, e], e))[:TOP]
        ids[r] = order
        sel = u[r, order]
        weights[r] = (1.5 * sel / (sel.sum() + 1e-20)).astype(np.float32)
    return ids, weights


def make_mix_ids(mix: str, rows: int) -> np.ndarray:
    """Deterministic routing table with 26..31 distinct experts at 6 rows (1..6 rows -> 6..31 distinct).
    Native IDs lie in 0..35, EXL3 IDs lie in 100..135 (covering all 5 widths and 4/5 blocks)."""
    nat_pool = list(range(30))
    exl_pool = [100 + i for i in range(30)]
    ids = np.empty((rows, TOP), np.int32)
    ni, ei = 0, 0
    for r in range(rows):
        if mix == "all_native":
            n_nat = 6
        elif mix == "three_quarter_native":
            n_nat = 4 if (r % 2 == 0) else 5
        elif mix == "half_native":
            n_nat = 3
        elif mix == "all_exl3":
            n_nat = 0
        else:
            raise ValueError(mix)
        n_exl = TOP - n_nat
        row_picks: list[int] = []
        for k in range(n_nat):
            if r > 0 and k == n_nat - 1 and n_nat >= 3:
                e = nat_pool[(r - 1) % max(1, ni)]
                if e in row_picks:
                    e = nat_pool[ni % len(nat_pool)]
                    ni += 1
            else:
                e = nat_pool[ni % len(nat_pool)]
                ni += 1
            row_picks.append(e)
        for k in range(n_exl):
            if r > 0 and k == n_exl - 1 and n_exl >= 3:
                e = exl_pool[(r - 1) % max(1, ei)]
                if e in row_picks:
                    e = exl_pool[ei % len(exl_pool)]
                    ei += 1
            else:
                e = exl_pool[ei % len(exl_pool)]
                ei += 1
            row_picks.append(e)
        assert len(set(row_picks)) == TOP, f"duplicate expert in row {r}: {row_picks}"
        ids[r] = row_picks
    return ids


def make_router_for(target_ids: np.ndarray, base_router: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Construct BF16 router weights and FP32 bias so the DeepSeek router deterministically picks `target_ids`."""
    rows = target_ids.shape[0]
    w = base_router.copy()
    w[:, :384] = 0.0
    bias = np.full(EXPERTS, -8.0, np.float32)
    for r in range(rows):
        for p in range(TOP):
            e = int(target_ids[r, p])
            w[e, r * 64 : (r + 1) * 64] = 0.25 - 0.03 * p
            bias[e] = 0.0
    bf16 = (w.view(np.uint32) >> 16).astype(np.uint16)
    return bf16, bias


def build_crew_fixture(seed: int = 31337) -> dict:
    """Build 36 distinct native quarters (IDs 0..35), 36 distinct EXL3 experts (IDs 100..135, all 5 widths),
    and a Q5_K shared expert, with on-demand FP64 decoding."""
    rng = np.random.default_rng(seed)
    width_pairs = [(2, 2), (2, 3), (3, 3), (3, 4), (4, 4)]
    held = 36
    local = np.full(EXPERTS, -1, np.int32)
    blocks = np.empty(held, np.int32)
    bits = np.empty((2, held), np.int32)
    for slot in range(held):
        eid = 100 + slot
        local[eid] = slot
        blocks[slot] = 5 if (eid % 2 == 0) else 4
        gb, db = width_pairs[slot % len(width_pairs)]
        bits[0, slot] = gb
        bits[1, slot] = db
    lengths = bits[[0, 0, 1]].astype(np.int64) * blocks[None, :] * UNIT_WORDS
    off = (lengths.cumsum() - lengths.ravel()).reshape(3, held).astype(np.uint64)
    tr = rng.integers(0, 1 << 32, size=int(lengths.sum()), dtype=np.uint32)
    scales = np.zeros((3, held, SCALES), np.float16)
    for slot in range(held):
        hidden = int(blocks[slot]) * BLOCK
        for j in range(3):
            inp, outp = (hidden, H) if j == 2 else (H, hidden)
            scales[j, slot, :inp] = (rng.standard_normal(inp) * 0.023).astype(np.float16)
            out_off = WIDE if j == 2 else H
            scales[j, slot, out_off : out_off + outp] = (
                rng.choice([-1.0, 1.0], size=outp) * (1.0 + 0.05 * rng.standard_normal(outp))
            ).astype(np.float16)
    bank = {"local": local, "blocks": blocks, "bits": bits, "off": off, "scales": scales, "tr": tr}

    n_nat = 36
    places = np.full(EXPERTS, -1, np.int32)
    cache = np.empty((n_nat, QUARTER_BYTES), np.uint8)
    raw_nat: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    up_full = np.zeros((EXPERTS, 1152 * 2560), np.uint8)
    up_s_full = np.zeros((EXPERTS, 1152 * 8 * 8), np.uint8)
    dn_full = np.zeros((EXPERTS, 5120 * 288), np.uint8)
    dn_s_full = np.zeros((EXPERTS, 5120 * 8), np.uint8)
    for eid in range(n_nat):
        uc = rng.integers(0, 256, size=(1152, 2560), dtype=np.uint8)
        us = rng.integers(115, 121, size=(1152, 160), dtype=np.uint8)
        dc = rng.integers(0, 256, size=(5120, 288), dtype=np.uint8)
        ds = rng.integers(115, 121, size=(5120, 18), dtype=np.uint8)
        up_p, us_p = pack_native_panels(uc, us)
        dn_p, ds_p = pack_native_panels(dc, ds)
        us_w = pack_scale_words(us_p, 1152, 160)
        ds_w = pack_scale_words(ds_p, 5120, 18)
        cache[eid] = np.concatenate([up_p, us_w, dn_p, ds_w])
        places[eid] = eid
        up_full[eid], up_s_full[eid] = up_p, us_w
        dn_full[eid], dn_s_full[eid] = dn_p, ds_w
        raw_nat[eid] = (uc, us, dc, ds)

    g_codes = rng.integers(0, 32, size=(576, H), dtype=np.uint8)
    g_step = rng.uniform(0.002, 0.008, size=(576, H // 32)).astype(np.float16)
    g_off = (-15.5 * g_step).astype(np.float16)
    u_codes = rng.integers(0, 32, size=(576, H), dtype=np.uint8)
    u_step = rng.uniform(0.002, 0.008, size=(576, H // 32)).astype(np.float16)
    u_off = (-15.5 * u_step).astype(np.float16)
    d_codes = rng.integers(0, 32, size=(H, 576), dtype=np.uint8)
    d_step = rng.uniform(0.002, 0.008, size=(H, 18)).astype(np.float32)
    d_off = (-15.5 * d_step).astype(np.float32)
    codes0, high0, scale0, w_sg = pack_q5_plane(g_codes, g_step, g_off)
    codes1, high1, scale1, w_su = pack_q5_plane(u_codes, u_step, u_off)
    low, step_p, top_p, w_sd = pack_third_plane(d_codes, d_step, d_off)

    x_host = (rng.standard_normal((6, H)) * 0.85).astype(np.float16)
    x_host[:, :384] = np.float16(0.0)
    for r in range(6):
        x_host[r, r * 64 : (r + 1) * 64] = np.float16(2.5)
    base_router = (rng.standard_normal((EXPERTS, H)) * 0.008).astype(np.float32)
    sums_host = (rng.standard_normal((6, 80, 32)) * 0.1).astype(np.float32)
    half_host = np.zeros(1976832, np.uint8)
    fn_bytes = 24 * 20480 * 4
    half_host[:fn_bytes] = (rng.standard_normal((24, 20480)).astype(np.float32) * 0.01).view(np.uint8).ravel()
    half_host[fn_bytes : fn_bytes + 12] = np.array([0.1, 0.1, 0.1], np.float32).view(np.uint8)
    half_host[fn_bytes + 512 : fn_bytes + 512 + H * 2] = np.full(H, 0x3F80, np.uint16).view(np.uint8)

    nat_dec_cache: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    exl_dec_cache: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    def get_nat_f64(eid: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if eid not in nat_dec_cache:
            uc, us, dc, ds = raw_nat[eid]
            w_up = decode_native_f64(uc, us)
            w_dn = decode_native_f64(dc, ds)
            nat_dec_cache[eid] = (w_up[:576], w_up[576:], w_dn)
        return nat_dec_cache[eid]

    def get_exl_f64(slot: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if slot not in exl_dec_cache:
            hidden = int(blocks[slot]) * BLOCK
            mats = []
            for j in range(3):
                inp, outp = (hidden, H) if j == 2 else (H, hidden)
                b = int(bits[1 if j == 2 else 0, slot])
                st = int(off[j, slot])
                ln = b * int(blocks[slot]) * UNIT_WORDS
                out_off = WIDE if j == 2 else H
                mats.append(decode_matrix_f64(tr[st : st + ln], scales[j, slot, :inp], scales[j, slot, out_off : out_off + outp], b))
            exl_dec_cache[slot] = (mats[0], mats[1], mats[2])
        return exl_dec_cache[slot]

    return {
        "bank": bank, "places": places, "cache": cache, "n_nat": n_nat,
        "up_full": up_full, "up_s_full": up_s_full, "dn_full": dn_full, "dn_s_full": dn_s_full,
        "codes0": codes0, "high0": high0, "scale0": scale0,
        "codes1": codes1, "high1": high1, "scale1": scale1,
        "low": low, "step": step_p, "top": top_p,
        "w_sg": w_sg, "w_su": w_su, "w_sd": w_sd,
        "x": x_host, "base_router": base_router, "sums": sums_host, "half": half_host,
        "get_nat_f64": get_nat_f64, "get_exl_f64": get_exl_f64,
    }


def round_sha256(*arrays: np.ndarray) -> str:
    h = hashlib.sha256()
    for arr in arrays:
        h.update(arr.view(np.uint8).tobytes())
    return h.hexdigest()


def check_mixed_read(card: Card, ours: Kind, fx: dict) -> None:
    """Whole mixed read (`exl3_read(add=1)` into shared + `mixed_read` + `flash_join`) vs FP64 reference."""
    bank = fx["bank"]
    held, words = len(bank["blocks"]), len(bank["tr"])
    dev = upload_bank(card, bank, None)
    r_places, r_cache = Room(card, fx["places"]), Room(card, fx["cache"])
    exl3_ids = list(np.flatnonzero(bank["local"] >= 0).astype(int))
    native_ids = list(range(10))
    try:
        for rows in (16, 1540):
            rng = np.random.default_rng(2026 + rows)
            xr = (rng.standard_normal((rows, H)) * 0.7).astype(np.float16)
            sh_init = (rng.standard_normal((rows, H)) * 0.25).astype(np.float16)
            ids_r = np.empty((rows, TOP), np.int32)
            for r in range(rows):
                ids_r[r, :3] = [exl3_ids[(r + k) % len(exl3_ids)] for k in range(3)]
                ids_r[r, 3:] = [native_ids[(r + k) % len(native_ids)] for k in range(3)]
            gains_r = rng.uniform(0.1, 0.4, size=(rows, TOP)).astype(np.float32)
            sample_rows = sorted(set(list(range(min(rows, 12))) + list(range(max(0, rows - 4), rows))))
            ref_out = sh_init[sample_rows].astype(np.float64)
            x64_s = xr[sample_rows].astype(np.float64)
            for idx_r, r in enumerate(sample_rows):
                for p in range(TOP):
                    eid = int(ids_r[r, p])
                    w = float(gains_r[r, p])
                    if fx["places"][eid] >= 0:
                        wg, wu, wd = fx["get_nat_f64"](eid)
                        g = np.minimum(x64_s[idx_r] @ wg.T, 10.0)
                        u = np.clip(x64_s[idx_r] @ wu.T, -10.0, 10.0)
                        ref_out[idx_r] += w * (((g / (1.0 + np.exp(-g))) * u) @ wd.T)
                    else:
                        wg, wu, wd = fx["get_exl_f64"](int(bank["local"][eid]))
                        g = np.minimum(x64_s[idx_r] @ wg, 10.0)
                        u = np.clip(x64_s[idx_r] @ wu, -10.0, 10.0)
                        ref_out[idx_r] += w * (((g / (1.0 + np.exp(-g))) * u) @ wd)

            r_status = Room(card, np.zeros(1, np.uint32))
            r_xr = Room(card, xr)
            r_idsr = Room(card, ids_r)
            r_gainsr = Room(card, gains_r)
            r_shr = Room(card, sh_init)
            r_plan = Room(card, np.zeros(1153 * 16, np.uint8))
            r_ord = Room(card, np.zeros((rows, TOP), np.uint16))
            r_midr = Room(card, np.zeros((rows * TOP, 576), np.float16))
            temp_bytes = max(rows * TOP * H * 2, READ_INDEX_BYTES + min(rows * TOP, READ_MAX_SLOTS) * READ_PART_BYTES)
            r_tempr = Room(card, np.zeros(temp_bytes, np.uint8))
            r_outr = Room(card, np.zeros((rows, H), np.float16))
            exl3_extra = {"slots": READ_MAX_SLOTS} if any(n == "slots" for n, *_ in ours.forms["experts_exl3_read"]._fields_) else {}
            join_extra = {"ids": r_idsr, "places": r_places} if any(n == "places" for n, *_ in ours.forms["experts_flash_join"]._fields_) else {}
            try:
                ours.door(
                    "exl3_read", status=r_status, rows=rows, held=held, words=words, add=1,
                    **exl3_extra,
                    hidden=r_xr, ids=r_idsr, gains=r_gainsr, local=dev["local"], blocks=dev["blocks"],
                    bits=dev["bits"], off=dev["off"], scales=dev["scales"], tr=dev["tr"],
                    scratch=r_tempr, output=r_shr,
                )()
                ours.door(
                    "mixed_read", status=r_status, rows=rows, hidden=r_xr, ids=r_idsr,
                    plan=r_plan, order=r_ord, mid=r_midr, output=r_tempr,
                    slots=fx["n_nat"], places=r_places, cache=r_cache,
                )()
                ours.door(
                    "flash_join", rows=rows, routes=r_tempr, gains=r_gainsr, shared=r_shr, output=r_outr,
                    **join_extra,
                )()
                card.wait()
                assert int(r_status.get()[0]) == 0, f"mixed_read rows={rows} fault {int(r_status.get()[0])}"
                got_r = r_outr.get()
                errs = [rel_err(got_r[r], ref_out[idx_r]) for idx_r, r in enumerate(sample_rows)]
                assert np.isfinite(got_r).all() and max(errs) < 3e-3, f"mixed_read rows={rows} max rel_err={max(errs):.6f}"
                print(f"== whole-mixed-read rows={rows} OK: max rel_err={max(errs):.6f} ==")
            finally:
                for rm in (r_status, r_xr, r_idsr, r_gainsr, r_shr, r_plan, r_ord, r_midr, r_tempr, r_outr):
                    rm.free()
    finally:
        for rm in (*dev.values(), r_places, r_cache):
            rm.free()


def check_crew_six(card: Card, ours: Kind, fx: dict, data_dir: Path | None) -> None:
    """Test `experts.crew_six` against FP64 reference, recorded `mixed_six + exl3_six` bit sums,
    `six_moe` (all-native), real L14-tp0 data, sentinel, spoiled values, NaN clamps, corrupt words,
    and 200 back-to-back launches. Every case owns its own mutable inputs, status, work and outputs."""
    bank = fx["bank"]
    held, words = len(bank["blocks"]), len(bank["tr"])
    dev = upload_bank(card, bank, None)
    # Read-only fixture buffers shared across cases.
    r_x = Room(card, fx["x"])
    r_sums = Room(card, fx["sums"])
    r_half = Room(card, fx["half"])
    r_c0, r_h0, r_s0 = Room(card, fx["codes0"]), Room(card, fx["high0"]), Room(card, fx["scale0"])
    r_c1, r_h1, r_s1 = Room(card, fx["codes1"]), Room(card, fx["high1"]), Room(card, fx["scale1"])
    r_low, r_step, r_top = Room(card, fx["low"]), Room(card, fx["step"]), Room(card, fx["top"])
    r_places, r_cache = Room(card, fx["places"]), Room(card, fx["cache"])
    r_up, r_ups = Room(card, fx["up_full"]), Room(card, fx["up_s_full"])
    r_dn, r_dns = Room(card, fx["dn_full"]), Room(card, fx["dn_s_full"])
    sentinel_buf = np.full((36, H), SENTINEL_U16, np.uint16).view(np.float16)

    x64 = fx["x"].astype(np.float64)
    sg_ref = np.minimum(x64 @ fx["w_sg"].T, 10.0)
    su_ref = np.clip(x64 @ fx["w_su"].T, -10.0, 10.0)
    ref_shared_all = ((sg_ref / (1.0 + np.exp(-sg_ref))) * su_ref) @ fx["w_sd"].T

    def run_crew_once(
        rows: int,
        target: np.ndarray,
        *,
        places_r: Room = r_places,
        dev_b: dict[str, Room] = dev,
        held_b: int = held,
        words_b: int = words,
    ) -> tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        bf16, bias = make_router_for(target, fx["base_router"])
        r_router = Room(card, bf16.view(np.uint8))
        r_bias = Room(card, bias)
        r_status = Room(card, np.zeros(1, np.uint32))
        r_scores = Room(card, np.zeros((5, 6, EXPERTS), np.float32))
        r_jobs = Room(card, np.zeros((37, 4), np.uint32))
        r_work = Room(card, np.zeros(64, np.uint32))
        r_middle = Room(card, np.zeros((42, 1152), np.float16))
        r_scratch = Room(card, np.zeros(INDEX_BYTES + 36 * ROUTE_BYTES, np.uint8))
        r_pre = Room(card, np.zeros((6, 4), np.float32))
        r_mix = Room(card, np.zeros((6, 20), np.float32))
        r_w = Room(card, np.zeros((6, 6), np.float32))
        r_ids = Room(card, np.zeros((6, 6), np.int32))
        r_routes = Room(card, sentinel_buf)
        r_shared = Room(card, np.zeros((6, H), np.float16))
        try:
            ours.door(
                "crew_six", status=r_status, rows=rows, hidden=r_x, router=r_router, bias=r_bias,
                sums=r_sums, half=r_half, pre=r_pre, mix=r_mix,
                codes0=r_c0, high0=r_h0, scale0=r_s0, codes1=r_c1, high1=r_h1, scale1=r_s1,
                low=r_low, step=r_step, top=r_top, scores=r_scores, weights=r_w, ids=r_ids,
                jobs=r_jobs, work=r_work, middle=r_middle, routes=r_routes, shared=r_shared,
                slots=fx["n_nat"], places=places_r, cache=r_cache,
                held=held_b, words=words_b, local=dev_b["local"], blocks=dev_b["blocks"],
                bits=dev_b["bits"], off=dev_b["off"], scales=dev_b["scales"], tr=dev_b["tr"],
                scratch=r_scratch,
            )()
            card.wait()
            return (
                int(r_status.get()[0]),
                r_ids.get()[:rows],
                r_w.get()[:rows],
                r_routes.get()[: rows * TOP],
                r_shared.get()[:rows],
                r_pre.get()[:rows],
                r_mix.get()[:rows],
            )
        finally:
            for rm in (
                r_router, r_bias, r_status, r_scores, r_jobs, r_work, r_middle, r_scratch,
                r_pre, r_mix, r_w, r_ids, r_routes, r_shared,
            ):
                rm.free()

    try:
        # (A) All-native layer: crew_six must match six_moe bit-for-bit.
        for rows in (1, 6):
            target = make_mix_ids("all_native", rows)
            bf16, bias = make_router_for(target, fx["base_router"])
            r_router_a = Room(card, bf16.view(np.uint8))
            r_bias_a = Room(card, bias)
            r_status_a = Room(card, np.zeros(1, np.uint32))
            r_scores_a = Room(card, np.zeros((5, 6, EXPERTS), np.float32))
            r_jobs_a = Room(card, np.zeros((37, 4), np.uint32))
            r_work_a = Room(card, np.zeros(64, np.uint32))
            r_middle_a = Room(card, np.zeros((42, 1152), np.float16))
            r_pre_a, r_mix_a = Room(card, np.zeros((6, 4), np.float32)), Room(card, np.zeros((6, 20), np.float32))
            r_w_a, r_ids_a = Room(card, np.zeros((6, 6), np.float32)), Room(card, np.zeros((6, 6), np.int32))
            r_routes_a, r_shared_a = Room(card, sentinel_buf), Room(card, np.zeros((6, H), np.float16))
            try:
                ours.door(
                    "six_moe", status=r_status_a, rows=rows, hidden=r_x, router=r_router_a, bias=r_bias_a,
                    sums=r_sums, half=r_half, pre=r_pre_a, mix=r_mix_a,
                    up=r_up, up_scale=r_ups, down=r_dn, down_scale=r_dns,
                    codes0=r_c0, high0=r_h0, scale0=r_s0, codes1=r_c1, high1=r_h1, scale1=r_s1,
                    low=r_low, step=r_step, top=r_top, scores=r_scores_a, weights=r_w_a, ids=r_ids_a,
                    jobs=r_jobs_a, work=r_work_a, middle=r_middle_a, routes=r_routes_a, shared=r_shared_a,
                )()
                card.wait()
                assert int(r_status_a.get()[0]) == 0, f"six_moe all-native fault {int(r_status_a.get()[0])}"
                got_a = (
                    r_ids_a.get()[:rows], r_w_a.get()[:rows], r_routes_a.get()[: rows * TOP],
                    r_shared_a.get()[:rows], r_pre_a.get()[:rows], r_mix_a.get()[:rows],
                )
            finally:
                for rm in (
                    r_router_a, r_bias_a, r_status_a, r_scores_a, r_jobs_a, r_work_a, r_middle_a,
                    r_pre_a, r_mix_a, r_w_a, r_ids_a, r_routes_a, r_shared_a,
                ):
                    rm.free()
            status_b, *got_b = run_crew_once(rows, target)
            assert status_b == 0, f"crew_six all-native fault {status_b}"
            for name, a, b in zip(("ids", "weights", "routes", "shared", "pre", "mix"), got_a, got_b):
                assert np.array_equal(a.view(np.uint8), b.view(np.uint8)), f"crew_six all-native rows={rows} {name} differs from six_moe"
            print(f"== crew_six all-native rows={rows}: BIT-EXACT match with six_moe ==")

        # (B) All 4 mixes x 1..6 rows: independent FP64 reference + recorded pair SHA-256 bit sums.
        golden = PAIR_SHA256.get(card.name, {})
        mixes = ("all_native", "three_quarter_native", "half_native", "all_exl3")
        worst_nat_err, worst_exl_err, worst_sh_err, worst_w_err = 0.0, 0.0, 0.0, 0.0
        matched_golden = 0
        for mix in mixes:
            for rows in range(1, 7):
                target = make_mix_ids(mix, rows)
                bf16, bias = make_router_for(target, fx["base_router"])
                ref_ids, ref_w = reference_router_f64(fx["x"][:rows], bf16, bias)
                assert np.array_equal(ref_ids, target)
                status_b, ids_b, w_b, routes_b, shared_b, pre_b, mix_b = run_crew_once(rows, target)
                assert status_b == 0, f"crew_six {mix} rows={rows}: fault {status_b}"
                assert np.array_equal(ids_b, target), f"router missed target for {mix} rows={rows}"
                worst_w_err = max(worst_w_err, float(np.max(np.abs(w_b - ref_w))))
                assert worst_w_err < 1e-4, f"router weights error {worst_w_err}"
                assert not (routes_b.view(np.uint16) == SENTINEL_U16).any(), f"crew_six {mix} rows={rows}: sentinel left behind!"
                got_sha = round_sha256(ids_b, w_b, routes_b, shared_b, pre_b, mix_b)
                if (mix, rows) in golden:
                    assert got_sha == golden[(mix, rows)], (
                        f"crew_six {mix} rows={rows} SHA-256 {got_sha} != recorded pair {golden[(mix, rows)]}"
                    )
                    matched_golden += 1
                else:
                    ref_3090 = PAIR_SHA256["NVIDIA GeForce RTX 3090"].get((mix, rows))
                    tag = "same-as-3090" if got_sha == ref_3090 else "diff-arch-1ulp"
                    print(f"CREW_SHA256 {mix} {rows} {got_sha} ({tag})")
                if rows in (1, 4, 6):
                    for r in range(rows):
                        worst_sh_err = max(worst_sh_err, rel_err(shared_b[r], ref_shared_all[r]))
                        for p in range(TOP):
                            s = r * TOP + p
                            eid = int(ids_b[r, p])
                            if fx["places"][eid] >= 0:
                                wg, wu, wd = fx["get_nat_f64"](eid)
                                g = np.minimum(x64[r] @ wg.T, 10.0)
                                u = np.clip(x64[r] @ wu.T, -10.0, 10.0)
                                ref_r = ((g / (1.0 + np.exp(-g))) * u) @ wd.T
                                e = rel_err(routes_b[s], ref_r)
                                worst_nat_err = max(worst_nat_err, e)
                            else:
                                wg, wu, wd = fx["get_exl_f64"](int(bank["local"][eid]))
                                g = np.minimum(x64[r] @ wg, 10.0)
                                u = np.clip(x64[r] @ wu, -10.0, 10.0)
                                ref_r = ((g / (1.0 + np.exp(-g))) * u) @ wd
                                e = rel_err(routes_b[s], ref_r)
                                worst_exl_err = max(worst_exl_err, e)
                            assert e < 3e-3, f"crew_six {mix} rows={rows} route {s} (e={eid}) rel_err={e:.6f}"
        if golden:
            assert matched_golden == 24, f"expected 24 pair SHA-256 matches, got {matched_golden}"
        print(
            f"== crew_six 4-mixes x 1..6 rows FP64 & pair-SHA256 ({matched_golden}/24) OK: "
            f"w_err={worst_w_err:.2e} shared={worst_sh_err:.6f} native={worst_nat_err:.6f} exl3={worst_exl_err:.6f} =="
        )

        # (C) Real L14-tp0.safetensors experts through crew_six vs independent FP64 reference.
        if data_dir is not None:
            real_path = data_dir / "L14-tp0.safetensors"
            if not real_path.is_file():
                raise SystemExit(f"missing {real_path}")
            raw = read_safetensors(real_path)
            real_bank = {
                "local": raw["local"], "blocks": raw["blocks"], "bits": raw["bits"],
                "off": raw["off"].astype(np.uint64), "scales": raw["scales"], "tr": raw["tr"].view(np.uint32),
            }
            chosen = [2, 3, 8, 12, 15]
            real_places = fx["places"].copy()
            for eid in chosen:
                real_places[eid] = -1  # route these 5 real experts to EXL3, keep e=0 native
            real_decoded: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
            for eid in chosen:
                slot = int(real_bank["local"][eid])
                hidden = int(real_bank["blocks"][slot]) * BLOCK
                mats = []
                for j in range(3):
                    inp, outp = (hidden, H) if j == 2 else (H, hidden)
                    b = int(real_bank["bits"][1 if j == 2 else 0, slot])
                    st = int(real_bank["off"][j, slot])
                    ln = b * int(real_bank["blocks"][slot]) * UNIT_WORDS
                    out_off = WIDE if j == 2 else H
                    mats.append(decode_matrix_f64(real_bank["tr"][st : st + ln], real_bank["scales"][j, slot, :inp], real_bank["scales"][j, slot, out_off : out_off + outp], b))
                real_decoded[eid] = (mats[0], mats[1], mats[2])
            real_target = np.array([
                [2, 3, 8, 12, 15, 0],
                [2, 3, 8, 12, 15, 1],
                [2, 3, 8, 0, 1, 4],
                [2, 12, 15, 0, 1, 4],
                [2, 3, 0, 1, 4, 5],
                [2, 8, 12, 15, 4, 5],
            ], np.int32)
            r_real_places = Room(card, real_places)
            dev_real = upload_bank(card, real_bank, None)
            try:
                status_r, _, _, got_r, _, _, _ = run_crew_once(
                    6, real_target, places_r=r_real_places, dev_b=dev_real,
                    held_b=len(real_bank["blocks"]), words_b=len(real_bank["tr"]),
                )
                assert status_r == 0, f"real-L14-tp0 crew_six fault {status_r}"
                worst_real = 0.0
                for s in range(36):
                    r, p = divmod(s, TOP)
                    eid = int(real_target[r, p])
                    if eid in real_decoded:
                        wg, wu, wd = real_decoded[eid]
                        g = np.minimum(x64[r] @ wg, 10.0)
                        u = np.clip(x64[r] @ wu, -10.0, 10.0)
                        ref_r = ((g / (1.0 + np.exp(-g))) * u) @ wd
                        worst_real = max(worst_real, rel_err(got_r[s], ref_r))
                assert worst_real < 3e-3, f"real-L14-tp0 crew_six rel_err={worst_real:.6f}"
                print(f"== crew_six real-L14-tp0 OK: worst EXL3 rel_err={worst_real:.6f} ==")
            finally:
                r_real_places.free()
                for rm in dev_real.values():
                    rm.free()

        # (D) Uncomputed-route sentinel check on crew_six (drop one native AND one EXL3 expert).
        target_s = make_mix_ids("half_native", 6)
        bad_places = fx["places"].copy()
        drop_nat = int(target_s[0, 0])
        bad_places[drop_nat] = -1
        bad_local = bank["local"].copy()
        drop_exl = int(target_s[0, 3])
        bad_local[drop_exl] = -1
        r_bad_places = Room(card, bad_places)
        r_bad_local = Room(card, bad_local)
        try:
            dev_bad = dict(dev)
            dev_bad["local"] = r_bad_local
            status_s, _, _, got_bad, _, _, _ = run_crew_once(6, target_s, places_r=r_bad_places, dev_b=dev_bad)
            assert status_s == 0, f"crew_six sentinel check fault {status_s}"
            assert (got_bad[0].view(np.uint16) == SENTINEL_U16).all() and (got_bad[3].view(np.uint16) == SENTINEL_U16).all()
            print(f"== crew_six sentinel check OK: dropped native e={drop_nat} and EXL3 e={drop_exl} kept 0x7bff ==")
        finally:
            r_bad_places.free()
            r_bad_local.free()

        # (E) Spoiled value checks (sign, scale, width) on crew_six must fail.
        target_sp = np.array([[0, 1, 2, 100, 102, 104]], np.int32)
        for kind in ("sign", "scale", "width"):
            dev_sp = upload_bank(card, bank, kind if kind != "sign" else None)
            try:
                status_sp, _, _, got_sp, _, _, _ = run_crew_once(1, target_sp, dev_b=dev_sp)
                assert status_sp == 0, f"crew_six spoil-{kind} fault {status_sp}"
                if kind == "sign":
                    got_sp[3] = -got_sp[3]
                max_err = 0.0
                for p in (3, 4, 5):
                    eid = int(target_sp[0, p])
                    wg, wu, wd = fx["get_exl_f64"](int(bank["local"][eid]))
                    g = np.minimum(x64[0] @ wg, 10.0)
                    u = np.clip(x64[0] @ wu, -10.0, 10.0)
                    ref_r = ((g / (1.0 + np.exp(-g))) * u) @ wd
                    max_err = max(max_err, rel_err(got_sp[p], ref_r))
                assert max_err > 3e-3, f"crew_six spoil-{kind} was NOT caught (max_err={max_err:.6f})!"
                print(f"== crew_six broken-value check ({kind}) rejected as expected: rel_err={max_err:.4f} ==")
            finally:
                for rm in dev_sp.values():
                    rm.free()

        # (E2) NaN preservation in crew_exl3::run_mid clamps (gate > 10 and wide in [-10, 10]).
        # Old fminf/fmaxf turned NaN into +-10.0 so the route came out finite.
        target_nan = make_mix_ids("all_exl3", 1)
        slot0 = int(bank["local"][int(target_nan[0, 0])])
        for which, mat_idx in (("gate", 0), ("wide", 1)):
            nan_scales = bank["scales"].copy()
            nan_scales[mat_idx, slot0, H] = np.float16(np.nan)
            r_nan_scales = Room(card, nan_scales)
            try:
                dev_nan = dict(dev)
                dev_nan["scales"] = r_nan_scales
                status_n, _, _, got_nan, _, _, _ = run_crew_once(1, target_nan, dev_b=dev_nan)
                assert status_n == 0, f"crew_six nan_{which} fault {status_n}"
                assert np.isnan(got_nan[0]).all(), f"crew_six nan_{which}: NaN was clamped to a finite number"
                assert np.isfinite(got_nan[1:]).all(), f"crew_six nan_{which}: NaN leaked into other routes"
            finally:
                r_nan_scales.free()
        print("== crew_six NaN preservation check OK (gate and wide clamps keep NaN) ==")

        # (F) Corrupt-word fault-code and OOB-safety checks on crew_six.
        # Routes both native expert 0 (for bad_places) and EXL3 expert 100 (for bad_local/off/blocks/bits).
        target_f = np.array([[0, 1, 2, 100, 102, 104]], np.int32)
        slot_f = int(bank["local"][100])
        fault_cases = [
            ("bad_places", FAULT_BAD_PLACEMENT, "places", replace_at(fx["places"], 0, fx["n_nat"])),
            ("bad_local", FAULT_BAD_PLACEMENT, "local", replace_at(bank["local"], 100, held)),
            ("bad_off_up", FAULT_BAD_PLACEMENT, "off", replace_at(bank["off"], (0, slot_f), np.uint64(words - 10))),
            ("bad_off_down", FAULT_BAD_PLACEMENT, "off", replace_at(bank["off"], (2, slot_f), np.uint64(words - 10))),
            ("bad_blocks", FAULT_BAD_BLOCKS, "blocks", replace_at(bank["blocks"], slot_f, 6)),
            ("bad_bits", FAULT_BAD_BITS, "bits", replace_at(bank["bits"], (0, slot_f), 5)),
        ]
        for tag, want, field, bad_arr in fault_cases:
            override = Room(card, bad_arr)
            try:
                if field == "places":
                    got_code, *_ = run_crew_once(1, target_f, places_r=override)
                else:
                    dev_f = dict(dev)
                    dev_f[field] = override
                    got_code, *_ = run_crew_once(1, target_f, dev_b=dev_f)
                assert got_code == want, f"crew_six {tag}: got fault {got_code}, expected {want}"
            finally:
                override.free()
        print("== crew_six corrupt-word fault checks OK (26/31/32, zero OOB) ==")

        # (G) 200 back-to-back launches of random mixes (no host clearing of work/scratch between launches).
        rng200 = np.random.default_rng(2002026)
        configs: list[tuple[np.ndarray, Room, Room]] = []
        seen_sha: dict[tuple[int, int], str] = {}
        r_status_g = Room(card, np.zeros(1, np.uint32))
        r_scores_g = Room(card, np.zeros((5, 6, EXPERTS), np.float32))
        r_jobs_g = Room(card, np.zeros((37, 4), np.uint32))
        r_work_g = Room(card, np.zeros(64, np.uint32))
        r_middle_g = Room(card, np.zeros((42, 1152), np.float16))
        r_scratch_g = Room(card, np.zeros(INDEX_BYTES + 36 * ROUTE_BYTES, np.uint8))
        r_pre_g, r_mix_g = Room(card, np.zeros((6, 4), np.float32)), Room(card, np.zeros((6, 20), np.float32))
        r_w_g, r_ids_g = Room(card, np.zeros((6, 6), np.float32)), Room(card, np.zeros((6, 6), np.int32))
        r_routes_g, r_shared_g = Room(card, sentinel_buf), Room(card, np.zeros((6, H), np.float16))
        try:
            for c in range(16):
                p_exl = c / 15.0
                t_ids = np.empty((6, TOP), np.int32)
                for r in range(6):
                    n_e = int(rng200.binomial(TOP, p_exl))
                    n_n = TOP - n_e
                    picks = list(rng200.choice(36, size=n_n, replace=False)) + list(100 + rng200.choice(36, size=n_e, replace=False))
                    rng200.shuffle(picks)
                    t_ids[r] = picks
                bf16_c, bias_c = make_router_for(t_ids, fx["base_router"])
                configs.append((t_ids, Room(card, bf16_c.view(np.uint8)), Room(card, bias_c)))
            for step in range(200):
                cfg_i = int(rng200.integers(0, len(configs)))
                t_ids, r_rc, r_bc = configs[cfg_i]
                rows = int(rng200.integers(1, 7))
                ours.door(
                    "crew_six", status=r_status_g, rows=rows, hidden=r_x, router=r_rc, bias=r_bc,
                    sums=r_sums, half=r_half, pre=r_pre_g, mix=r_mix_g,
                    codes0=r_c0, high0=r_h0, scale0=r_s0, codes1=r_c1, high1=r_h1, scale1=r_s1,
                    low=r_low, step=r_step, top=r_top, scores=r_scores_g, weights=r_w_g, ids=r_ids_g,
                    jobs=r_jobs_g, work=r_work_g, middle=r_middle_g, routes=r_routes_g, shared=r_shared_g,
                    slots=fx["n_nat"], places=r_places, cache=r_cache,
                    held=held, words=words, local=dev["local"], blocks=dev["blocks"],
                    bits=dev["bits"], off=dev["off"], scales=dev["scales"], tr=dev["tr"],
                    scratch=r_scratch_g,
                )()
                card.wait()
                assert int(r_status_g.get()[0]) == 0, f"200-launch stress step {step} fault {int(r_status_g.get()[0])}"
                ids_now = r_ids_g.get()[:rows]
                assert np.array_equal(ids_now, t_ids[:rows]), f"200-launch step {step} ids mismatch"
                digest = round_sha256(
                    ids_now, r_w_g.get()[:rows], r_routes_g.get()[: rows * TOP],
                    r_shared_g.get()[:rows], r_pre_g.get()[:rows], r_mix_g.get()[:rows],
                )
                prev = seen_sha.setdefault((cfg_i, rows), digest)
                assert digest == prev, f"200-launch step {step} (cfg={cfg_i}, rows={rows}) non-deterministic!"
            print("== crew_six 200-launch random-mix stress test OK: 200/200 deterministic, 0 hangs, 0 races ==")
        finally:
            for _, r_rc, r_bc in configs:
                r_rc.free()
                r_bc.free()
            for rm in (
                r_status_g, r_scores_g, r_jobs_g, r_work_g, r_middle_g, r_scratch_g,
                r_pre_g, r_mix_g, r_w_g, r_ids_g, r_routes_g, r_shared_g,
            ):
                rm.free()
    finally:
        for rm in (
            *dev.values(), r_x, r_sums, r_half,
            r_c0, r_h0, r_s0, r_c1, r_h1, r_s1, r_low, r_step, r_top,
            r_places, r_cache, r_up, r_ups, r_dn, r_dns,
        ):
            rm.free()


def time_crew_six(card: Card, ours: Kind, fx: dict) -> None:
    """Time `experts.crew_six` across all 4 mixes at 1, 2, 4, and 6 rows (8 laps x 40 iters, min and median)."""
    bank = fx["bank"]
    held, words = len(bank["blocks"]), len(bank["tr"])
    dev = upload_bank(card, bank, None)
    r_x = Room(card, fx["x"])
    r_sums = Room(card, fx["sums"])
    r_half = Room(card, fx["half"])
    r_c0, r_h0, r_s0 = Room(card, fx["codes0"]), Room(card, fx["high0"]), Room(card, fx["scale0"])
    r_c1, r_h1, r_s1 = Room(card, fx["codes1"]), Room(card, fx["high1"]), Room(card, fx["scale1"])
    r_low, r_step, r_top = Room(card, fx["low"]), Room(card, fx["step"]), Room(card, fx["top"])
    r_places, r_cache = Room(card, fx["places"]), Room(card, fx["cache"])
    try:
        for mix in ("all_native", "three_quarter_native", "half_native", "all_exl3"):
            for rows in (1, 2, 4, 6):
                target = make_mix_ids(mix, rows)
                bf16, bias = make_router_for(target, fx["base_router"])
                r_router = Room(card, bf16.view(np.uint8))
                r_bias = Room(card, bias)
                r_status = Room(card, np.zeros(1, np.uint32))
                r_scores = Room(card, np.zeros((5, 6, EXPERTS), np.float32))
                r_jobs = Room(card, np.zeros((37, 4), np.uint32))
                r_work = Room(card, np.zeros(64, np.uint32))
                r_middle = Room(card, np.zeros((42, 1152), np.float16))
                r_scratch = Room(card, np.zeros(INDEX_BYTES + 36 * ROUTE_BYTES, np.uint8))
                r_pre, r_mix = Room(card, np.zeros((6, 4), np.float32)), Room(card, np.zeros((6, 20), np.float32))
                r_w, r_ids = Room(card, np.zeros((6, 6), np.float32)), Room(card, np.zeros((6, 6), np.int32))
                r_routes, r_shared = Room(card, np.zeros((36, H), np.float16)), Room(card, np.zeros((6, H), np.float16))
                try:
                    launch_crew = ours.door(
                        "crew_six", status=r_status, rows=rows, hidden=r_x, router=r_router, bias=r_bias,
                        sums=r_sums, half=r_half, pre=r_pre, mix=r_mix,
                        codes0=r_c0, high0=r_h0, scale0=r_s0, codes1=r_c1, high1=r_h1, scale1=r_s1,
                        low=r_low, step=r_step, top=r_top, scores=r_scores, weights=r_w, ids=r_ids,
                        jobs=r_jobs, work=r_work, middle=r_middle, routes=r_routes, shared=r_shared,
                        slots=fx["n_nat"], places=r_places, cache=r_cache,
                        held=held, words=words, local=dev["local"], blocks=dev["blocks"],
                        bits=dev["bits"], off=dev["off"], scales=dev["scales"], tr=dev["tr"],
                        scratch=r_scratch,
                    )
                    for _ in range(10):
                        launch_crew()
                    card.wait()
                    assert int(r_status.get()[0]) == 0, f"time_crew_six fault {int(r_status.get()[0])}"
                    assert np.array_equal(r_ids.get()[:rows], target)
                    laps = [card.microseconds(launch_crew, 40) for _ in range(8)]
                    uniq = set(int(e) for e in target.ravel())
                    n_nat_u = sum(1 for e in uniq if fx["places"][e] >= 0)
                    n_exl_u = sum(1 for e in uniq if bank["local"][e] >= 0)
                    print(
                        f"TIME crew_six {mix:20s} rows={rows} (nat={n_nat_u:2d} exl={n_exl_u:2d} dist={len(uniq):2d}) ({card.name}): "
                        f"min={min(laps):6.1f} med={float(np.median(laps)):6.1f} | laps={[round(t, 1) for t in laps]}"
                    )
                finally:
                    for rm in (
                        r_router, r_bias, r_status, r_scores, r_jobs, r_work, r_middle, r_scratch,
                        r_pre, r_mix, r_w, r_ids, r_routes, r_shared,
                    ):
                        rm.free()
    finally:
        for rm in (
            *dev.values(), r_x, r_sums, r_half,
            r_c0, r_h0, r_s0, r_c1, r_h1, r_s1, r_low, r_step, r_top,
            r_places, r_cache,
        ):
            rm.free()


def main() -> None:
    args = sys.argv[1:]
    if not args:
        raise SystemExit("usage: trellis.py LIB_DIR [DATA_DIR] [--v8 SO] [--spoil sign|scale|width] [--times]")
    lib_dir = Path(args[0])
    data_dir: Path | None = None
    v8_path: Path | None = None
    spoil: str | None = None
    times = False
    i = 1
    while i < len(args):
        a = args[i]
        if a == "--v8":
            v8_path = Path(args[i + 1])
            i += 2
        elif a == "--spoil":
            spoil = args[i + 1]
            if spoil not in ("sign", "scale", "width"):
                raise SystemExit(f"unknown --spoil {spoil!r}")
            i += 2
        elif a == "--times":
            times = True
            i += 1
        elif a == "--data":
            data_dir = Path(args[i + 1])
            i += 2
        else:
            data_dir = Path(a)
            i += 1
    if data_dir is None and os.environ.get("HONEYPOT_EXL3_DATA"):
        data_dir = Path(os.environ["HONEYPOT_EXL3_DATA"])

    card = Card(0)
    print(f"Card: {card.name}")
    ours = Kind(card, lib_dir, "experts")
    v8p_path = v8_path if v8_path is not None else (lib_dir / "exl3_split_prompt.so")
    v8p = V8SplitPrompt(card, v8p_path, 524288 + READ_MAX_SLOTS * READ_PART_BYTES) if v8p_path.is_file() else None

    bank, decoded = build_synthetic_bank()
    try:
        if spoil is not None:
            failed = False
            try:
                check_read_cases(card, ours, v8p, bank, decoded, spoil, f"spoil-{spoil}")
            except AssertionError as exc:
                print(f"Expected failure caught for --spoil {spoil}: {exc}")
                failed = True
            if not failed:
                raise SystemExit(f"INCONCLUSIVE: --spoil {spoil} was not caught!")
            return

        check_read_cases(card, ours, v8p, bank, decoded, None, "read-5widths")
        for kind in ("sign", "scale", "width"):
            caught = False
            try:
                check_read_cases(card, ours, None, bank, decoded, kind, f"read-broken-{kind}")
            except AssertionError as exc:
                print(f"Read broken-value check ({kind}) rejected as expected: {exc}")
                caught = True
            if not caught:
                raise SystemExit(f"INCONCLUSIVE: read-broken-{kind} was not caught!")

        crew_fx = build_crew_fixture()
        check_mixed_read(card, ours, crew_fx)
        check_crew_six(card, ours, crew_fx, data_dir)

        if times:
            time_crew_six(card, ours, crew_fx)
            time_read(card, ours, v8p, bank)
    finally:
        if v8p is not None:
            v8p.free()


if __name__ == "__main__":
    main()
