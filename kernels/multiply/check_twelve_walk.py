# SPDX-License-Identifier: Apache-2.0
"""Exercise a Muse shard, including both kinds of step in one real round.
Use the mail arrangement of test/walk_shared.py on one GPU. This checks
computation and ordering, not NVLink. Inputs of each product are real rows
captured separately, so a wrong intermediate cannot hide a second error.
"""
import argparse
import ctypes as C
import json
from pathlib import Path

import numpy as np

from check_twelve import Card, Kind, Product, ROLES, Rooms
from card import Room
from muse_table import weight
from walk import COUNTS, STEP_BYTES, Launch, Made

H, MOST = 6656, 80
O, DOWN = "self_attn.o_proj", "mlp.down_proj"


def data(path: Path, name: str, count: int = 1):
    with path.open("rb") as f:
        length = int.from_bytes(f.read(24)[12:16], "little")
        head = json.loads(f.read(length))
    ts = head["tensors"]
    index = next(k for k, w in enumerate(ts) if w["name"] == name)
    group = ts[index:index + count]
    w = group[0]
    size = sum(t["bytes"] for t in group)
    assert group[-1]["offset"] + group[-1]["bytes"] == w["offset"] + size
    start = (24 + length + (1 << 21) - 1) & -(1 << 21)
    return group, np.memmap(path, np.uint8, "r", offset=start + w["offset"], shape=(size,))


def head_reference(root: Path, item: dict, x: np.ndarray):
    key = "lm_head.weight"
    path = root / json.loads((root / "model.safetensors.index.json").read_text())["weight_map"][key]
    with path.open("rb") as f:
        size = int.from_bytes(f.read(8), "little")
        spec = json.loads(f.read(size))[key]
    assert spec["dtype"] == "BF16" and item["layout"] == "fp12"
    src = np.memmap(path, np.uint16, "r", offset=8 + size + spec["data_offsets"][0], shape=tuple(spec["shape"]))
    # Both ends of the first and last strip and each 512-column group in between.
    n = item["shape"][0]
    sample = np.unique(np.r_[0, 7, np.arange(0, n, 512), n-8, n-1])
    step = 2.**(item["by"] - 24)
    w = (src[sample].astype(np.uint32) << 16).view(np.float32).astype(np.float64)
    w = np.rint(w / step) * step
    a = x.astype(np.float64)
    u = H // 4 * 2.**-23
    return sample, a @ w.T, (np.abs(a) @ np.abs(w).T) * (u / (1 - u))


def check(args: argparse.Namespace) -> None:
    products = {role: Product(args, role) for role in ROLES}
    att, mlp = products["attention"], products["mlp"]
    cards = att.cards
    assert cards in (2, 4) and mlp.columns == 19968 // cards
    packed = args.pack / "rank0.hpk"
    head = args.head_pack / "rank0.hpk" if args.head_pack else packed
    mid = args.mid_pack / "rank0.hpk" if args.mid_pack else packed
    [item], head_codes = data(head, "lm_head.weight")
    columns = 202240 // cards
    assert item["shape"] == [columns, H] and head_codes.size == columns * H * 3 // 2
    qpn, codes = data(mid, "layers.0.mlp.gate_proj.weight", 2)
    _, scales = data(mid, "layers.0.mlp.gate_proj.weight_scale", 2)
    assert all(t["layout"] == "qpn2" and t["shape"] == [mlp.columns, H] for t in qpn)
    assert scales.size * 8 == codes.size == mlp.columns * H
    samples, want, error = head_reference(args.head_original or args.original, item, att.x[:16])
    truth = {k: p.truth(p.x[:16, :p.width]) for k, p in products.items() if k in (O, DOWN)}
    mail_size = MOST * (768 + 4 * cards * H)
    for turn in (0, 1):
        for rank in range(cards):
            for r in range(MOST):
                byte = 768 * MOST + ((turn * cards + rank) * MOST + r) * H * 2
                assert 768 * MOST <= byte and byte + 2 * H <= mail_size
    print(cards, "ranks, real layer and head, mail bounds and FP64 sums ready", flush=True)
    if args.host:
        return
    card = Card(0)
    mul, links, walk = (Kind(card, args.device, group) for group in ("multiply", "links", "round"))
    make = walk.lib.round_list
    make.restype, make.argtypes = Made, [C.c_void_p, C.c_int32, C.c_void_p, C.c_int32]
    with Rooms(card) as fixed:
        panels, factors, plane = fixed(codes), fixed(scales), fixed(head_codes)
        weights = {k: fixed(p.codes) for k, p in products.items()}
        inputs = {k: fixed(np.ascontiguousarray(p.x[:MOST, :p.width])) for k, p in products.items()}
        norms = [fixed(weight(packed, f"layers.12.{n}_layernorm.weight"))
                 for n in ("post_attention", "pre_feedforward", "post_feedforward", "input")]
        expanded = fixed.empty(np.float16, H, max(att.n, mlp.n // 3))
        sums = fixed.empty(np.float32, MOST, mlp.n * cards)
        prior = {}
        for rows in (*range(1, 17), 17, 80):
            for mixed in ((False, True) if rows <= 16 else (False,)):
                def execute(join: bool) -> dict[str, np.ndarray]:
                    with Rooms(card) as room:
                        out: dict[str, Room] = {}
                        records = []
                        def output(key: str, n: int) -> Room:
                            out[key] = room(np.full((rows, n), np.nan, np.float16))
                            return out[key]

                        def put(number: int, kind: Kind, name: str, **fields) -> None:
                            form = kind.forms[f"{kind.name}_{name}"]
                            assert set(fields) == {k for k, _ in form._fields_}
                            fields = {k: v.at if isinstance(v, Room) else v for k, v in fields.items()}
                            if join:
                                records.append((number, form(**fields)))
                            else:
                                kind.door(name, **fields)()

                        mail = room(np.zeros(mail_size, np.uint8))
                        state = room(np.zeros(256, np.uint8))
                        out["past"] = room(att.x[:rows].copy())
                        slots = {f"mail{i}": mail.at + i * MOST * H * 2 if i < cards else None for i in range(4)}
                        def send(role: str, index: int) -> None:
                            p = products[role]
                            put(18, links, "twelve", rank=0, cards=cards, most=MOST, state=state, **slots,
                                rows=rows, width=p.width, columns=H, parts=p.parts, factor=p.scale[0], eight=int(p.eight),
                                codes=weights[role], input=inputs[role], post_eps=1e-8, next_eps=1e-5, next_gemma=1,
                                post=norms[index], next=norms[index+1], hidden=output(role, H), past=out["past"])

                        put(16, mul, "twelve_split", rows=rows, width=H, columns=att.columns, kv_columns=att.kv,
                            parts=att.parts, scale=att.scale, codes=weights["attention"], input=inputs["attention"],
                            expanded=expanded, sums=sums, q=output("q", att.columns), gate=output("gate", att.columns),
                            k=output("k", att.kv), v=output("v", att.kv))
                        send(O, 0)
                        if mixed:
                            put(3, mul, "silu", rows=rows, width=H, columns=mlp.columns, parts=cards,
                                scale=tuple(t["global_scale"] for t in qpn), codes=panels, scales=factors,
                                bases=None, input=inputs["mlp"], sums=sums, met=room(np.zeros(mlp.columns // 16, np.uint32)),
                                output=output("mlp", mlp.columns))
                        else:
                            put(17, mul, "twelve_silu", rows=rows, width=H, columns=mlp.columns, parts=mlp.parts,
                                scale=mlp.scale, eight=int(mlp.eight), codes=weights["mlp"], input=inputs["mlp"], expanded=expanded,
                                sums=sums, output=output("mlp", mlp.columns))
                        send(DOWN, 2)
                        put(15, mul, "twelve_rows", rows=rows, width=H, columns=columns, parts=item["parts"],
                            scale=2.**(item["by"]-3), eight=0, codes=plane, input=inputs["attention"], output=output("head", columns))
                        if join:
                            table = np.zeros((16, STEP_BYTES), np.uint8)
                            calls = (Launch * len(records))(*(Launch(i, C.addressof(d)) for i, d in records))
                            made = make(calls, len(calls), table.ctypes.data, len(table))
                            assert (made.launches, made.steps, made.cards) == (5, 8, cards)
                            counts = room(np.zeros(COUNTS, np.uint32))
                            walk.door("walk", steps=made.steps, heads=made.heads, cards=cards, several=made.several,
                                      rows=made.rows, list=room(table), counts=counts)()
                        card.wait()
                        assert not state.get()[:4].any()
                        if join:
                            assert not counts.get().any()
                        result = {k: v.get() for k, v in out.items()}
                        assert all(np.isfinite(v).all() and v.any() for v in result.values())
                        banks = mail.get()[768 * MOST:].view(np.uint16).reshape(2, cards, MOST, H)
                        for bank, key in enumerate((O, DOWN)):
                            sent = banks[bank, :, :rows]
                            for copy in sent[1:]:
                                np.testing.assert_array_equal(copy, sent[0])
                            assert (sent[:, :, ::2] & 1).all()
                            result["sent " + key] = sent[0].copy()
                        return result

                first = execute(False)
                # A word keeps the same bits when other writers join. Compare
                # every retained prefix across both the 8- and 16-row cuts.
                if mixed in prior:
                    for key, old in prior[mixed].items():
                        np.testing.assert_array_equal(first[key][:len(old)].view(np.uint16),
                                                      old.view(np.uint16), err_msg=f"{key} at {rows}")
                prior[mixed] = first
                if rows <= 16:
                    joined = execute(True)
                    for k in first:
                        np.testing.assert_array_equal(first[k].view(np.uint16), joined[k].view(np.uint16), err_msg=k)
                    got = joined["head"][:, samples]
                    ulp = np.spacing(np.abs(got)).astype(np.float64)
                    assert (np.abs(got - want[:rows]) <= ulp / 2 + error[:rows]).all()
                for role, (ix, y, bound, _) in truth.items():
                    bits = first["sent " + role][:16].copy()
                    bits[:, ::2] &= 0xfffe
                    share = bits.view(np.float16)[:, ix]
                    ulp = np.spacing(np.abs(share)).astype(np.float64)
                    assert (np.abs(share - y[:rows]) <= ulp * np.where(ix % 2, .5, 1.) + bound[:rows]).all()
                print(rows, "rows", "mixed" if mixed else "fp12", sum(v.size for v in first.values()), "values", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("original", type=Path)
    p.add_argument("pack", type=Path)
    p.add_argument("rows", type=Path)
    p.add_argument("--head-original", type=Path)
    p.add_argument("--head-pack", type=Path)
    p.add_argument("--mid-pack", type=Path)
    p.set_defaults(layer=12)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--host", action="store_true")
    mode.add_argument("--device", type=Path)
    check(p.parse_args())
