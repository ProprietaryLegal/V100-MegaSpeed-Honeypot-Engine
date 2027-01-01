# SPDX-License-Identifier: Apache-2.0
"""qwen_check_refusals.py LIBS: the 36 newer Qwen4 doors refuse what they cannot do, before anything starts. No card is used.

- rows = 0, rows = 65 (and block = 0, steps = 0, layers = 0, cols = 0)
- an address that is off by 2 bytes, or by 16 where 256 are asked for
- a null address where one is needed

No card is visible here, so a door without its guard tries to start, gets CUDA's own error, and that is what this test looks for: no wrong address
and no wrong count ever reaches a card."""
from __future__ import annotations

import ctypes as C
import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # before any library is loaded
KERNELS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KERNELS / "test"))
from card import Kind  # noqa: E402


class NoCard:
    queue = None


class Shut(Kind):
    """A library whose <kind>_open() finds no card."""

    def said(self, code: int) -> None:
        assert code and "no CUDA-capable device" in self.why().decode(), "a card is visible"


def call_raw(kind: Kind, name: str, **kwargs: object) -> tuple[int, str]:
    full = f"{kind.name}_{name}"
    form = kind.forms[full]()
    for k, v in kwargs.items():
        if isinstance(v, list):
            arr = getattr(form, k)
            for i, x in enumerate(v):
                arr[i] = x
        elif isinstance(v, int) and dict(form._fields_)[k] is C.c_void_p:
            setattr(form, k, C.c_void_p(v))
        else:
            setattr(form, k, v)
    fn = getattr(kind.lib, full)
    fn.argtypes = [C.POINTER(kind.forms[full]), C.c_void_p]
    fn.restype = C.c_int32
    code = fn(C.byref(form), kind.card.queue)
    reason = kind.why().decode() if code else ""
    return code, reason


def expect_refused(kind: Kind, name: str, label: str, **kwargs: object) -> None:
    code, reason = call_raw(kind, name, **kwargs)
    assert code != 0, f"{kind.name}_{name} [{label}] was NOT refused!"
    assert reason, f"{kind.name}_{name} [{label}] refused with empty reason"
    assert "CUDA" not in reason, f"{kind.name}_{name} [{label}] was not refused, it tried to start: {reason}"


def base_fields(kind: Kind, name: str, aligned: int, distinct_posts: list[int]) -> dict[str, object]:
    """Build a valid-looking argument dict (only used as base before breaking one field)."""
    full = f"{kind.name}_{name}"
    form = kind.forms[full]
    d: dict[str, object] = {}
    post_i = 0
    for field, typ in form._fields_:
        if typ is C.c_void_p:
            if field in ("post0", "post1", "post2", "post3", "far0", "far1", "far2", "far3", "mail0", "mail1", "mail2", "mail3"):
                d[field] = distinct_posts[post_i]
                post_i += 1
            elif field in ("mixed", "mix_block", "seen", "matrix") and name.startswith("qwen_mixer"):
                d[field] = 0 if field in ("seen", "matrix") else aligned
            else:
                d[field] = aligned
        elif typ is C.c_float:
            d[field] = 1.0
        elif hasattr(typ, "_length_"):
            if typ._type_ is C.c_float:
                d[field] = [1.0] * typ._length_
            else:
                d[field] = [0] * typ._length_
        else:
            d[field] = 0
    return d


def test_door(
    kind: Kind,
    name: str,
    valid: dict[str, object],
    cases: list[tuple[str, dict[str, object]]],
    req_ptr: str,
    align_bad: int,
) -> int:
    # Always test null required pointer and misaligned pointer!
    all_cases = list(cases)
    all_cases.append((f"null_{req_ptr}", {req_ptr: 0}))
    all_cases.append((f"misaligned_{req_ptr}", {req_ptr: align_bad}))
    for label, patch in all_cases:
        args = dict(valid)
        args.update(patch)
        expect_refused(kind, name, label, **args)
    return len(all_cases)


def main() -> None:
    libs = Path(sys.argv[1])
    card = NoCard()
    base = 0x10000000  # a number that looks like an address of a card
    posts = [base + 256 * i for i in range(8)]
    mis2 = base + 2
    mis16 = base + 16

    att = Shut(card, libs, "attention")
    drf = Shut(card, libs, "draft")
    exp = Shut(card, libs, "experts")
    hd = Shut(card, libs, "head")
    rnd = Shut(card, libs, "round")
    st = Shut(card, libs, "state")

    checked = 0
    doors = 0

    def run(kind: Kind, name: str, overrides: dict[str, object], cases: list[tuple[str, dict[str, object]]], req_ptr: str, align_bad: int = mis2) -> None:
        nonlocal checked, doors
        v = base_fields(kind, name, base, posts)
        v.update(overrides)
        checked += test_door(kind, name, v, cases, req_ptr, align_bad)
        doors += 1

    # --- Attention (5 new doors) ---
    run(att, "qwen_long_index_one",
        {"rows": 16, "keep": 1, "pages": 1, "slots": 16},
        [("rows=0", {"rows": 0}), ("rows=8", {"rows": 8}), ("rows=4097", {"rows": 4097}), ("keep=2", {"keep": 2}), ("slots=15", {"slots": 15}), ("pages=0", {"pages": 0})],
        "projected")
    for name in ("qwen_heads_one", "qwen_heads_twelve_one"):
        cases = [("rows=0", {"rows": 0, "counts": [0]*8}), ("rows=65", {"rows": 65, "counts": [8]*8}), ("room=15", {"room": 15}), ("room=524304", {"room": 524304}), ("stride_odd", {"stride": 18})]
        if "twelve" in name:
            cases.append(("scale=0", {"scale": [0.0, 1.0, 1.0, 1.0]}))
        run(att, name, {"rows": 4, "slots": 4, "room": 64, "which": [0]*8, "counts": [4]+[0]*7, "stride": 256, "first": 0, "places": 16, "angles": 32, "table": 48}, cases, "hidden")
    for name in ("qwen_heads_wide_one", "qwen_heads_wide_twelve_one"):
        cases = [
            ("rows=0", {"rows": 0, "counts": [0]*8}),
            ("rows=65", {"rows": 65, "counts": [8]*8}),
            ("slots=0", {"slots": 0}),
            ("slots=65", {"slots": 65}),
            ("room=0", {"room": 0}),
            ("room=15", {"room": 15}),
            ("room=524304", {"room": 524304}),
            ("room_x_rows_oob", {"room": 524288, "rows": 33, "slots": 8, "which": [0, 1, 2, 3, 4, 0, 0, 0], "counts": [8, 8, 8, 8, 1, 0, 0, 0]}),
            ("stride_zero", {"stride": 0}),
            ("stride_odd", {"stride": 18}),
            ("first_neg", {"first": -16}),
            ("null_hidden", {"hidden": 0}),
            ("misaligned_hidden", {"hidden": mis2}),
        ]
        if "twelve" in name:
            cases.append(("scale=0", {"scale": [0.0, 1.0, 1.0, 1.0]}))
        run(att, name, {"rows": 17, "slots": 4, "room": 64, "which": [0, 1, 2, 0, 0, 0, 0, 0], "counts": [8, 8, 1, 0, 0, 0, 0, 0], "stride": 256, "first": 0, "places": 16, "angles": 32, "table": 48}, cases, "work", align_bad=mis16)

    # --- Draft (9 new doors) ---
    run(drf, "sized_tap_ten", {"rows": 4, "hidden": 2048, "tap": 0},
        [("rows=0", {"rows": 0}), ("rows=4097", {"rows": 4097}), ("tap=10", {"tap": 10}), ("hidden=1024", {"hidden": 1024})], "input")
    run(drf, "half_features_ten", {"rows": 4, "hidden": 2048},
        [("rows=0", {"rows": 0}), ("rows=4097", {"rows": 4097}), ("hidden=1024", {"hidden": 1024})], "taps")
    run(drf, "dense_keep_four", {"rows": 4},
        [("rows=0", {"rows": 0}), ("rows=2049", {"rows": 2049})], "angles")
    for name in ("qwen_past_one", "qwen_past_ten", "qwen_past_ten_one"):
        ov: dict[str, object] = {"rows": 4, "slots": 4, "stride": 256, "first": 0, "angles": 16, "ring": 32, "which": [0]*16, "nth": [0, 1, 2, 3] + [0]*12}
        if name == "qwen_past_ten":
            ov["rank"] = 0
        run(drf, name, ov,
            [("rows=0", {"rows": 0}), ("rows=65", {"rows": 65}), ("slots=0", {"slots": 0}), ("dup_row", {"nth": [0, 0, 2, 3] + [0]*12}), ("stride_odd", {"stride": 18})],
            "taps")
    for name in ("qwen_block_one", "qwen_block_four", "qwen_block_four_one"):
        ov = {"rows": 8, "block": 8, "slots": 4, "stride": 256, "root": 0, "extra": 4, "anchor": 8, "turns": 16, "ring": 32, "answered": 16, "which": [0]*8}
        if name == "qwen_block_four":
            ov["rank"] = 0
        run(drf, name, ov,
            [("rows=0", {"rows": 0}), ("block=0", {"block": 0}), ("rows=64_block=8", {"rows": 64, "block": 8}), ("rows=65", {"rows": 65}), ("stride_odd", {"stride": 18})],
            "output")
    run(drf, "qwen_pick_one",
        {"chats": 1, "steps": 4, "slots": 4, "which": [0]*8, "guessed": [0]*8, "stride": 256, "anchor": 0, "extra": 4, "pitch": 64, "dice": 0, "answered": 144,
         "sharp": 1.0, "luck": 1.0, "tail": 1.0, "miss": 0.0, "warm": 0.0, "deeper": 0.0},
        [("chats=0", {"chats": 0}), ("chats=9", {"chats": 9}), ("steps=0", {"steps": 0}), ("steps=8", {"steps": 8}), ("stride_odd", {"stride": 6})],
        "input")

    # --- Experts (7 new doors) ---
    run(exp, "qwen_rows_one", {"rows": 16},
        [("rows=0", {"rows": 0}), ("rows=8", {"rows": 8}), ("rows=4097", {"rows": 4097})], "hidden")
    run(exp, "qwen_shared_one", {"rows": 16},
        [("rows=0", {"rows": 0}), ("rows=8", {"rows": 8}), ("rows=4097", {"rows": 4097})], "hidden")
    for name in ("qwen_moe_one", "qwen_moe_twelve_one"):
        cases = [("rows=0", {"rows": 0}), ("rows=65", {"rows": 65}), ("half_mix", {"mix_norm": 0, "mix_down": base, "mix_up": base})]
        if "twelve" in name:
            cases.append(("scale=0", {"scale": [0.0, 1.0, 1.0, 1.0, 1.0]}))
        run(exp, name, {"rows": 8}, cases, "hidden")
    for name in ("qwen_wide_one", "qwen_wide_twelve_one"):
        cases = [("rows=0", {"rows": 0}), ("rows=65", {"rows": 65}), ("half_mix", {"mix_norm": 0, "mix_down": base, "mix_up": base})]
        if "twelve" in name:
            cases.append(("scale=0", {"scale": [0.0, 1.0, 1.0, 1.0, 1.0]}))
        run(exp, name, {"rows": 16}, cases, "work", align_bad=mis16)
    run(exp, "qwen_post_one", {"rows": 8},
        [("rows=0", {"rows": 0}), ("rows=65", {"rows": 65})], "sums")

    # --- Head (2 new doors) ---
    run(hd, "qwen_sift_one", {"rows": 8, "columns": 248320},
        [("rows=0", {"rows": 0}), ("rows=65", {"rows": 65}), ("columns=0", {"columns": 0}), ("columns=248321", {"columns": 248321})], "input")
    run(hd, "qwen_sift_wide_one", {"rows": 17, "columns": 248320},
        [("rows=0", {"rows": 0}), ("rows=65", {"rows": 65}), ("columns=0", {"columns": 0}), ("columns=248321", {"columns": 248321}), ("null_work", {"work": 0}), ("misaligned_best", {"best": mis2})], "input")

    # --- Round (2 new doors) ---
    for name in ("qwen_layers_one", "qwen_layers_twelve_one"):
        run(rnd, name, {"steps": 2, "second": 0, "rows": 8},
            [("steps=0", {"steps": 0}), ("steps_odd", {"steps": 3}), ("second_neg", {"second": -2}), ("rows=0", {"rows": 0}), ("rows=65", {"rows": 65})],
            "list")

    # --- State (11 new doors) ---
    run(st, "qwen_block_delta_one", {"rows": 64, "keep": 1},
        [("rows=0", {"rows": 0}), ("rows=8", {"rows": 8}), ("rows=4097", {"rows": 4097}), ("keep=2", {"keep": 2})], "scratch")
    run(st, "qwen_settle_one", {"layers": 30, "slots": 4, "slot": 0, "stride": 755712},
        [("layers=0", {"layers": 0}), ("slots=0", {"slots": 0}), ("slot_neg", {"slot": -1}), ("slot_oob", {"slot": 4}), ("stride_small", {"stride": 16})],
        "tapes")
    for name in ("qwen_delta_one", "qwen_delta_twelve_one"):
        cases = [("rows=0", {"rows": 0, "counts": [0]*8}), ("rows=65", {"rows": 65, "counts": [8]*8}), ("stride_small", {"stride": 16})]
        if "twelve" in name:
            cases.append(("scale=0", {"scale": [0.0, 1.0, 1.0, 1.0]}))
        run(st, name, {"rows": 4, "slots": 4, "which": [0]*8, "counts": [4]+[0]*7, "stride": 755712}, cases, "hidden")
    run(st, "qwen_delta_wide_twelve_one",
        {"rows": 17, "slots": 4, "which": [0, 1, 2, 0, 0, 0, 0, 0], "counts": [8, 8, 1, 0, 0, 0, 0, 0], "stride": 755712},
        [
            ("rows=0", {"rows": 0, "counts": [0]*8}),
            ("rows=8", {"rows": 8, "which": [0]*8, "counts": [8]+[0]*7}),
            ("rows=65", {"rows": 65, "counts": [8]*8}),
            ("counts_1_57", {"rows": 58, "which": [0, 1, 0, 0, 0, 0, 0, 0], "counts": [1, 57, 0, 0, 0, 0, 0, 0]}),
            ("slots=0", {"slots": 0}),
            ("slots=65", {"slots": 65, "which": [64, 1, 2, 0, 0, 0, 0, 0]}),
            ("stride=0", {"stride": 0}),
            ("stride_small", {"stride": 16}),
            ("stride_neg", {"stride": -16}),
            ("stride_odd", {"stride": 18}),
            ("stride_large", {"stride": 67108880}),
            ("scale=0", {"scale": [0.0, 1.0, 1.0, 1.0]}),
            ("null_hidden", {"hidden": 0}),
            ("misaligned_hidden", {"hidden": mis2}),
            ("misaligned_mixed", {"mixed": mis2}),
            ("null_tapes", {"tapes": 0}),
        ],
        "work", align_bad=mis16)
    run(st, "qwen_features_one", {"rows": 4, "slots": 4, "which": [0]*8, "counts": [4]+[0]*7, "stride": 32768, "first": 0, "scale": 1.0},
        [("rows=0", {"rows": 0, "counts": [0]*8}), ("rows=65", {"rows": 65, "counts": [8]*8}), ("stride_small", {"stride": 16}), ("first_neg", {"first": -16})],
        "letters")
    run(st, "qwen_lexed_one", {"rows": 4, "slots": 4, "which": [0]*8, "counts": [4]+[0]*7},
        [("rows=0", {"rows": 0, "counts": [0]*8}), ("rows=65", {"rows": 65, "counts": [8]*8})], "hidden")
    for name in ("qwen_mixer_one", "qwen_mixer_twelve_one"):
        cases = [("rows=0", {"rows": 0}), ("rows=65", {"rows": 65}), ("incoming=2", {"incoming": 2}), ("half_mat", {"incoming": 1, "seen": base, "matrix": 0})]
        if "twelve" in name:
            cases.append(("scale=0", {"scale": [0.0, 1.0, 1.0]}))
        run(st, name, {"rows": 8, "incoming": 0}, cases, "hidden")
    run(st, "qwen_open_twelve", {"rows": 256, "cols": 256, "layout": 0, "scale": 1.0},
        [("rows=0", {"rows": 0}), ("rows=65", {"rows": 65}), ("cols=0", {"cols": 0}), ("scale=0", {"scale": 0.0}), ("layout=3", {"layout": 3})],
        "codes")

    assert doors == 36, f"expected 36 new doors, checked {doors}"
    print(f"qwen_check_refusals: PASS ({doors} new doors, {checked} invalid-input refusals verified)", flush=True)


if __name__ == "__main__":
    main()
