# SPDX-License-Identifier: Apache-2.0
# The declarations are those of 1CatRT at 651a55f5cd (Apache-2.0, Copyright (c) 2025-2026 1CatAI and contributors),
# csrc/sm70/include/onecat/*.h, written for ctypes; the functions with `gqa_round` and `local_sandwich` are PLI Labs' own.
"""The reference's kernel library (lib1cat_sm70.so), for tests beside it."""
from __future__ import annotations

import ctypes as C
import os
from collections.abc import Callable
from pathlib import Path

from card import Card, Room

P, I, F, B, Z = C.c_void_p, C.c_int32, C.c_float, C.c_bool, C.c_size_t


def form(name: str, **fields: object) -> type[C.Structure]:
    return type(name, (C.Structure,), {"_fields_": list(fields.items())})


Qpn2Ex = form("Qpn2Ex", a_fp16=P, a_k16=P, w_codes=P, w_scales=P, global_scale=F, out_fp16=P, out_k16=P, workspace=P, workspace_bytes=Z,
              m=I, n=I, k=I, fuse_silu_mul=B)
Gemm = form("Gemm", input=P, weight_codes=P, weight_scales=P, global_scale=P, global_scale_host=F, bias=P, output=P, workspace=P,
            workspace_bytes=Z, m=I, n=I, k=I, layout=I, fuse_silu_mul=B)
Split4 = form("Split4", a_fp16=P, a_k16=P, w_codes=P, w_scales=P, global_scale=F, out0=P, out1=P, out2=P, out3=P, w0=I, w1=I, w2=I, w3=I,
              workspace=P, workspace_bytes=Z, m=I, k=I)
QkNorm = form("QkNorm", q=P, k=P, v=P, q_norm_w=P, k_norm_w=P, cos_sin_cache=P, positions=P, slot_mapping=P, k_cache=P, v_cache=P,
              k_scales=P, v_scales=P, num_tokens=I, num_q_heads=I, num_kv_heads=I, head_dim=I, rotary_dim=I, block_size=I, rms_eps=F,
              gemma_norm=B, neox_style=B, kv_codec=I)
Paged = form("Paged", q=P, k_cache=P, v_cache=P, k_scales=P, v_scales=P, block_table=P, seq_lens=P, query_start_loc=P, output=P, workspace=P,
             workspace_bytes=Z, num_seqs=I, num_tokens=I, max_q_len=I, max_kv_len=I, max_blocks_per_seq=I, num_q_heads=I, num_kv_heads=I,
             head_dim=I, block_size=I, sliding_window=I, softmax_scale=F, kv_codec=I, is_causal=B)
Sandwich = form("Sandwich", hidden_inout=P, residual_inout=P, post_norm_weight=P, next_norm_weight=P, k16_output=P, num_tokens=I,
                hidden_size=I, post_eps=F, next_eps=F, post_gemma_style=B, next_gemma_style=B, recv_only=B)
Softcap = form("Softcap", logits=P, num_rows=I, local_vocab_size=I, vocab_offset=I, unpadded_vocab_size=I, softcap=F, logits_fp32=B)
Rms = form("Rms", input=P, hidden_inout=P, residual_inout=P, gate_z=P, weight=P, output=P, num_tokens=I, num_heads=I, hidden_size=I, eps=F,
           gemma_style=B)
DenseLinear = form("DenseLinear", a_fp16=P, a_k16=P, w_codes=P, w_scales=P, w_zeros=P, global_scales=P, ba_fp16_weight=P, outputs=P, out_k16=P,
                   out_ba=P, w_n_list=P, out_n_list=P, workspace=P, workspace_bytes=Z, slot0_peer0=P, slot0_peer1=P, slot0_peer2=P, slot1_peer0=P,
                   slot1_peer1=P, slot1_peer2=P, push_gen=P, push_world_size=I, num_weights=I, num_outs=I, n_ba=I, m=I, k=I, block_n=I, block_k=I,
                   weight_dtype=I, layout=I, ggml_type=I, fuse_silu_mul=B, has_zero_point=B, zeros_are_fp16=B)
SplitRows = form("SplitRows", src=P, out0=P, out1=P, out2=P, out3=P, num_tokens=I, d0=I, d1=I, d2=I, d3=I)

SWITCHES = ("ATTN1", "COMPACT", "LONGKV", "ONENORM")  # as the measured build has them on one card


class Present:
    def __init__(self, card: Card, number: int, folder: Path) -> None:
        for switch in SWITCHES:
            os.environ[f"ONECAT_MG_{switch}"] = "1"
        for name in ("libcudart.so.12", "libcublasLt.so.12", "libcublas.so.12"):
            C.CDLL(str(folder / name), mode=C.RTLD_GLOBAL)
        self.card, self.lib = card, C.CDLL(str(folder / "lib1cat_sm70.so"))
        self.lib.onecat_last_error.restype = C.c_char_p
        self.session, self.queue = P(), P()
        self.said(self.lib.onecat_session_create(number, C.byref(self.session)))
        self.said(self.lib.onecat_stream_create(self.session, 0, C.byref(self.queue)))
        ready = B()
        self.said(self.lib.onecat_gqa_round_prepare(self.queue, C.byref(ready)))
        self.has_round = ready.value

    def said(self, code: int) -> None:
        if code:
            raise RuntimeError(f"present library: {code} {self.lib.onecat_last_error().decode()}")

    @property
    def driver_queue(self) -> P:
        """The driver's queue inside of theirs: the first thing in it."""
        return P(C.cast(self.queue, C.POINTER(P))[0])

    def with_form(self, name: str, kind: type[C.Structure], *before: object, **fields: object) -> Callable[[], None]:
        """A launch of onecat_<name>(before..., &form, queue)."""
        given = kind()
        for field, value in fields.items():
            setattr(given, field, value.at if isinstance(value, Room) else value)
        function = getattr(self.lib, f"onecat_{name}")
        return lambda: self.said(function(*before, C.byref(given), self.queue))

    def round(self, norm: QkNorm, paged: Paged, gate: Room, family: Room) -> Callable[[], None]:
        function = self.lib.onecat_gqa_round_tree_fp16
        return lambda: self.said(function(C.byref(norm), C.byref(paged), P(gate.at), P(family.at), self.queue))

    def prompt(self, paged: Paged, gate: Room) -> Callable[[], None]:
        function = self.lib.onecat_paged_attention_gated_fp16
        return lambda: self.said(function(self.session, C.byref(paged), P(gate.at), self.queue))

    def plain(self, name: str, *arguments: object) -> Callable[[], None]:
        function = getattr(self.lib, f"onecat_{name}")
        values = [P(a.at) if isinstance(a, Room) else a for a in arguments]
        return lambda: self.said(function(*values, self.queue))
