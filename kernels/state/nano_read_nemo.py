# SPDX-License-Identifier: Apache-2.0
"""The installed four-rank exchanges. Upload all ranks before launching any of them."""
from __future__ import annotations

from contextlib import ExitStack
import ctypes as C
from pathlib import Path

import numpy as np

from cut import Device, Room

P = C.c_void_p
I = C.c_int32
F = C.c_float


class Gemm(C.Structure):
    _fields_ = [("data", P * 4), ("shape", I * 3), ("alpha", F), ("beta", F),
                ("out", C.c_bool), ("acc", C.c_bool)]


class Norm(C.Structure):
    _fields_ = [("buffer", P), ("residual", P), ("norm", P), ("k16", P),
                ("rows", I), ("width", I), ("eps", F), ("gemma", C.c_bool), ("recv", C.c_bool)]


class Wide(C.Structure):
    _fields_ = [("arrays", P * 11), ("rows", I), ("streams", I), ("width", I),
                ("forget", F), ("eps1", F), ("eps2", F)]


def compare(label: str, actual: np.ndarray, installed: np.ndarray, expected: np.ndarray) -> None:
    assert actual.shape == installed.shape == expected.shape
    assert np.isfinite(installed).all() and np.isfinite(actual).all() and np.isfinite(expected).all()
    if np.array_equal(actual.view(np.uint8), installed.view(np.uint8)):
        print(f"{label} equal to the reference, {actual.size} values", flush=True)
        return
    ref = expected.astype(np.float64)
    length = np.linalg.norm(ref)
    old = np.linalg.norm(installed - ref) / length
    new = np.linalg.norm(actual - ref) / length
    print(f"{label} relative L2, reference {old:.10g}, prompt {new:.10g}", flush=True)
    if not new <= old:
        raise AssertionError(f"{label} exceeds the installed error")


def norm(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    return x * w / np.sqrt((x * x).mean(axis=-1, keepdims=True) + 1.e-5)


def exchange(library: Path, devices: list[Device], name: str,
             values: list[dict[str, np.ndarray]]) -> list[dict[str, np.ndarray]]:
    assert (C.sizeof(Gemm), C.sizeof(Norm), C.sizeof(Wide)) == (56, 48, 112)
    assert len(devices) == len(values) == 4
    n = len(values[0][{"routes": "ids", "wide": "initial", "latent": "input"}[name]])
    assert n % 4 == 0
    lib = C.CDLL(str(library.resolve(strict=True)))
    lib.onecat_last_error.restype = C.c_char_p
    lib.onecat_session_compute_stream.restype = P

    def call(symbol: str, *args: object) -> None:
        if getattr(lib, "onecat_" + symbol)(*args):
            raise RuntimeError((symbol, lib.onecat_last_error()))

    sessions, groups = (P * 4)(), (P * 4)()
    streams, fields = [], []
    with ExitStack() as scope:
        for i, d in enumerate(devices):
            d.select()
            session = P()
            call("session_create", i, C.byref(session))
            sessions[i] = session
            scope.callback(lib.onecat_session_destroy, session)
            streams.append(P(lib.onecat_session_compute_stream(session)))
            assert streams[i].value
        call("comm_create_local_p2p", sessions, 4, groups)
        for g in groups:
            scope.callback(lib.onecat_comm_destroy, P(g))
        for d, src in zip(devices, values, strict=True):
            d.select()
            mem = {k: Room(d.card, array) for k, array in src.items()}
            for m in mem.values():
                scope.callback(m.free)
            scope.callback(d.select)
            fields.append(mem)
            d.card("cuCtxSynchronize")
        for i, d in enumerate(devices):
            d.select()
            mem = fields[i]
            group = P(groups[i])
            if name == "routes":
                args = [P(mem[k].at) for k in ("latent", "ids", "gains")]
                call("comm_prefill_gather_routes_direct", group, *args, n // 4, 768, 10, streams[i])
            elif name == "latent":
                desc = Norm(mem["input"].at, None, mem["norm"].at, None, n, 768, 1.e-5, False, False)
                call("comm_prefill_own_rows_norm_direct", group, C.byref(desc), streams[i])
            elif name == "wide":
                keys = ("initial", "wide", "update", "write", "keep", "read", "norm", "output")
                arrays = (P * 11)(*(mem[k].at for k in keys), None, None, None)
                wide = Wide(arrays, n, 3, 3072, .1, 1.e-5, 1.e-5)
                # UPDATE_OWN: the same already summed half update enters both writers.
                call("comm_prefill_wide_res_fast_fp16", group, C.byref(wide), 1, streams[i])
            else:
                raise ValueError(name)
        # The first multiply can synchronously load device code. Every
        # participant must have posted its norm before that can happen.
        if name == "latent":
            for i, d in enumerate(devices):
                d.select()
                mem = fields[i]
                # routed_up_rows adds to the shared output. Start that output
                # at zero to measure the up product on exactly this quarter.
                first = i * (n // 4)
                product = Gemm((P * 4)(mem["input"].at + first * 768 * 2, mem["up"].at,
                                       None, mem["output"].at + first * 3072 * 2),
                               (I * 3)(n // 4, 3072, 768), 1, 1, False, True)
                call("gemm_fp16", P(sessions[i]), C.byref(product), streams[i])
        for i, d in enumerate(devices):
            d.select()
            call("stream_sync", streams[i])
        out = []
        for i, d in enumerate(devices):
            d.select()
            out.append({k: buf.get() for k, buf in fields[i].items()})

    return out


def owner_rows(out: list[dict[str, np.ndarray]], name: str) -> np.ndarray:
    n = len(out[0][name])
    return np.concatenate([v[name][i * n // 4:(i + 1) * n // 4] for i, v in enumerate(out)])


def latent(library: Path, devices: list[Device],
           inputs: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    out = exchange(library, devices, "latent", inputs)
    return dict(mid=owner_rows(out, "input"), output=owner_rows(out, "output"))


def verify(library: Path, devices: list[Device], name: str, result: dict[str, np.ndarray],
           values: list[dict[str, np.ndarray]]) -> None:
    out = exchange(library, devices, name, values)
    n = len(result["ids"] if name == "routes" else result["wide"])
    if name == "routes":
        for rank in out:
            for key in ("latent", "ids", "gains"):
                np.testing.assert_array_equal(result[key].view(np.uint8), rank[key].view(np.uint8))
        print(f"{n} gathered routes, gains and down projection exact with the reference", flush=True)
    elif name == "wide":
        for rank in out[1:]:
            np.testing.assert_array_equal(out[0]["output"].view(np.uint16), rank["output"].view(np.uint16))
        a = values[0]
        keep = 1 - .1 / (1 + np.exp(a["keep"].astype(np.float64)))
        write = 2 / (1 + np.exp(-a["write"].astype(np.float64)))
        read = 1 / (1 + np.exp(-a["read"].astype(np.float64)))
        wide = a["initial"] * keep[:, None] + a["update"][:, None] * write[:, None]
        raw = (wide.astype(np.float16) * read[:, None]).sum(axis=1)
        compare("three streams", result["wide"], owner_rows(out, "wide"), wide)
        compare("wide read", result["output"], out[0]["output"], norm(raw, a["norm"]))
    else:
        raise ValueError(name)
