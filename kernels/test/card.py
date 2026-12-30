# SPDX-License-Identifier: Apache-2.0
"""For the kernel tests: a card's memory with guards around every piece, its queue and its clock, and the doors as C declares them."""
from __future__ import annotations

import ctypes as C
import re
import threading
from collections.abc import Callable
from pathlib import Path

import numpy as np

GUARD = 4096  # bytes on each side of a piece of memory that a door must leave as they are


def _driver() -> C.CDLL:
    lib = C.CDLL("libcuda.so.1")
    lib.cuGetErrorName.argtypes = [C.c_int, C.POINTER(C.c_char_p)]
    return lib


class Card:
    def __init__(self, number: int) -> None:
        self.cuda = _driver()
        self("cuInit", 0)
        device = C.c_int()
        self("cuDeviceGet", C.byref(device), number)
        name = C.create_string_buffer(100)
        self("cuDeviceGetName", name, 100, device)
        self.name = name.value.decode()
        context = C.c_void_p()
        self("cuDevicePrimaryCtxRetain", C.byref(context), device)
        self("cuCtxSetCurrent", context)
        self.queue = C.c_void_p()
        self("cuStreamCreate", C.byref(self.queue), 0)
        self.start, self.stop = C.c_void_p(), C.c_void_p()
        self("cuEventCreate", C.byref(self.start), 0)
        self("cuEventCreate", C.byref(self.stop), 0)

    def __call__(self, name: str, *arguments: object) -> None:
        function = getattr(self.cuda, {"cuMemAlloc": "cuMemAlloc_v2", "cuMemFree": "cuMemFree_v2", "cuMemcpyHtoD": "cuMemcpyHtoD_v2",
                                       "cuMemcpyDtoH": "cuMemcpyDtoH_v2"}.get(name, name))
        code = function(*arguments)
        if code:
            what = C.c_char_p()
            self.cuda.cuGetErrorName(code, C.byref(what))
            raise RuntimeError(f"{name}: {what.value.decode() if what.value else code}")

    def wait(self, queue: C.c_void_p | None = None) -> None:
        self("cuStreamSynchronize", queue or self.queue)

    def microseconds(self, work: Callable[[], None], times: int, queue: C.c_void_p | None = None) -> float:
        """What one of `times` launches in a row takes on the card."""
        self("cuEventRecord", self.start, queue or self.queue)
        for _ in range(times):
            work()
        self("cuEventRecord", self.stop, queue or self.queue)
        self("cuEventSynchronize", self.stop)
        ms = C.c_float()
        self("cuEventElapsedTime", C.byref(ms), self.start, self.stop)
        return ms.value * 1000 / times


class Room:
    """A piece of the card's memory between two guards."""

    def __init__(self, card: Card, content: np.ndarray) -> None:
        self.card, self.kind, self.shape = card, content.dtype, content.shape
        self.bytes = content.nbytes
        base = C.c_uint64()
        card("cuMemAlloc", C.byref(base), C.c_size_t(self.bytes + 2 * GUARD))
        self.base, self.at = base.value, base.value + GUARD
        self.guard = np.random.default_rng(self.bytes).integers(0, 256, GUARD, np.uint8)
        for side in (self.base, self.at + self.bytes):
            self._up(side, self.guard)
        self.put(content)

    def _up(self, at: int, content: np.ndarray) -> None:
        content = np.ascontiguousarray(content)
        self.card("cuMemcpyHtoD", C.c_uint64(at), content.ctypes.data_as(C.c_void_p), C.c_size_t(content.nbytes))

    def _down(self, at: int, into: np.ndarray) -> np.ndarray:
        self.card("cuMemcpyDtoH", into.ctypes.data_as(C.c_void_p), C.c_uint64(at), C.c_size_t(into.nbytes))
        return into

    def put(self, content: np.ndarray) -> None:
        assert content.nbytes == self.bytes
        self._up(self.at, content)

    def get(self) -> np.ndarray:
        """The content, after a look at the guards."""
        for side, where in ((self.base, "before"), (self.at + self.bytes, "behind")):
            if not np.array_equal(self._down(side, np.empty(GUARD, np.uint8)), self.guard):
                raise AssertionError(f"a program wrote {where} its memory")
        return self._down(self.at, np.empty(self.shape, self.kind))

    def free(self) -> None:
        self.card("cuMemFree", C.c_uint64(self.base))


class Gate:
    """Holds a queue until it is opened. The flag lies in the host's memory: to write into the card's would wait for the queue."""

    def __init__(self, card: Card) -> None:
        self.card, host, there = card, C.c_void_p(), C.c_uint64()
        card("cuMemHostAlloc", C.byref(host), C.c_size_t(4096), 2)  # mapped for the card
        card("cuMemHostGetDevicePointer_v2", C.byref(there), host, 0)
        self.flag, self.there = C.cast(host, C.POINTER(C.c_uint32)), there

    def close(self, queue: C.c_void_p | None = None) -> None:
        self.flag[0] = 0
        self.card("cuStreamWaitValue32_v2", queue or self.card.queue, self.there, 1, 1)  # until it is equal

    def open(self) -> None:
        self.flag[0] = 1

    def lets(self, launch: Callable[[], None], seconds: float = 3.0) -> bool:
        """Whether a launch comes back while its queue still waits. One that does not would wait for ever; it is let out after some seconds."""
        rescue = threading.Timer(seconds, self.open)
        self.close()
        rescue.start()
        try:
            launch()
            return self.flag[0] == 0
        finally:
            rescue.cancel()
            self.open()
            self.card.wait()


NUMBERS = {"int32_t": C.c_int32, "uint32_t": C.c_uint32, "uint64_t": C.c_uint64, "float": C.c_float, "const void*": C.c_void_p, "void*": C.c_void_p}


class Kind:
    """A kernel library and its doors, read from the header that is made from doors.def."""

    def __init__(self, card: Card, folder: Path, name: str) -> None:
        self.card, self.name = card, name
        header = (Path(__file__).parents[1] / "include" / f"{name}_doors.h").read_text()
        self.lib = C.CDLL(str(folder / f"libhoneypot_{name}.so"))
        self.why = getattr(self.lib, f"{name}_why")
        self.why.restype = C.c_char_p
        mark = getattr(self.lib, f"{name}_doors")
        mark.restype = C.c_uint64
        wanted = re.search(r"_DOORS 0x([0-9a-f]+)ull", header)
        assert wanted and mark() == int(wanted[1], 16), f"libhoneypot_{name}.so was built for other doors"
        self.forms: dict[str, type[C.Structure]] = {}
        for form in re.finditer(rf"typedef struct ({name}_\w+)_t \{{\n(.*?)\n\}} \1_t;", header, re.S):
            fields = []
            for line in form[2].splitlines():
                field = re.match(r"\s*(const void\*|void\*|\w+) (\w+)(?:\[(\d+)\])?;", line)
                assert field, line
                number = NUMBERS[field[1]]
                fields.append((field[2], number * int(field[3]) if field[3] else number))
            self.forms[form[1]] = type(form[1], (C.Structure,), {"_fields_": fields})
        self.said(getattr(self.lib, f"{name}_open")(card.queue))

    def said(self, code: int) -> None:
        if code:
            raise RuntimeError(self.why().decode())

    def door(self, name: str, **fields: object) -> Callable[[], None]:
        """A launch of `<kind>_<name>` with these fields, to be called as often as one likes."""
        form = self.forms[f"{self.name}_{name}"]
        fields = dict.fromkeys({field for field, _ in form._fields_} & {"bases", "next_bases"}) | fields  # a matrix need not have any
        missing = {field for field, _ in form._fields_} ^ set(fields)
        assert not missing, f"{self.name}_{name}: {missing}"
        given = form()
        for field, kind in form._fields_:
            value = fields[field]
            setattr(given, field, value.at if isinstance(value, Room) else kind(*value) if isinstance(value, tuple) else value)
        function = getattr(self.lib, f"{self.name}_{name}")
        function.argtypes = [C.c_void_p, C.c_void_p]
        return lambda: self.said(function(C.byref(given), self.card.queue))
