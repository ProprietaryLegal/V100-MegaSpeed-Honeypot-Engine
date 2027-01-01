# SPDX-License-Identifier: Apache-2.0
"""Reach the older build's shared library without naming it in our tests."""
from __future__ import annotations

import _ctypes
import ctypes as C
import os
from collections.abc import Mapping
from pathlib import Path

PREFIX_ENV = "HONEYPOT_OLDER_PREFIX"
PATTERN = "lib*_sm70.so"
CUDA_LIBS = ("libcudart.so.12", "libcublasLt.so.12", "libcublas.so.12")


def _prefix() -> str:
    value = os.environ.get(PREFIX_ENV, "")
    if not value:
        raise SystemExit(f"{PREFIX_ENV} is not set")
    return value


def _find(folder: Path) -> Path:
    if not folder.is_dir():
        raise SystemExit(f"{folder}: not a folder")
    found = sorted(path for path in folder.glob(PATTERN) if path.is_file())
    if len(found) != 1:
        names = ", ".join(path.name for path in found) or "none"
        raise SystemExit(f"{folder}: expected one {PATTERN}, found {len(found)} ({names})")
    return found[0]


class Older:
    """The older build's sm_70 library, opened from a folder with its symbol prefix from the environment."""

    def __init__(self, folder: Path, *, cuda: bool = False, switches: Mapping[str, str] | None = None) -> None:
        self.prefix = _prefix()
        self.folder = Path(folder)
        self.path = _find(self.folder)
        if switches:
            for name, value in switches.items():
                self.switch(name, value)
        if cuda:
            for name in CUDA_LIBS:
                C.CDLL(str(self.folder / name), mode=C.RTLD_GLOBAL)
        self.lib = C.CDLL(str(self.path))
        self._why: _ctypes.CFuncPtr | None = None

    def fn(self, name: str) -> _ctypes.CFuncPtr:
        func: _ctypes.CFuncPtr = getattr(self.lib, f"{self.prefix}{name}")
        return func

    def why(self) -> str:
        if self._why is None:
            func = self.fn("last_error")
            func.restype = C.c_char_p
            self._why = func
        raw: bytes | None = self._why()
        return raw.decode(errors="replace") if raw else ""

    def switch(self, name: str, value: str) -> None:
        os.environ[f"{self.prefix.upper()}{name}"] = value
