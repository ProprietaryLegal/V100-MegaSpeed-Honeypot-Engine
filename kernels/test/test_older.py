# SPDX-License-Identifier: Apache-2.0
"""Check kernels/test/older.py against a tiny shared library built in a temporary folder. Needs no card."""
from __future__ import annotations

import ctypes as C
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from older import Older

PREFIX = "demo_"

SOURCE = r"""
#include <cstdint>

static const char* last = "";

extern "C" {

int32_t demo_add(int32_t a, int32_t b) {
    last = "";
    return a + b;
}

int32_t demo_fail(int32_t code) {
    last = "bad input to demo_fail";
    return code;
}

const char* demo_last_error() {
    return last;
}

}
"""


def build_library(destination: Path) -> Path:
    src = destination.with_suffix(".cpp")
    src.write_text(SOURCE)
    subprocess.run(
        ["g++", "-shared", "-fPIC", "-O2", "-Wall", "-Wextra", "-Werror", str(src), "-o", str(destination)],
        check=True,
    )
    src.unlink()
    return destination


class OlderTests(unittest.TestCase):
    def test_found_called_error_and_switch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            lib_path = build_library(folder / "libtiny_sm70.so")
            with mock.patch.dict(os.environ, {"HONEYPOT_OLDER_PREFIX": PREFIX}, clear=True):
                older = Older(folder)
                self.assertEqual(older.path, lib_path)
                add = older.fn("add")
                add.argtypes = [C.c_int32, C.c_int32]
                add.restype = C.c_int32
                self.assertEqual(add(19, 23), 42)
                self.assertEqual(older.why(), "")
                fail = older.fn("fail")
                fail.argtypes = [C.c_int32]
                fail.restype = C.c_int32
                self.assertEqual(fail(7), 7)
                self.assertEqual(older.why(), "bad input to demo_fail")
                older.switch("MG_ATTN1", "1")
                self.assertEqual(os.environ["DEMO_MG_ATTN1"], "1")

    def test_switches_at_init(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            build_library(folder / "libtiny_sm70.so")
            with mock.patch.dict(os.environ, {"HONEYPOT_OLDER_PREFIX": PREFIX}, clear=True):
                Older(folder, switches={"MG_GLOBAL": "1"})
                self.assertEqual(os.environ["DEMO_MG_GLOBAL"], "1")

    def test_cuda_preload(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            build_library(folder / "libtiny_sm70.so")
            empty = folder / "stub.cpp"
            empty.write_text("extern \"C\" int stub_sym() { return 1; }\n")
            for name in ("libcudart.so.12", "libcublasLt.so.12", "libcublas.so.12"):
                subprocess.run(
                    ["g++", "-shared", "-fPIC", "-O2", str(empty), "-o", str(folder / name)],
                    check=True,
                )
            empty.unlink()
            with mock.patch.dict(os.environ, {"HONEYPOT_OLDER_PREFIX": PREFIX}, clear=True):
                older = Older(folder, cuda=True)
                self.assertEqual(older.path, folder / "libtiny_sm70.so")

    def test_none_found(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "libunrelated.so").write_bytes(b"")
            with mock.patch.dict(os.environ, {"HONEYPOT_OLDER_PREFIX": PREFIX}, clear=True):
                with self.assertRaises(SystemExit) as caught:
                    Older(folder)
            message = str(caught.exception)
            self.assertIn(str(folder), message)
            self.assertIn("none", message)

    def test_several_found(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "liba_sm70.so").write_bytes(b"")
            (folder / "libb_sm70.so").write_bytes(b"")
            with mock.patch.dict(os.environ, {"HONEYPOT_OLDER_PREFIX": PREFIX}, clear=True):
                with self.assertRaises(SystemExit) as caught:
                    Older(folder)
            message = str(caught.exception)
            self.assertIn(str(folder), message)
            self.assertIn("liba_sm70.so", message)
            self.assertIn("libb_sm70.so", message)

    def test_prefix_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "libtiny_sm70.so").write_bytes(b"")
            with mock.patch.dict(os.environ, {}, clear=True):
                with self.assertRaises(SystemExit) as caught:
                    Older(folder)
            message = str(caught.exception)
            self.assertIn("HONEYPOT_OLDER_PREFIX", message)
            self.assertNotIn("\n", message)

    def test_not_a_folder(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "missing"
            with mock.patch.dict(os.environ, {"HONEYPOT_OLDER_PREFIX": PREFIX}, clear=True):
                with self.assertRaises(SystemExit) as caught:
                    Older(missing)
            self.assertIn(str(missing), str(caught.exception))


if __name__ == "__main__":
    unittest.main()
