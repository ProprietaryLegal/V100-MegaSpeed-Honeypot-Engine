# SPDX-License-Identifier: Apache-2.0
"""A library with more kernels than its list has room for says so when it is opened, and writes nothing behind the list. No card.

CUDA=<toolkit> [CXX=g++-13] python3 kernels/test/test_door_list.py"""
import os
import subprocess
import tempfile
from pathlib import Path

CUDA = Path(os.environ["CUDA"])
HERE = Path(__file__).resolve().parents[1]
PROGRAM = """
#include "common/door.hpp"
static void kernel(int) {}
int main(int argc, char**) {
  for (int i = 0; i < 1025; ++i) honeypot::Kernels{kernel};
  const int32_t said = honeypot::Kernels::bring("many");
  std::printf("%d %s", said, honeypot::why);
}
"""


def main() -> None:
    with tempfile.TemporaryDirectory() as folder:
        source, program = Path(folder, "many.cpp"), Path(folder, "many")
        source.write_text(PROGRAM)
        subprocess.run([os.environ.get("CXX", "g++-13"), "-std=c++20", "-fsanitize=address", f"-I{HERE}", f"-I{CUDA}/include", str(source),
                        f"-L{CUDA}/lib64", "-lcudart_static", "-ldl", "-lrt", "-lpthread", "-o", str(program)], check=True)
        run = subprocess.run([str(program)], capture_output=True, text=True)
        assert run.returncode == 0, run.stderr[:800]
        assert run.stdout == "1 many: more kernels than the library's list has room for", run.stdout
    print("PASS")


if __name__ == "__main__":
    main()
