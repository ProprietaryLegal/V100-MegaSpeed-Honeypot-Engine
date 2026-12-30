# SPDX-License-Identifier: Apache-2.0
"""Runs programs of the card on the processor, each table no larger than its door promises, and ends at the first load or store outside of one. No card is needed.

  on_processor.py [--only WORDS] [--faults]

CUDA names a CUDA 12.x toolkit, of which only the headers are used; g++ 13 or later, x86-64. It plays the doors multiply_plain, multiply_split and multiply_silu with the matrices of Muse as one, two
and four cards have them, with scales and with bases, and what comes out has to be the plain product, number for number. Where a door says that scales are not read, nobody may read them. Then it plays
multiply/strips.cuh, the products of up to sixteen rows with weights of twelve and eight bits, for which the order of the sums has to be right as well. --only plays the cases whose names hold WORDS.
--faults breaks the programs in turn and wants each of them caught. processor/card.h plays the card. Ends with 0 if every case held, 1 if one did not."""
from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
KERNELS = HERE.parent

# What only a card can read, and what stands for it. A line that nobody knows stays as it is, and the processor's assembler refuses it.
WORDS = [(re.escape(old), new) for old, new in {
    'asm volatile("fence.acq_rel.gpu;");': "std::atomic_thread_fence(std::memory_order_acq_rel);",
    'asm volatile("mov.u32 %0, %%tid.x;" : "=r"(thread));': "thread = threadIdx.x;",
    'asm volatile("" : "+l"(x));': ";",
    'asm volatile("" : "+r"(x));': ";",
    'asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(at));': "v = card::of_shared<uint4>(at);",
    'asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" ::"r"(at), "r"(x.x), "r"(x.y), "r"(x.z), "r"(x.w) : "memory");': "card::of_shared<uint4>(at) = x;",
    'asm volatile("ld.global.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(at));': "v = card::load(at);",
    'asm volatile("ld.global.u8 %0, [%1];" : "=r"(v) : "l"(at));': "v = card::load(at);",
    'asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(at));': "v = card::load(at);",
    "__cvta_generic_to_shared(": "card::in_shared(",
    "extern __shared__ __align__(16) char hall[];": "#define hall card::shared_from_launch()",
    "return answer(door, cudaLaunchKernel(kernel, blocks, dim3(threads), args, shared, static_cast<cudaStream_t>(queue)));":
        "card::launch(reinterpret_cast<const void*>(kernel), blocks.x, threads, shared, [&] { kernel(what); });\n  return 0;",
}.items()] + [
    (r'asm volatile\(\s*"mma\.sync\.aligned\.m8n8k4\.row\.col\.f32\.f16\.f16\.f32 "[^;]*;\\n"[^;]*;', "card::block->row_column({&v0, &v1, &v2, &v3, &v4, &v5, &v6, &v7}, a, b);"),
    (r"^( *)__shared__ (?:__align__\(16\) )?([\w:]+(?:<[^;]*>)?) (\w+);", r"\1auto& \3 = card::shared<\2>();"),
    (r"^( *)(\w+)<<<(\w+), (\w+)>>>\((.*)\);", r"\1card::launch(reinterpret_cast<const void*>(&\2), \3, \4, 0, [=] { \2(\5); });"),
    # What is brought to the second cache has to be there too.
    (r'asm volatile\("prefetch\.global\.L2 \[%0\];" ::"l"\((.*)\)\);', r"card::ahead(\1);"),
    # An index into a part of the shared memory that is handed on by its first number: the compiler does not know there where it ends.
    (r"\bsecond\[(n(?: \+ step - 1)?)\]", r"card::within(second, \1, Ways)"),
    (r"float\* error = pair\.error\[warp\];", "auto& error = pair.error[warp];"),
]


def prepared(files: dict[Path, Path], faults: list[dict[str, str]] = []) -> None:
    """Copies files from -> to with the processor's words in the place of the card's. A fault is {"file", "old", "new"}: `old` has to stand in the file once."""
    for source, to in files.items():
        text = source.read_text()
        for fault in faults:
            if source.match(fault["file"]):
                if text.count(fault["old"]) != 1:
                    raise SystemExit(f"{fault['name']}: its line stands {text.count(fault['old'])} times in {source.name}")
                text = text.replace(fault["old"], fault["new"])
        for old, new in WORDS:
            text = re.sub(old, new if "\\" in new else new.replace("\\", r"\\"), text, flags=re.M)
        to.parent.mkdir(parents=True, exist_ok=True)
        to.write_text(text)


def compiled(source: Path, out: Path, *more: str) -> None:
    toolkit = Path(os.environ.get("CUDA", "/usr/local/cuda-12.8"))
    include = toolkit / "include"
    if not (include / "cuda_fp16.h").exists():
        raise SystemExit(f"no headers of CUDA in {toolkit}/include. Set CUDA to a CUDA 12.x toolkit.")
    # Moving /usr/include ahead of the C++ headers breaks #include_next in cstdlib.
    headers = [] if include.resolve() == Path("/usr/include") else ["-isystem", str(include)]
    words = ["g++", "-std=c++20", "-O2", "-g1", "-march=native", "-ffp-contract=off", "-fno-strict-aliasing", "-fsanitize=address,bounds-strict,alignment", "-fno-sanitize-recover=all", "-w",
             "-include", str(HERE / "processor/card.h"), "-I", str(HERE / "processor"), *headers, *more, str(source), "-o", str(out), "-pthread"]
    subprocess.run(words, check=True)


def run(program: Path, *words: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run([program, *words], text=True, capture_output=True, env=os.environ | {"ASAN_OPTIONS": "detect_stack_use_after_return=0:detect_leaks=0:exitcode=4"})


def reason(run: subprocess.CompletedProcess[str]) -> str:
    """Why it ended: the case, our own words or those of the address checker, and the line of the kernel."""
    lines = run.stderr.splitlines()
    case = [line.removeprefix("plays").strip() for line in run.stdout.splitlines() if line.startswith("plays")]
    what = [re.sub(r"^\S*/|^==\d+==ERROR: | \(pc 0x.*", "", line) for line in lines if line.startswith("WRONG") or "ERROR: AddressSanitizer" in line or "runtime error" in line]
    where = [found[1] for line in lines if (found := re.search(r"^ *#\d+ .*/(?:multiply|common|quant)/([\w.]+:\d+)", line))]
    return ", ".join((*case[-1:], *what[:1], *where[:1])) or f"ended with {run.returncode}"


# A program that is broken like this reads or writes outside of a table, or outside of its shared memory.
FAULTS = [
    {"name": "bases-too-far", "file": "multiply/crew.cuh", "only": "Q, gate, K, V, 1 card, 24 rows, bases", "old": "size_t(panel(p + other))) * 32 + lane);", "new": "size_t(panel(p + other))) * 64 + lane);"},
    {"name": "a-panel-too-many", "file": "multiply/crew.cuh", "only": "odd, 24 rows, bases", "old": "min(2 * pair + of_pair, a.panels - 1)", "new": "2 * pair + of_pair"},
    {"name": "codes-behind-the-last", "file": "multiply/crew.cuh", "only": "O, 1 card, 24 rows, bases", "old": "if (at + g / 4 * 4 < many) {", "new": "{"},
    {"name": "a-row-too-many", "file": "multiply/crew.cuh", "only": "O, 1 card, 17 rows, bases", "old": "brought[j] = top + row < a.rows && from < many ?", "new": "brought[j] = from < many ?"},
    {"name": "sums-too-far", "file": "multiply/crew.cuh", "only": "O, 1 card, 65 rows, scales", "old": "      if (strip * Eights + i < eights)\n", "new": "      if (true)\n"},
    {"name": "scales-with-bases", "file": "multiply/crew.cuh", "only": "O, 1 card, 24 rows, bases", "old": "if constexpr (!F::Bases) scale[g][p]", "new": "if constexpr (true) scale[g][p]"},
    {"name": "out-too-far", "file": "multiply/crew.cuh", "only": "O, 1 card, 17 rows, bases", "old": "      if (row < rows) {\n", "new": "      if (true) {\n"},
    {"name": "gather-behind-the-last", "file": "multiply/gather.cuh", "only": "Q, gate, K, V, 4 cards, 24 rows, scales", "old": "turn + Ahead < many ? Ahead * 32 : 0", "new": "Ahead * 32"},
    {"name": "gather-a-row-too-many", "file": "multiply/gather.cuh", "only": "Q, gate, K, V, 4 cards, 25 rows, scales", "old": "if (eight < Eights && top + eight * 8 + k % 2 * 4 + row4 < a.rows)", "new": "if (eight < Eights)"},
    {"name": "gather-shared-too-far", "file": "multiply/gather.cuh", "only": "Q, gate, K, V, 4 cards, 24 rows, scales", "old": "k % F::Half][seat.row]", "new": "k % F::Half + F::Half][seat.row]"},
]
# The same for multiply/strips.cuh; some of these give a wrong number and stay inside.
STRIP_FAULTS = [
    {"name": "strips-pieces-by-steps", "file": "multiply/strips.cuh", "only": "three phases of odd length, twelve bits, 3 rows", "old": "first_two = laid % S::Piece == 0", "new": "first_two = step % Steps == 0"},
    {"name": "strips-scales-too-late", "file": "multiply/strips.cuh", "only": "three phases of odd length, eight bits, 3 rows", "old": "    __syncwarp();  // the next step", "new": "    // the next step"},
    {"name": "strips-scales-behind-the-last", "file": "multiply/strips.cuh", "only": "down of two cards, eight bits, 3 rows", "old": "if (k * 32 + lane < units()) asm", "new": "asm"},
    {"name": "strips-units-behind-the-last", "file": "multiply/strips.cuh", "only": "down of four cards, eight bits, 3 rows, two", "old": "if (togo > Near && of.near)", "new": "if (of.near)"},
    {"name": "strips-a-strip-too-many", "file": "multiply/strips.cuh", "only": "attention, twelve bits, 3 rows", "old": "min(task * wide + warp % wide, all - 1)", "new": "task * wide + warp % wide"},
    {"name": "strips-a-row-too-many", "file": "multiply/strips.cuh", "only": "attention, twelve bits, 3 rows", "old": "if (b.row >= share.rows() || at >= units())", "new": "if (at >= units())"},
    {"name": "strips-old-sums", "file": "multiply/strips.cuh", "only": "gate and up, twelve bits, 9 rows", "old": "if (until >= of.span >> 5) v.x", "new": "v.x"},
    {"name": "strips-other-order", "file": "multiply/strips.cuh", "only": "O of two cards, twelve bits, 9 rows", "old": "const float a = add(s.v0, 4), b = add(s.v1, 4), c = add(s.v2, 4), d = add(s.v3, 4);", "new": "const float a = add(s.v0, 8), b = add(s.v1, 4), c = add(s.v2, 4), d = add(s.v3, 4);"},
]


def doors(folder: Path, faults: list[dict[str, str]]) -> Path:
    files = {file: folder / file.relative_to(KERNELS) for part in ("common", "include", "multiply") for file in (KERNELS / part).iterdir() if file.suffix in (".h", ".hpp", ".cuh") or file.name == "crew.cu"}
    prepared(files, faults)
    shutil.copy(HERE / "processor/doors.cpp", folder / "doors.cpp")
    compiled(folder / "doors.cpp", folder / "doors", "-x", "c++")
    return folder / "doors"


def strips(folder: Path, faults: list[dict[str, str]]) -> Path:
    """The products with weights of twelve and eight bits: processor/strips.cpp."""
    files = {file: folder / file.relative_to(KERNELS) for part in ("common", "include", "multiply") for file in (KERNELS / part).iterdir() if file.suffix in (".h", ".hpp", ".cuh")}
    prepared(files, faults)
    shutil.copy(HERE / "processor/strips.cpp", folder / "strips.cpp")
    compiled(folder / "strips.cpp", folder / "strips", "-x", "c++")
    return folder / "strips"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", default="")
    parser.add_argument("--faults", action="store_true")
    said = parser.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        if not said.faults:
            held = played = 0
            for made in (strips, doors):
                ran = run(made(Path(folder, made.__name__), []), said.only)
                if "nothing was played" in ran.stdout:
                    continue
                print(ran.stdout, end="")
                if ran.returncode:
                    print("NOT all held:", reason(ran))
                played, held = played + 1, held + (ran.returncode == 0)
            return int(not played or held < played)

        def tried(fault: dict[str, str]) -> bool:
            made = strips if fault in STRIP_FAULTS else doors
            ran = run(made(Path(folder, fault["name"]), [fault]), fault["only"])
            caught = ran.returncode != 0
            print(f"{'caught' if caught else 'MISSED'}  {fault['name']}: {reason(ran) if caught else 'every case held'}", flush=True)
            return caught

        with ThreadPoolExecutor(4) as pool:
            return int(not all(pool.map(tried, [fault for fault in STRIP_FAULTS + FAULTS if said.only in fault["name"]])))


if __name__ == "__main__":
    sys.exit(main())
