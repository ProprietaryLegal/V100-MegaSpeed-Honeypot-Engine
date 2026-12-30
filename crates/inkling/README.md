<!-- SPDX-License-Identifier: Apache-2.0 -->
# Inkling 2 Small

Use the [NVFP4 checkpoint at b3ad9ef](https://huggingface.co/btbtyler09/Inkling-2-Small-NVFP4/tree/b3ad9efcc3821a212aa3a87ee33fc96aa94465bf)
including `mtp.safetensors` for `HF`. Set `CALIBRATED` to the
[`pack-89` directory of V-12](https://huggingface.co/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-12-Inkling-2-Small-NVFP4-12x32GB-PP3xTP4/tree/main/pack-89).
Calibration needs
`L00r0.dense` through `L47r3.dense` and `rank.r0` through `rank.r3`.
All links must resolve. Leave the published index unchanged. Its declared
total includes 4,032 extra bytes. Only that exact index and the measured
tensor byte count qualify for the correction.

From the engine root, choose a new output directory on a volume that
supports direct I/O. Allow 350 GB for the twelve ranks.

```bash
./build.sh "$TARGET" build --release -p pack --bin pack
"$TARGET/release/pack" build "$HF" "$NEW_DIR" 12 8 --inkling "$CALIBRATED"
```

To build **and** compare with V-12 in one pass, use the following command
in place of the second line. It checks every field against the public
hashes, the repeated embedding tables, the three tokenizer files and each
HPK block checksum. `BASE` names the V-12 `pack` directory.

```bash
python3 -B crates/pack/tests/inkling.py "$TARGET/release/pack" "$HF" "$NEW_DIR" 8 \
    "$BASE" "$CALIBRATED" "$INKLING_PUBLIC/config/weights.sha256"
```

## Smaller checks

Use the V-12 Python environment with `INK`, `GOLDEN`, `HF`, `PACKS` and
`INKLING_PUBLIC` set to the working directory, golden data, checkpoint,
base pack and public checkout respectively. These checks run without CUDA.

```bash
export INKLING_PYTHON="$(command -v python3)" INKLING_CHECKPOINT="$HF"
export INKLING_BASE="$PACKS" INKLING_CALIBRATED="$CALIBRATED"
export INKLING_SCRATCH="$TARGET" INKLING_PREPARED="$TARGET/prepared"
export INKLING_TABLES="$NEW_DIR"
mkdir -p "$INKLING_PREPARED"
./build.sh "$TARGET" test -p pack --lib inkling:: -- --include-ignored --nocapture
"$INKLING_PYTHON" -B crates/pack/tests/inkling_inverse.py
./build.sh "$TARGET" test -p inkling -- --include-ignored --nocapture
```

Each HPK stores four consecutive expert fields in V-12 file order.
`pack::inkling::Expert::prepare` interleaves codes and scales for one
expert at a time. `Stage::writing` records the joined halves, with an
independent wide projection at layer 17. `Chunk::pieces` gives prompt
graphs and copy dependencies, including both host slots. These plans
describe the work to submit. They do not start a server.

At startup, call `Tables::place` after reserving the rank's image. Add
the result of `Tables::bind` to the plan's fixed bytes, then run
`Tables::load` once. Each of the first eight cards also reads five small
arrays from the corresponding rank four places later. This lets the
preceding stage compute the next stage's inputs and scores. The last four
cards already have their head's query and gain. The table test accepts a
complete twelve-rank pack and compares the shared fields to V-12.

## Writing checks

Use the matching `kernels/build.sh` libraries and an assigned device. In
`CAPTURES` put the V-12 rank-zero dense files and golden-near chat
`Lxx.w00038.safetensors` for layers 00, 16, 17, 32, 33 and 47, plus
`head.r0`. Omitting the library argument checks the host judges alone.
Keep out-of-range counts on the host.

```bash
g++ -std=c++20 -Wall -Wextra -Werror -fsyntax-only kernels/test/ink_round_bounds.cpp
python3 -B kernels/multiply/ink_test.py "$CAPTURES" "$LIBRARY_DIR"
python3 -B kernels/attention/ink_attend_test.py "$CAPTURES" "$LIBRARY_DIR"
python3 -B kernels/links/ink_exit_test.py "$CAPTURES" "$LIBRARY_DIR"
```

The sixteen-word round header keeps the live count in word 3. Use
`Round::plain` to put zero to eight words in an independent round.
For an invalid slot, count or context range the attention and exit calls
set status to `0xa77e0400` and `0x5e770400` respectively. Stop the round
on any nonzero status.
