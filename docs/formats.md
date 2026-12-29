# Honeypot weight image, version 1

One `rankR.hpk` per card. Copy the data region verbatim to a single allocation aligned to 256 bytes. Every offset in the tensor list and every offset returned by the loader is relative to that allocation. Rank zero is the first card. No card needs another card's file, with one exception: when three boards share DeepSeek's long reads, a card of the third board also loads some attention weights from the file of its partner on the first.

## File

All binary numbers are little-endian. One MiB is 1,048,576 bytes. Round up to a multiple by adding zero bytes, including at the end of the file.

| Byte | Size | Contents |
|---:|---:|---|
| 0 | 8 | ASCII `HONEYPK` and one zero byte |
| 8 | 4 | Unsigned version, 1 |
| 12 | 4 | Unsigned JSON length L in bytes |
| 16 | 4 | CRC-32C of exactly L bytes at 24 |
| 20 | 4 | Zero |
| 24 | L | UTF-8 JSON, including any trailing spaces |
| round up 24 + L to 2 MiB | `data_bytes` | Weight image |

The head, including padding, may occupy up to 64 MiB. The writer reserves ten decimal digits per block checksum, serializes the finished compact JSON and appends spaces to reach the reserved length. Zeroes fill the remaining gap to the data. The file ends exactly at the end of the image.

| Field | Meaning |
|---|---|
| `family`, `sizes` | Family name and its model dimensions and settings. Muse uses `muse_glimmer`, the complete `text_config` and an added `padded_vocab_size`. |
| `cards`, `rank` | Total count and this file's zero-based rank |
| `drafter`, `pictures` | Drafter configuration or null, and whether vision weights are present |
| `tokenizer`, `chat_form` | Files beside it that all ranks share: for Muse and Qwen4 `tokenizer.json`, `chat_template.jinja` and two configuration files, for Nano `tekken.json`, for DeepSeek the tokenizer's three, `token-map.bin` and `experts.tsv` |
| `fingerprint` | Lowercase hex source digest, common to every rank and card count |
| `tensors` | Array in increasing address order. Each weight has a unique `name`, `layout`, logical `shape`, byte `offset` and `bytes`. NVFP4 code entries also have `global_scale`. |
| `data_bytes`, `crc32c` | Image size rounded up to 2 MiB and an array of unsigned 32-bit checksums |

Place the first tensor at zero. Place each subsequent tensor at the previous end rounded up to 256 bytes. This aligns a whole 32-lane group of eight-byte code loads and the smaller vector loads. The 2 MiB outer alignment permits whole-page direct writes even for the last half-block.

Block i covers image bytes `[i * 4194304, min((i+1) * 4194304, data_bytes))`, including all padding. CRC-32C uses the reflected Castagnoli polynomial `0x82f63b78` with initial and final XOR `0xffffffff`. The check value for ASCII `123456789` is `0xe3069283`.

For the fingerprint, sort relative UTF-8 names by byte order. For Muse, include all safetensors shards, the index when present and `config.json` for the main model and the optional drafter. Prefix the latter names with `drafter/`. Also include the four text assets `tokenizer.json`, `chat_template.jinja`, `tokenizer_config.json` and `generation_config.json`. For each file append its name length as u64, name bytes, file length as u64, then the raw SHA-256 digest of each consecutive 4 MiB piece, with no padding added to the last piece. SHA-256 of that concatenation is the fingerprint.

## Layouts

`fp16` holds ordinary row-major IEEE binary16 elements. Preserve FP16 inputs. Convert BF16 once, rounding to nearest with ties to even.

NVFP4 has two entries per matrix. `X.weight` has logical shape [N,K] and NK/2 bytes. `X.weight_scale` has shape [N,K/16] and NK/16 bytes. K is a multiple of 16. The positive FP32 `global_scale` is the original `X.weight_scale_2` value. A weight is the product of the signed E2M1 code, its group's E4M3FN scale and this global scale. Do not fold it into the group scales. In a pack of Muse a group scale is not negative and not below 2^-6, the smallest normal number of its format; a scale of 0 stands only where all sixteen codes are 0. Its kernels (`multiply_split`, `multiply_plain`, `multiply_silu`, `links_sandwich`, the walks) count on that, so `pack build` and `pack check` refuse what breaks it. MEASURED on the packs for one, two and four cards: all of 6.1 billion scales are 0 or between 0x2c and 0x7e. Qwen4 has scales below 2^-6 and other kernels.

**Rows.** For `nvfp4_rows`, the low nibble at byte `r*K/2 + k/2` is column k for even k. The high nibble holds k+1. For `nvfp4_rows_scales` the byte at `r*(K/16)+g` scales columns 16g through 16g+15 of row r.

**Panels.** For `qpn2` and `qpn2_scales`, N must be a multiple of 32. Take the local split first. Compute the physical index i for logical row r and group g using integer division and zero-based indices.

```text
G    = K / 16
p    = r / 32
u    = r % 32
lane = (u % 4) + 4*(u / 8) + 16*((u / 4) % 2)
i    = (p*G + g)*32 + lane
```

Copy the original group scale to byte i of the scale plane. Write the 16 code nibbles at byte 8i of the code plane. In increasing physical nibble order, low nibble first, their original column numbers relative to 16g are

```text
0 2 4 6 1 3 5 7   8 10 12 14 9 11 13 15
```

For example, original nibbles 0 through F give bytes `20 64 31 75 A8 EC B9 FD` in hex. The first eight physical lanes take rows 0, 1, 2, 3, 8, 9, 10, 11. Each fused group stores all its code planes back to back, then all its scale planes in the same order. Each projection retains its name and global scale.

## Qwen4 panel profile

`pack build CHECKPOINT NEW_DIR CARDS THREADS [DRAFTER] --qwen-panels` sets
`sizes.qwen_panels` to 1. The source fingerprint includes a file named
`qwen_panels` containing the byte 1. This separates cached FP16 and INT8
states. Each panel below is one v1 `native` byte array. The gate, router,
shared expert, embedding and selector tables keep their row layouts.

`--qwen-dual` sets the marker and fingerprint byte to 2. It adds the
target's FP16 projection rows immediately after each corresponding QPN8
array. The input rows use the original checkpoint order including alternating
query and gate heads. The FP16 B and A rows occur once at the end of the
recurrent input. A prompt pass uses FP16 through its last row. Generation
uses the panels. Both formats use the same drafter, head and mixers.

* A `.qpn8` projection with N outputs and K inputs holds NK bytes followed
  by K/128 groups of N FP16 scales. For each row and group of 128 weights
  let s be the largest absolute value divided by 127. Store 128s as FP16.
  Multiply the weight by the FP32 reciprocal of s, round to nearest even
  and add 128. A zero group has code 128 and scale zero. The reader
  subtracts 128 and divides by 128 before applying the stored scale.
* `lm_head.qpn4` uses the rank's consecutive 248320/T rows. Use groups of
  64, divisor 7, bias 8 and store s itself. The NK/2 code bytes precede
  K/64 groups of N FP16 scales. The same rows of `lm_head.weight` in
  FP16 settle the scores. Padded IDs never win.
* In both planes there are 32 rows per tile in the lane order above.
  Within a tile, visit successive 16-byte vectors across K, then lanes
  0 through 31 for each vector. In each eight successive weights the
  physical order is 0, 2, 4, 6, 1, 3, 5, 7. The first nibble is low.
* The recurrent input stacks QKV and Z. B then A stay in FP16. The
  indexed input separates the two 256-row halves of each query head.
  Its order is Q, K, V, gate, index (4096, 512, 512, 4096, 640).
  The two output projections have K=4096. All ranks carry these panels.
  DFlash 2 keeps its rank cuts and uses one panel per dense projection,
  including feature and convolution projections.
* Mixer `.down.m8` is FP16 [32 or 33][512][8][16]. Tile 32 holds four
  injection rows and four zero rows. The final mixer omits it. Mixer
  `.up.m8` is FP16 [128][4][16][16][16] by hidden tile, stream, input
  group, output slot and input lane. Swap bits 2 and 3 of the slot to
  get the output column within the tile.

The one-card 1CW holds FP16 rows. Its CUDA loader builds the panels.
`python3 crates/pack/tests/qwen4_panels.py RANK.hpk rank0.1cw "$PWD/lib1cat_sm70.so"`
compares with those bytes and checks the remaining FP16 planes.

## Muse Glimmer 1.5

The common sizes are hidden width 6656, MLP width 19968 and head width 128. Strip `model.language_model.` from text names. Prefix DFlash2 names with `dflash2.`. All matrices below use panels except the embedding and the explicitly listed FP16 weights.

| Part | Rank R of T, where T is 1, 2 or 4 |
|---|---|
| Embedding | Every rank has all NVFP4 rows. Pad vocabulary 202048 to 202240 with zero codes and scales. |
| Text attention, 52 layers | Fuse Q, output gate, K, V in that order. Q and gate each take R's consecutive 32/T heads. For K and V take both heads on one card, head R on two, head floor(R/2) on four. |
| Draft attention, 5 layers | Fuse Q, K, V. Take 32/T Q heads and 8/T KV heads. |
| Both MLPs | Fuse gate then up. Take output rows R*(19968/T) through (R+1)*(19968/T) exclusive in each. |
| Attention output and MLP down | Keep all output rows. Slice each row into T equal contiguous ranges of input columns and take range R. Slice scales at the same group boundaries. |
| LM head and both draft codebooks | Pad as above, then take range R of 202240/T consecutive rows. Codebooks are FP16. Valid token IDs stop before 202048. |
| Other weights | Replicate draft `fc` in panels. Replicate norms, draft convolution weights and selector projection in FP16. |

The head carries the layer types, RoPE settings, normalization parameters, output multiplier and draft targets. Activation calibration entries named `input_scale` are unused for FP16 activations. Use `--pictures` for the [vision tower](vision.md).

## Using it

Place the [DFlash-2 assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant) in the `drafter` subdirectory of the [Muse checkpoint](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4). Use at most as many workers as available processors.

```sh
T="$PWD/OUT"
M="${HONEYPOT_MODEL:?set to the Muse checkpoint directory}"
./build.sh "$T" build -p pack --release --bins --examples
P=$T/release/pack
"$P" list "$M"
"$P" build "$M" "$T/new" 1 4 "$M/drafter"
"$P" head "$T/new/rank0.hpk"
"$P" check "$T/new/rank0.hpk" 4
"$T/release/examples/buffers" "$T/new/rank0.hpk"
"$T/release/examples/speed" "$T/new/rank0.hpk" 4
```

Use a fresh output directory. Omit the final drafter argument for text alone. In Rust call `pack_checkpoint(source, drafter, output, cards, workers)`. Add a family by declaring its plan in its own module and registering its configuration name in `write.rs`.

`Pack::open` checks the head and file length. Supply `Pack::with_blocks` with a reader count, mutable 4 MiB slices aligned to 4096 and a closure consuming its iterator. Each successful block gives `offset` and `bytes()`. Submit that slice at the offset and keep the block alive until the copy completes. Dropping the block makes its storage available again. Release each slot before the iterator comes back to it. The CLI uses three buffers per reader. The reads go through the system's file cache: a pack that was loaded lately comes from memory. The packer writes past it. SSE4.2 is required. A failed block terminates iteration with its rank and block index.

The independent tests live under `crates/pack/tests`. With Python 3.9 or later, NumPy, safetensors and the original checkpoint, check the tensor inventory and the packed values. `scales` wants eight processor threads and room for a second copy of the rank file.

```sh
W=crates/pack/tests/witness.py
python3 "$W" list "$P" "$M"
python3 "$W" list "$P" "$M/drafter"
python3 "$W" values "$M" "$T/new/rank0.hpk"
python3 "$W" scales "$P" "$M" "$T/new/rank0.hpk"
```
