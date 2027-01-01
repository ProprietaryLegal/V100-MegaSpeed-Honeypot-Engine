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

**Bases.** A quant can be rounded so that the scales of a matrix need not be read: its codes and one byte a row, the row's base, tell them. Take four neighbouring groups of a row, from a multiple of four on. In a panel their codes are eight little-endian words of 32 bits, w0 to w7, two a group. Then

```text
m = w0*0x9e3779b1 + w1*0x85ebca77 + w2*0xc2b2ae3d + w3*0x27d4eb2f
  + w4*0x165667b1 + w5*0xd6e8feb9 + w6*0xa0761d65 + w7*0xe7037ed1    modulo 2^32

scale of group g of the four = base + (m >> (28 - 4*g)) % 16
```

A group of sixteen codes of 0 may have any scale. A base is at least 0x08 and at most 0x6f, so what it tells is always a lawful scale. Such a quant is an ordinary NVFP4 file: `X.weight_scale` stands in it, and whoever does not know the bases reads that and gets the same numbers.

`pack build` looks at every matrix of Muse. Where all matrices of a fused group keep this promise in every row, and the card's columns begin and end at multiples of 64, the group's planes are followed by one entry of the layout `qpn2_bases`, named after its first matrix: `X.weight_bases`, shape [n], one byte for each of the n rows of all its matrices together, panel after panel in the order of the code planes, by lane. Rows of codes of 0 have 0x08. Where one row breaks the promise there is no such entry, and nothing else differs. `pack check` proves the promise from the packed bytes. The programs for rounds of up to sixteen rows (`round/planes.cuh`, `multiply/crew.cuh`), and the latter also for 17 to 24, read the bases in place of the scales, 8 bytes a group where it was 9; all others read the scales. The weights as Meta published them do not keep the promise, so a pack of them has no bases.

## Twelve-bit weights

`fp12` holds a BF16 matrix in three quarters of FP16's bytes. Muse's packer takes each layer projection and the vocabulary head from its own checkpoint type. U8 with the two scales gives QPN2. BF16 gives fp12. Q, attention gate, K and V must agree, as must MLP gate and up. A BF16 word table goes into the pack as FP16.

An fp12 entry has shape [N,K], 3NK/2 bytes and two unsigned fields. The exponent `by` belongs to the whole source matrix, so every rank sees the same scale. The number of `parts` belongs to the rank's width. Muse uses 16 except for widths 9984 and 4992, which need 12 for whole units of 32. The packer rounds directly from BF16 to avoid rounding twice at the bottom of the range. It refuses values outside finite FP16.

After `pack build CHECKPOINT PACK CARDS THREADS DRAFTER --pictures`, the pack example `check_muse ORIGINAL CHECKPOINT PACK` compares every fp12 weight on every rank to the original. Its `--spoil` option flips one bit in memory after checking the block checksum.

**One weight.** `by` is the smallest integer from 0 on for which every |w| is below 2^(by-2). The code is the FP16 number h = 2^(3-by) w, rounded to one whose last three bits are zero, ties to even. Its second highest bit is then zero too. The other twelve bits are kept: the sign, four of the exponent, seven behind the point. A sum over h is 2^(3-by) times too large.

A BF16 weight of at least 2^(by-17) comes back exactly. A smaller one comes back as the nearest multiple of 2^(by-24). A matrix for which that does not hold was no BF16 matrix and stays FP16.

MEASURED on all 4.5 GB of Qwen4-35B-A3B's matrices outside its experts, one `by` a matrix: 99.82 to 99.95 % of a kind's weights come back exactly. The error of the others is at least 126 dB below the weights, 113 in the worst single matrix; as FP16, which the packs hold, 99.98 % do.

**Eight weights** whose inputs follow each other fill three little-endian 32-bit words. Let A = h0 + 65536 h1, B = h2 + 65536 h3, C = h4 + 65536 h5 and D = h6 + 65536 h7. `rol` turns a word to the left.

```text
word 0 = (A & a7e0a7e0) | rol(B & 1f581f58, 8)
word 1 = (C & a7e0a7e0) | rol(D & 1f581f58, 8)
word 2 = (A & 18181818) | (B & a0a0a0a0) | rol(C & 18181818, 30) | rol(D & a0a0a0a0, 1)
```

For 1, -2, 0.5, 0.75, -0.125, 3, 2^-10, -1.5 the exponent `by` is 4, h is `3800 BC00 3400 3600 AC00 3E00 1000 BA00` in hex and the words are `A4142016 2610A41A 7E003A01`.

**The order.** N outputs of K inputs: N is a multiple of 8, `parts` of 4, and S = K / parts of 32. Word j of the three that hold input k of output n begins at byte `at`. All divisions are of integers.

```text
strip = n / 8          part  = k / S          inside = k % S
phase = part / 4       unit  = inside / 32    w      = 3*(inside % 32 / 8) + j
lane  = n % 4 + 4*(part % 4) + 16*(n % 8 / 4)
at    = 16*(32*(3*(S/32*(parts/4*strip + phase) + unit) + w/4) + lane) + 4*(w % 4)
```

So a unit is 1,536 bytes: three loads of 16 bytes for each of a warp's 32 threads, and each thread gets the 32 inputs of its output and its part that a tensor step takes from it. A strip of eight outputs lies in one piece of 12K bytes. `parts` belongs to the order in which the products are added up and so to a sum's last bits. Nano has 16 for 3072, 1024 and 6144 inputs, 8 for 768 and 12 for 384.

## Muse 8-bit MLP strips

MLP projections of a checkpoint may have eight bits. Gate and up have them both or neither. The checkpoint uses symmetric compressed-tensors W8A16 groups of 128 consecutive inputs. For [N,K], `weight_packed` is I32 [N,K/4] with four bytes in input order, low byte first. `weight_scale` is BF16 [N,K/128] and `weight_shape` is I64 [2] with N and K. Round each group's maximum absolute weight divided by 127 up to BF16. Round weights divided by that scale to nearest even and add 128. A zero group has zero scale and bytes of 128.

The pack layout `qpn8_strips` spans 65NK/64 bytes. Each strip of eight outputs has 8K code bytes followed by K/16 FP16 scales in units of 128 times the checkpoint scale. Each 128 inputs take 64 vectors of 16 code bytes. Four groups of eight lanes each read 32 inputs from each output, in the same order as the fp12 dot product. The first 16 bytes per lane precede the second 16. The eight scales for those inputs are in output order. Each code opens to FP16 as (code / 128 − 1) times the stored scale. Both the short product and the transpose for Lt read this order.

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

## DeepSeek packed expert scales

When DeepSeek's routed experts reside in host memory and card pool places on four or eight cards, each quarter keeps its pack code planes (`1,152 × 2,560` bytes for gate and up, `5,120 × 288` for down) and packs its E8M0 byte scales (`b` for `2^(b − 127)`, one per 32 weights) **twenty to a little-endian 64-bit word** (`crates/pack/src/deepseek/words.rs`, `STRETCH = 20`).

**MEASURED** across all routed experts of DeepSeek-V4.1-Flash-1214: within every stretch of twenty scales along a column, the largest lies at most six steps above the smallest.

| Bits | Contents |
|---|---|
| `0..=3` | `least − 112`, where `least` (`113..=127`) is the minimum scale byte in the stretch (its FP16 exponent) |
| `4 + 3j ..= 6 + 3j` (`j = 0..20`) | `scale[j] − least` (`0..=7`, with `scale[j] ≤ 128`, since FP16 holds no exponent above 128) |

Gate and up have 160 scales per column in eight stretches of twenty (`73,728` bytes); down has 18 scales per column in one stretch of eighteen (`40,960` bytes, upper two 3-bit slots zero). Physical order is `[tile][stretch][lane]` across 32 lanes. A quarter's four planes take `[2,949,120, 73,728, 1,474,560, 40,960]` = `4,538,368` bytes instead of `4,700,160` bytes with byte scales (**3.4 % smaller**). The loader rejects any stretch with `least` outside `113..=127`, span above 7, or any scale above 128. The cards read this form in `kernels/experts/placed.cuh` and the processor in `crates/deepseek/src/processor/simd.rs`.

## Muse Glimmer 1.5

The common sizes are hidden width 6656, MLP width 19968 and head width 128. Strip `model.language_model.` from text names. Prefix DFlash2 names with `dflash2.`. The same row and column cuts apply to panels and fp12 strips.

| Part | Rank R of T, where T is 1, 2 or 4 |
|---|---|
| Embedding | Every rank file has all rows. Pad vocabulary 202048 to 202240 with zeros. NVFP4 stays local. The FP16 table ends the file and is shared in pinned memory on two or four cards. |
| Text attention, 52 layers | Fuse Q, output gate, K, V in that order. Q and gate each take R's consecutive 32/T heads. For K and V take both heads on one card, head R on two, head floor(R/2) on four. |
| Draft attention, 5 layers | Fuse Q, K, V. Take 32/T Q heads and 8/T KV heads. |
| Both MLPs | Fuse gate then up. Take output rows R*(19968/T) through (R+1)*(19968/T) exclusive in each. |
| Attention output and MLP down | Keep all output rows. Slice each row into T equal contiguous ranges of input columns and take range R. Slice scales at the same group boundaries. |
| LM head and both draft codebooks | Pad as above, then take range R of 202240/T consecutive rows. Codebooks are FP16. Valid token IDs stop before 202048. |
| Other weights | Replicate draft `fc` in panels. Replicate norms, draft convolution weights and selector projection in FP16. |

The head carries the layer types, RoPE settings, normalization parameters, output multiplier and draft targets. Activation calibration entries named `input_scale` are unused for FP16 activations. Use `--pictures` for the [vision tower](vision.md), from the release or from the BF16 original.

## DeepSeek-V4.1-Flash eight-card EXL3 split banks (`exl3-8r-v3`)

On eight cards (PP2 x TP4, layers 0..19 on board 0 and 20..39 on board 1), each layer's 384 routed experts are partitioned into two disjoint resident spans on every rank: original 4-bit quarters (`{layer}.native`) and four-part EXL3 experts (`{layer}.exl3`). Every array inside each span starts at a 256-byte boundary.

- **Original quarters (`{layer}.native`, `crates/pack/src/deepseek/words.rs`).** `local` (`i32[384]`, `-1` if EXL3 else `0..native_count` in ascending expert order), followed by `cache` (`u8[native_count][4538368]`) where each slot holds one whole quarter in `placed.cuh` / `words.rs` order: `up_codes` (2,949,120 B), `up_scales` (`u64[36][8][32]`, 73,728 B), `down_codes` (1,474,560 B), and `down_scales` (`u64[160][32]`, 40,960 B).
- **Four-part EXL3 bank (`{layer}.exl3`, `crates/pack/src/deepseek/exl3.rs`).** Each EXL3 expert's 2,304 hidden columns are split into 18 Hadamard blocks of 128 across the four cards of its board: even experts place 5, 5, 4, 4 blocks on ranks 0..3; odd experts place 4, 4, 5, 5. Only `(gate/up, down)` bit-width pairs `2/2`, `2/3`, `3/3`, `3/4` and `4/4` are valid. A span stores six arrays in order:
  - `local`: `i32[384]`, `-1` if native else `0..held` in ascending expert order;
  - `blocks`: `i32[held]`, each `4` or `5` matching the rank rule above;
  - `bits`: `i32[2][held]`, gate/up width then down width;
  - `off`: `i64[3][held]`, `u32`-word offsets into `tr` for `[gate, up, down]`, pairwise disjoint and covering `0..tr_words` with no gaps or trailing words;
  - `scales`: `f16[3][held][5760]`, all finite; for gate and up, `suh[5120]` then `svh[blocks*128]` (zero-padded to 640); for down, `suh[blocks*128]` (zero-padded to 640) then `svh[5120]`;
  - `tr`: `u32[tr_words]`, strip-major `mul1` trellis words (`[out/32, in/16, 2, 8*bits]` `u32`, `width * blocks * 20480` words per matrix).
- **Packing and the list of native experts.** Build with `pack build CHECKPOINT NEW_DIR 8 THREADS --exl3 BANKS [NATIVE_LIST]`, where `BANKS` holds `L<00..39>-tp<0..3>.safetensors`. When `NATIVE_LIST` is omitted, every expert absent from a layer's bank stays native. When published bank files hold all 384 experts (including widths wider than `4/4` that the kernels do not take), pass `NATIVE_LIST` (`{"layers": {"0": {"ids": [4, 10, ...]}, ...}}`, as in the published eight-card build's `config/official-experts.json` naming 7,449 native experts across the 40 layers): every listed ID is dropped from `{layer}.exl3`, repacked with contiguous offsets, and written as an original 4-bit quarter in `{layer}.native`.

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
