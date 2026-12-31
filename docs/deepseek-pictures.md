# DeepSeek V4.1 Flash 1214 · pictures

**On request.** The picture reader missed its target for scanned pages, so it is not on by itself. In the public package `PICTURES=1` before `scripts/deepseek.sh` and its twelve cards switches it on (after version 4, which serves text only). By hand: build a [twelve-card pack](../crates/deepseek/README.md) and add the picture weights from the same checkpoint.

```sh
OUT/release/pack pictures "$MODEL" OUT/tp12 4
OUT/release/pack check OUT/tp12/pictures.hpk 4
OUT/release/honeypot check OUT/tp12 --chats 8 --longest 524288 --room 33552334848
```

When started directly with `honeypot serve`, the engine reads the extra 0.97 GB file at startup. Without it the server refuses picture requests. The memory plan for eight chats of 524,288 tokens on twelve cards adds 1.23 GB per card on the first board and less than 26 kB per card elsewhere.

Send PNG, JPEG, GIF or WebP inside the [HTTP request](http.md), in a user's turn or a tool result. Use a data URL for OpenAI Chat and a base64 image block for Anthropic Messages. The entire request including base64 must fit in 32 MiB.

## Results

**Measured December 30, 2026** in one run on twelve 32 GB V100-SXM2 cards, eight at 185 W and four at 200 W. DeepSeek answered **42 of 45** questions correctly with thinking off. The first visible text arrived in 165 to 565 ms, with a median of 330 ms. All nine follow-ups were correct.

| Kind | Right | Required before the run |
|---|---:|---:|
| Photos | 8 of 8 | 8 |
| Large text | 8 of 8 | 8 |
| Scanned pages | **4 of 6** | **5** |
| Tables and forms | 5 of 5 | 4 |
| Charts | 5 of 6 | 5 |
| Screenshots | 4 of 4 | 4 |
| Small print | 4 of 4 | 2 |
| Several pictures | 4 of 4 | 3 |

The reader misread a signature, misquoted a headline and counted eight dots instead of seven. Given the same preceding tokens, the reference model agreed with every token in the two other wrong answers. On the signature it preferred *Serrell* to *Ferrell* by 0.35 at the first difference. Rounding the reference model's text weights as the pack does changed its choice to *Ferrell*. All 35 tokens then matched.

On five longer answers of each kind, the reference model agreed with 721 of 744 tokens about pictures (96.91%) and 817 of 838 about text (97.49%). The difference fell within two standard errors. Deliberately choosing experts for picture rows as if they were text cut agreement to 711 of 744 (95.56%), outside that limit. This test measures agreement with the model. The scan target still stands.

**Text, by turns.** One program served the same pack without, with, with and without `pictures.hpk`, with room for eight chats of 524,288 tokens, and every length was measured once in each start. Reading 8K, 64K and 128K and writing behind 1K and 64K, code and prose, gave 20 comparisons between -0.4 and +0.8 %. A read of 128K beside three writers took 16.5 s in most laps and 16.95 s in some, in 3 of 8 without pictures and 1 of 8 with them. Twenty text questions, each asked twice with `pictures.hpk` in place, gave the same words as the version before pictures, 14,528 tokens in all.

| | |
|---|---|
| First token for a picture and its question, 206, 461, 701 and 1,011 rows together | 0.17, 0.24, 0.34 and 0.48 to 0.53 s |
| First token of a further question about it | 0.10 to 0.12 s |
| Longest pause of a chat that writes meanwhile, the middle of five | 308 ms beside a picture (998 rows with its question), 285 ms beside a text cut to about that length, whose exact count was not kept |
| Eight chats for eight minutes | 1,932 of 2,019 answers were correct. Every picture answer had the same grade as when asked alone. All state capitals matched the answer key. The test did not compare wording. Another 274 callers left early. None was refused. |
| Memory of a card on the first board | 32,276 MiB with pictures, 31,106 without |

Not tested: a twenty-minute memory check, picture questions on four and eight cards, and how many of the 45 questions the reference model itself gets right.

**Limit.** A server has 524,288 picture numbers and reuses a number once no open chat, cached page, saved start or prepared file refers to it. It refuses a new picture only when all 524,288 are in use at the same time.

## What the model sees

- **Cells of 42 by 42 pixels.** Each cell takes one prompt row. Add one row per line of cells and two for the start and end. A 100 by 100 picture takes 184 rows. An 882 by 336 picture takes 178.
- **Size.** The engine enlarges small pictures toward the area of a 544 by 544 square, preserving their shape. It shrinks large ones to fit at most 1,024 rows. For small print try sending the upper and lower halves separately.
- **Upright and on white.** The engine applies EXIF rotation and puts white behind transparent parts. The maker's reader ignores EXIF orientation and drops the alpha channel. These inputs can give different pixels.
- **Several pictures** in one turn stand in the order in which they were sent.

## How it works

1. **The door** [decodes and cuts the picture](../crates/images/src/deepseek.rs). A chat sends its files again with every turn. The door keeps up to 512 MiB of prepared pixels keyed by file digest.
2. **The tower** ([tower.rs](../crates/deepseek/src/tower.rs), [kernels](../kernels/vision)) splits the patches across four cards on the first board. In each of 32 blocks every patch of 14 by 14 pixels looks at all the others. Nine patches then become one row of the text's width. The engine can run other chats between groups of blocks.
3. **The gallery** holds 16,384 picture rows on the first board. A follow-up can reuse a shared prefix. The engine rereads the last full block of 16 tokens and any partial block. Older pictures can leave the gallery.
4. **In the text model** picture rows use a separate bias to choose experts. The word group tables skip them and stop looking back at a picture boundary ([sight.rs](../crates/deepseek/src/sight.rs)). The special ID 129264 is reserved for image input.

## Tests

Set `MODEL` to the full checkpoint including `inference/examples/images`. Use new directories for `PUBLIC` and `ASKED`. The tests use Python 3.10 or later, Pillow, DejaVu and Liberation fonts, `pdftoppm` and `google-chrome`. The fetch step needs internet access. Run these commands from the repository root with the experimental server listening on port 8000.

```sh
tests=crates/deepseek/tests
python3 "$tests/pictures_fetch.py" "$MODEL" "$PUBLIC"
python3 "$tests/pictures.py" "$PUBLIC" "$ASKED"
python3 "$tests/ask_pictures.py" http://127.0.0.1:8000 "$ASKED" OUT/asked answers doors again pause
```

The scan grade makes the command exit with a failure on the measured answers. This version saves full replies in `OUT/asked/answers.jsonl` and `OUT/asked/doors.jsonl`. The original test kept only excerpts for the 16 API combinations.

For a negative control, replace `answers doors again pause` with `spoiled="$MODEL/inference"` to exchange adjacent lines of cells. This step also needs the maker's image processor, NumPy and PyTorch. A failure on this control alone cannot establish accuracy.
