# How the engine is built

## One engine runs all models

One program, `honeypot`, serves every model we have a pack for, on one card or on twelve. A model is a **pack** (one file per card whose header names its family, its sizes and its layouts) and a **family** (the code that knows this kind of model). `honeypot serve <pack>` reads the head and picks the family; nobody chooses an engine, a launcher or a build. Everything else is there once and serves all: web door, desk, saved chats, card layer, multiplies, norms, attention, links between cards.

What a new model costs: a family (which layers, in which order, from which doors), its chat form, a layout for the packer, and only those kernels that nothing existing covers. If something is needed that a second model could use too, it goes to the common parts, not into the family.

```text
crates/model     what a family must say (trait Family) and what one card does of it (trait Part): plain data and pure functions
crates/layers    the common parts of a round, over the doors: a matrix in any of our formats, norms, attention with its memory,
                 experts, state layers, head, drafts, links between cards
crates/muse ...  a family: puts them together
kernels/<kind>   the card programs by what they do, not by model: multiply, attention, norm, head, draw, experts, state, draft, links, vision
```

## One program

```text
clients --HTTP--> web door --Question (words)--> desk --Order--> cards (one thread each) --Done--> desk --News--> web door --text--> clients
                  one thread a connection        one thread      a model's runner, its kernels            watch: a clock on every wait
```

One process. No Python, no PyTorch, no outside crates. The driver, our kernel libraries and NVIDIA's cuBLASLt are opened at run time.

| Crate | Does | Knows nothing of |
|---|---|---|
| `units` | numbers with types of their own | everything |
| `json` | JSON, strict | everything |
| `talk` | what door and engine say to each other: `Question`, `News`, trait `Engine` | text, cards |
| `text` | tokenizer, chat forms, words to text while they come, stop texts, thinking and tool calls | HTTP, cards |
| `web` | HTTP, the OpenAI and the Anthropic form, streams | words of a model, cards |
| `desk` | who does what next; slots, pages, what is kept. Pure: events in, orders out | clocks, cards, models' names |
| `desk::pages::store` | saved chats in main memory and on disk | who asks |
| `pack` | a checkpoint becomes one file a card, laid out for the kernels; reading that file | cards |
| `card` | the driver: memory, queues, recorded rounds, faults | models |
| `runner` | the only one that works a card: loads the pack, records rounds, carries out orders one behind the other. One thread a card | which model it is |
| `paper` | one card on the processor, slowly: the doors that Muse needs for text without a drafter, again in plain Rust, for tests and for whoever has no V100 | which model it is |
| `engine` | door, desk and runners put together; the desk's thread | HTTP, models |
| `grammar` | structured output: which words may come next | who asks |
| `images` | PNG, JPEG, WebP and GIF become the squares a model sees | cards |
| `doors` | the C doors of the kernel libraries, checked | what the kernels compute |
| `model` | what every family must say and do | any one family |
| `layers` | the common parts of a round | which model it is |
| `muse`, `nano`, `qwen4`, `deepseek` | a family: memory plan, the launches of a round | HTTP, text |
| `watch` | health, deadlines, the end after a fault | what the work is |
| `honeypot` | the program: `serve`, `words`, `check`, `time` (`crates/pack` brings the packer) | - |

Muse uses NVIDIA cuBLASLt from CUDA 12.8 for selected prompt products on one card. The loader needs `libcublasLt.so.12` in `$CUDA/lib64` or beside the kernel libraries.

`kernels/<kind>/` holds card programs (CUDA C++) and their `doors.def`; `kernels/build.sh` makes one library a kind. A kernel cut to one model's sizes stands with its kind and says its limits in `doors.def`. `tools/` holds the reference checks and benchmarks.

## The seams

Changes to these interfaces must agree on both sides.

1. **Door and engine:** `crates/talk`. A question is words, never text. News that stop without `End` mean a fault.
2. **Desk and cards:** `desk::Order`. An order says everything a card needs; the cards decide nothing. All cards of a model get the same orders in the same sequence.
3. **Families and kernels:** `kernels/<kind>/doors.def`. `crates/doors` makes the C header and the Rust half from it, so the two cannot differ; the library carries the fingerprint of its `doors.def`, and one that does not fit is refused at the start.
4. **Packer and loader:** the head of a pack file, `crates/pack`.

### `doors.def`

```text
kind norm

door rms "RMS norm of whole rows; the sum in FP32, one rounding"
  rows    i32 1..=4096
  width   i32
  eps     f32
  input   in    half [rows][width]
  weight  in    half [width]
  output  out   half [rows][width]
```

- A field is a number or memory; behind `#` stands what it means.
  Numbers: `i32 u32 u64 f32 bool`, several of them as `f32 x4`, the kernel's limits as `1..=4096`.
  Memory: `in` (read), `out` (written, all of it), `inout`, `work` (work space, its content means nothing), with `maybe` in front if it may be missing; the element (`u4 u8 u16 half u32 i32 f32 u64 f64`); the size in brackets, made of whole numbers and fields with `+ - * /`, `up(a, b)` (rounded up to a multiple), `max`, `min`; `@256` where it must lie at more than a multiple of 16.
- After a change: `./build.sh OUT run -p doors --bin doors-make -- $PWD`. The made files are committed; a test sees when they are old.
- C side: `int32_t norm_rms(const norm_rms_t* d, void* queue)`; 0 is good. Anything else is a fault, and `norm_why()` says why. `queue` is the driver's `CUstream`, which is a `cudaStream_t`.
- Rust side: a struct a door, plain data: numbers and `doors::Spot`s (whose block, where in it, how many bytes). A round is a list of such launches that a test looks at without a card: does every size fit, is anything read that was never written. At the launch spots become addresses of this card's own memory, after one more check.
- A door puts work into the queue and returns. It never waits, never allocates, never reads a switch from the environment, keeps nothing between two calls. What must be prepared once a card is done by `norm_open(void* queue)`.
- One door, one way. A door that cannot do what the numbers ask refuses. It never falls back to another kernel; which door is called for how many rows is decided in the runner, where everybody can read it.

## A round

What a card does for an order is worked out without the card and can be looked at before it runs.

1. **The desk** sends `Order`: whose rows, from which place, which pages of the two pools are new, what is copied first, how words are drawn. It goes to the runner as an `Errand` with its number and its time limit.
2. **`Part::letter`** turns it into a letter (bytes for the card) and a **shape**. A shape is everything the list of steps depends on; two orders of one shape have the same steps. `Part::steps(shape)` is that list, launches of doors and copies, and `audit` says whether anything in it is read that nobody has written.
3. **The runner** sends the letter, runs the steps, gets the answer. The letter's pieces, up to 160 of them, are brought by one small launch of the card (`kernels/round/letter.h`), and so is the answer: 24 pieces of 512 bytes hold a round up by 16 microseconds as copies and by 4 this way, 100 pieces by 66 and 15 (MEASURED on a V100 at 185 W, 2026-12-29). Shapes named by `Part::recorded` are recorded at the start, with launches that follow each other joined to one program where `kernels/round` knows how (a walk). Those that `Part::comes_again` names (rounds of several chats) are joined the first time they come, and the lists of their walks travel with the letter. They are recorded when they come the third time, or later the fewer steps they have: a recording takes the host a millisecond, now and then twenty, and saves five microseconds a step. Everything else is launched step by step. MEASURED on four V100s, 2026-12-29: recorded, a round of two to sixteen chats takes 1 to 7 % less than launched.
4. **`Part::said`** makes words of the answer and checks which drafts were right.

While the cards work the host sleeps. A card's thread looks for the end of a round from 0.15 ms before it (of a long pass from a hundredth before), and then the desk's thread is told that an answer is near. A processor that has rested has forgotten the desk's code and tables, so in that time the desk's thread takes a second desk, with chats nobody asked for, through one round (`crates/desk/src/rehearsal.rs`). The real one is then planned in a third to two thirds of the time. Of a pass whose length nobody knows yet the card's thread looks for the end all the time, and tells nobody.

Where other programs keep every processor busy a thread that wakes waits for its turn, up to 3 ms each time (MEASURED, Linux 6.8), and in every round the desk waits for the last of the cards' threads and they for the desk. So each of these threads looks how late it woke (`card::Turn`). If that is often more than a millisecond it goes before all usual threads for a minute, with the system's leave (README, "On a busy machine"), but not while it looks for something that may take long. Without leave the server works, and the log says once an hour that its threads often wake late.

A card keeps nothing of a chat but rows in pages. Everything else comes with the letter, every time.

**What the cards still hold of a chat changes how long an answer takes, never what its rows may see.** So a chat goes on from row n only if its common pages up to n and all pages of the window behind n are there; otherwise it is read again from where that holds. Half a window filled up afterwards is not the same thing: the rows would have seen less than they should.

Muse as the example (`crates/muse/src/round.rs`). `Alone`: a group of 1 to 8 rows, a word and its drafts, or the end of a prompt. `Groups`: up to 64 rows, up to 8 of each chat, or a prompt of up to 64 rows cut into groups. `Pass`: up to 8,192 rows of prompts (as many on four cards if nobody says otherwise, 4,096 on one or two), each chat with its own look at its own pages. Behind the last layer's keys and values only rows that ask for a word go on. A word is drawn by seed and by its place in the chat, so it does not matter who stands beside it, how many cards there are, or which drafts were tried.

## The store of experts

On four and eight cards DeepSeek's 15,360 routed experts stay in host memory (allocated through `cuMemCreate` so only the cards that read a quarter pay card page-table memory, and split across a dual-memory host's two halves beside the worker cores). Each four-card board holds roughly a third of its layers' quarters in one shared pool of whole-quarter places (`crates/deepseek/src/places.rs`), numbered alike on all four cards. Word tables stay in host memory, and weights that no round touches stay off the cards (`model::Away`).

- **Who keeps the account when (`crates/deepseek/src/keeper.rs`).** One account serves a board's four cards. While rounds are written the host keeps it: it learns from every row's chosen experts — including unaccepted guesses — before the round finishes, forgets row by row (`keeper/rule.rs`), and copies favoured experts beside the rounds on a separate queue (`runner::carrier`, `Part::carry`). An order reads only the directory written into its letter (just the changed entries when at most 120 moved, fetched by one small launch), so no round waits for a copy, and a vacated place rests until the last order that could read it finishes on all four cards. Experts still absent from the cards are computed on the processor while the cards compute those they hold; copies stand back briefly when a processor answer is near (`Link`). While a prompt is read the cards keep the account themselves (`Account::Cards`), since every missing expert passes through anyway; behind each part card 0 sends back the directory and history, and the host takes the account again once all parts of the prompt are through.
- **Lent places (`Memory::loans`, `Pool`).** Scratch arrays touched only during prompts are lent to experts between prompts and numbered in line with the pool's own places. A prompt's letter shuts the lent places it touches and orders the prompt and bank queues behind in-flight carrier copies on the card (`runner::bank`, `Part::clears`) before the prompt begins. Short prompts (up to 64 or 767 rows) touch only front rows of those arrays (`Share::works_in`), so most lent experts stay; if a longer prompt arrives while the cards hold the account, the letter tells the cards to drop lent places (`Pool::forget`). Lent places reopen only after all prompts, any parked group hand-off or paired key return between boards, and any layer-0 group head start have finished on all four cards.
- **Room for keys (`Keys`, `Beyond`).** Each chat's compressed KV-key buffers span its full length up front and fill only as the chat grows. Whole quarter-sized spans beyond a chat's current word count serve as expert places until the chat reaches that position, when those places are permanently shut and reclaimed.
- **The bank (`places/bank.rs`, `runner/bank.rs`, `runner/beside.rs`).** Grouped prompts take up to eight pieces of 4,092 rows through layers 0–19 together so each missing expert comes once for all pieces. The bank's pool lies inside lent places, sized so each grouped layer keeps at least `384 − width` experts in its own places and everything it misses fits in the bank; two alternating tables and ten arrival lists per layer overlap the next layer's routing with the current layer's products. Missing quarters arrive through the copy engine beside attention and products (`Beside`), ordered on the card against carrier copies (`runner::bank`), and bank tags are cleared only when an order shuts places overlapping the bank pool.
- **Paired loans between two boards (`keeper/stock.rs`, `sweep/partner.rs`, `runner/rails/refill.rs`).** When an eight-card server reads one long prompt alone (at least 60,000 new words), board P lends the own places currently held by its layers 29–39 to board X's layers 9–19 and keeps them in a distinct `Loaned` state (`Place::Loaned`, `Stand::Loaned`) in the same table of places — never free, never a copy target, never a source, and never up for exchange. Before the loan opens, any carrier copies in flight drain on the card (`Part::clears`), unstarted planned moves are dropped, and `Place::Coming` places are never lent; no round or ordinary prompt may run on board P while the loan is open. Behind each borrowed layer's last product, P refills the owner's experts from its live directory on a separate return queue (`experts_refill`), the closing order joins that queue on the main queue before any later work runs, and every returned place rests until all four cards have ended the closing order so no carrier copy can overtake a late return queue and the directory matches what truly lies in each place.

## Timing a team

After every card is warm, Muse, Qwen4 and Nano run the same list of writes on every rank, each row with a word of its own: a model with experts asks for the same few for the same word, and such a round is far too cheap. The weights must be there: MEASURED for Muse, which has no experts, on a V100 at 185 W, 64 rows took 15 per cent less time while zeros lay in their place, one row 1 per cent, since a card draws less power for zeros and keeps a higher clock. They use 1,000 words of pages per chat, less if the plan holds less. The runner records reusable shapes and goes through the list twice, so a slow moment spoils one lap of a few rounds and not both laps of one. The next round is in line before one ends, and the card looks at its own clock between them, so what the host does is in no time. The team takes the shorter lap on rank zero and waits for every card. A late card stops startup. One card gets eight seconds, two get five and four get three. A model that carries a state gets half a second more for each further chat, since the rounds stand behind text that it has read.

The [team's table](../crates/engine/src/times.rs) gives one time for each chat count and total row count. A dip is levelled. Interpolation stays inside each eight-row step. Muse and Nano [choose the number of guesses](drafts.md) before the desk opens. Staged boards and DeepSeek keep their fixed plans. Each team prints its elapsed time, the cost of one row per chat for one chat and a full house, and the number of guesses for each number of chats.

## Rules of the machine

These rules prevent incorrect output and deadlocks observed during testing.

1. Everything is taken at the start: memory, queues, recorded rounds, pinned memory. While it serves nothing is allocated, freed or registered. One thing is recorded: a round of several chats that has come often enough (`Graphs::learn`), right behind the launch of that very round. The driver may wait there until the card has done what is in its queue. That ends, because every card has by then put in line all that the others wait for; nothing in a queue may wait for something this host thread does later. These recordings live on what the family leaves free (`FREE`; 1.8 MiB for each, MEASURED): one is made only while 96 MiB stay free, at most 128 are kept, and one that nobody asked for in 2,048 orders gives way to a new one. When the room for the lists of their walks is full, all of them give way. Before that limit a server with sixteen changing chats ran out of card memory after four minutes.
2. Every kernel is brought to its card at the start. The first launch of a kernel lets the card run dry, which beside a queue that waits never ends. A card that stands alone runs one step for each kernel; cards that keep step with each other run whole rounds.
3. A card gets eight hardware channels (`CUDA_DEVICE_MAX_CONNECTIONS=8`, set by `card::prepare`) and never more queues than that: two queues on one channel block each other. An engine has six queues a card at most; a test that plays many cards on one asks for up to 32 by hand. MEASURED on a V100, 2026-12-29: with eight channels none of sixteen queues held up another, with four some of eight did. The driver takes 0.17 s to open a card with eight and 0.58 s with 32, and it opens one card after the other.
4. One split of the on-chip memory for all kernels.
5. What the host reads back carries the number of its round. A flag is written after what it speaks of.
6. A kernel that uses scratch memory of its own on the card runs in one queue a card. Two at once overwrite each other.
7. The sums of a round are taken in one order, however many rows it has: a row's result never depends on its neighbours. Where this ends stands in the next section.
8. In a twelve-card test, copies larger than 64 KiB arrived damaged in one direction between boards. The engine splits them into 64 KiB commands.
9. Health is a round that was completed a moment ago, not a process that lives. When idle, the probe stays on each board and does not cross links between boards: a dead link between boards is caught by the next real order, which ends the server and names it without answering anything wrong. The first fault ends everything; the program goes out with its reason and is started again from outside.

## The same to the last digit, and where not

MEASURED on V100s, 2026-12-28, Muse, 63 public questions at the best word.

- **The same bits:** a word and its chain of guesses in a round (up to 64 rows), alone or beside other chats; a copied passage of up to 16 rows; a chat restored from the computer's memory.
- **Other last digits** can come from a *tree* of guesses. Its side branches lie between the chat's rows, so later rows take their keys from other places in a tile and the sum runs in another order. The [solo greedy prefix](drafts.md) has a stable score for this reason. `--chain` avoids branches.
- **Other last digits:** pieces of a prompt from 81 rows on, which take the wide multiplies. The same prompt cut otherwise (part of it still on the card, company in the pass) is summed in another order.
- **Other last digits:** four cards against one, though every message between them arrives exactly. The logarithms of the scores differ by 0.16 at most, mostly by less than 0.02.

Words change only where two of them score alike to within these digits. Four clients at once got the words of one client in 61 of 63 answers; in both others the two words lay 0.008 apart.

## How it is written

- **Fail at once.** No retries, no second way, no longer time limit. A fault names card, place and reason (`card::Fault`).
- **What cannot be must not be writable.** A type for every number, sum types for states, no field that counts only sometimes. What comes from outside is read once, at the edge, into a type that carries every promise.
- **The core is pure,** input and output are thin. The desk, the memory plan of a card and the launch list of a round are functions that a test calls without a card.
- **States by name.** Every state and every way out of it is listed, faults too. Each thing has one owner.
- **Short and plain.** Names from daily English, whole sentences in comments, no history in comments. A comment says why, or what was MEASURED (hardware, date), never what the next line does. No switch that nobody uses.
- A file begins with `// SPDX-License-Identifier: Apache-2.0`.
- **Tests:** the expected value comes from outside the code: arithmetic, a specification, the published reference, recorded reference answers. A test fails first on something spoiled on purpose. "Could not look" is not "nothing found".
- `unsafe` only in `card`, `doors` and where memory of the host is shared with a card, each with its reason.

## Whose lines

PLI Labs designed the engine and its interfaces. We adapted parts of 1CatRT to our types, JSON parser and error handling.

We take source text of 1CatRT only from `651a55f5cd`, its last revision under Apache-2.0 (20 December 2026), or an earlier one named in [CREDITS.md](../CREDITS.md). Each adapted file retains the copyright notice, identifies its source and describes the changes. Record the adaptation in [CREDITS.md](../CREDITS.md) in the same commit. Later revisions may inform ideas and measurements only. No text comes from them.

## Building and testing

See [Testing](testing.md) for CPU checks, optional packs and CUDA builds.
