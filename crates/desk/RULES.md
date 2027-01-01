# Desk rules

One thread supplies events and asks for orders. The desk has no clock or device. A model with `Model::batching()` uses the single-stage rules below. A pipeline keeps the [DeepSeek rules](#deepseek-on-three-stages). The two paths share chat state, slots, answers, completion and fault handling.

## One stage, one or many chats

- `arrive` puts a valid question at the back of the line. Empty prompts, zero answer limits, prompts without room for a reply and requests too big even alone are refused. `Offer` may change while the chat waits.
- Whoever finds a free slot and room comes in before the next pass that reads, in the order of the line. Looking up a long text can take as long as a round (250,000 words in 9 ms). Keep a refusal through unrelated writes. Check again when a writer finishes a page the waiting chat may share, a chat leaves, a read ends, an offer changes or the last rank finishes a copy. A family with slot state lets a chat in only together with its first rows, for the state is copied in that order. `alone` requires an empty desk of running chats and bars company. `every_row` starts at zero. A new start clears both old page tables. A family with slot state must also approve reuse through `pick_up`. Otherwise a matching prefix suffices. A better store offer restores rows before the first read. The store owns those transfers.
- A reader advances through positive chunks and becomes `FirstWord` on its final chunk. A first word starts a ready writer. Issuing its round puts it under way. Only a completion can make it ready again. At most one batch is outstanding. Each chat appears at most once per pass.
- Pack each vector from front to back. A prompt carries the full text and a slice range. A writing round carries the last word, then proposals in parent-first order. An empty parent list means a chain. Otherwise row `r > 0` follows `parents[r−1]`, always an earlier row. The cards put the accepted path in consecutive rows before reporting it. The staged family keeps proposals on the cards and gives only a count.
- `done` takes one `Said` per entry of `order.answers()`, in order. Only final prompt chunks and writing rounds answer. The runner owns that correspondence. A wrong count, unknown piece, malformed tree or impossible word count is a fault. Each chat stops independently at its first end word or length limit. The last word returned is the next input, so it has no committed row yet.
- `leave` removes a waiting or live chat. Its position in an outstanding reply is still required and discarded. No new batch can reuse its slot or pages until that pass returns. A device `fault` consumes the desk and identifies every open chat. Nothing resumes on untrusted state.

## Copies from the chat

`Batching::with_copy_rows(Rows(16), Rows(8))` sets the verification limits for one writer and a group. Each cap includes the waiting word. A zero draft allowance disables copying. Muse uses these limits by default. It verifies a lone chain of nine through sixteen rows in two consecutive attention groups. On that pass the draft layers remember the rows but issue no neural proposal. An explicit `--drafts` uses the family cap. A copy replaces a proposed tree before issue. The target verifies it like any other chain. Only confirmed words enter the index. Those of a prompt do so while the cards read its end (`Desk::tidy`), for 250,000 of them take the host 7 ms and the first word would wait for it.

Each six-word ending links to an older ending in the same bucket. Check the actual words at up to eight matches on either side of the model window. Require the entire continuation. Prefer longest through 70 words, then latest. The start of a quotation and a nearby resumption after an edit need six matching words. Else require eight outside the window and 70 inside. Generated sources and the 16 words after a bad miss require at least twelve. Compare eight recent samples from each source. Give the copy the 10% discount only when the whole group qualifies. Score a declined continuation after its words become known. With at least seven confirmed hits, the second group of eight rows pays at estimated survival through eight above 0.5, equivalent to more than 1.5 times the expected ordinary yield. See [drafts](../../docs/drafts.md) for the policy.

**MEASURED** on the CPU, 2026-12-28. The replay used the recorded continuations as target predictions. The recordings contain no neural proposals. The baseline is one word per write. With copying, the two quotations took 38 rounds for 418 words and the identifier rename took 256 rounds for 1,812 words. The twelve code answers took 7,074 rounds for 7,080 words. The twelve prose answers took 7,056 rounds for 7,068 words. Each text individually passed an estimated cost check charging 1.5 ordinary rounds per wide pass. No rule can guarantee a speedup on unseen words. Time the real drafter separately.

The recordings are not published. To replay your own, use Python with `tokenizers`, set `HONEYPOT_PACKS` as in [Testing](../../docs/testing.md) and `HONEYPOT_REPLAY` to a folder with the three files that [copy-replay.py](examples/copy-replay.py) describes in its first lines.

```bash
set -o pipefail
T=OUT
P=python3
"$P" -B crates/desk/examples/copy-replay.py | ./build.sh "$T" run --release -p desk --example copy-replay
"$P" -B crates/desk/examples/copy-replay.py --time | ./build.sh "$T" test --release -p desk --lib index_cost -- --ignored --nocapture
```

## Passages that are always the same

Between the parts of its answer a model writes marks that nobody sees, and always the same ones in the same order. The text's form knows them (`Form::phrases`), and `Desk::with_phrases` takes them. When the end of prompt and answer is the beginning of such a passage, its rest stands in for the card's guesses if it promises as many words. The longest passage that has begun counts. Its words are checked like any others, as a chain, and the model still draws every word itself: a wrong passage costs rows and changes no answer. Such a round says nothing about the luck of the card's own guesses.

The known words are weighed as certain by the price of the rows. Where prompts are read between the rounds they are checked whatever the rows cost, as far as the round has room, for there each further round waits for a whole pass. Muse writes two such words behind its first one and five behind the mark that ends its thinking. With sixteen callers each of them took a pass of up to half a second.

## What fits and what survives

**Fit alone.** The last possible input ends at `E = min(longest, prompt + most) − 1`. Reject a question that cannot run by itself with `Refusal::Pages` and the pool, need and capacity. Common layers need `ceil(E / 16)` pages for this test. Other clients never enter the calculation.

**Join the group.** Hold common space through `min(E, prompt + ahead)`, rounded up to whole pages. The default is 1,024 rows ahead. Use `settings.with_ahead(Rows(n))` at `Desk::new` to change it. Shared live pages count once. An idle source for a partial copy needs an extra pin. Subtract all promised but unassigned pages from free and idle space before admitting another chat.

**Grow together.** Before issuing a pass, price the actual next rows of all selected writers, including proposals. If their added pages exceed the remaining balance, release the newest resident, reader or writer, and price the smaller group again. No newcomer enters on that turn. No resident can be displaced by an arrival alone.

**Put back.** Between passes, release the slot and pages as at an ordinary end. Keep the same chat number, arrival, draw and stop words. Append every word already given to the prompt, including the last sampled word, and subtract that many from `most`. Drop the old proposals. This preserves E. On return the ordinary exact start rule applies. The last sampled word is read as input and draws at the next absolute position. No old answer is reported. The engine already sends one `News::Read` per open chat.

**Window accounting.** For a window of W rows, keep pages intersecting `[max(0, accepted − W), accepted)` and space through the furthest proposed row. Release only whole expired pages after acceptance. At most 15 rows precede the left edge. With a pass of n rows, `ceil(min(E, W + 15 + n) / 16)` bounds the span. Limit n by the largest applicable read or write and the chat's length.

Each chat reserves its writer span or room for 15 new rows, whichever is larger, capped by its own peak. Take the largest **per-chat** width across legal group sizes. A 64-row pass with drafts off uses just one row per writer. This covers both edges and `n % 16`. The remaining charge across readers is at most `floor(max_read_rows / 16)`, since their n sum to at most one pass. Also cap it by the sum of remaining individual peaks. A fork pins an extra source. This lets two readers use the same room for long passes in turn. Window reservations assume the chats can diverge completely.

If E exceeds the window pool's capacity in rows C, limit a pass to `C − W − 15` rows. If even one row cannot fit, refuse at arrival. A longer returning prompt gets a fresh read limit. The fixed writer span and the shared read allowance cover every pass, so the window pool alone never forces a resident out.

**Ownership.** Each pool partitions its page numbers into three disjoint sets. Pages are free, indexed and idle, or pinned. A pin counts each live table reference or pending copy. An exact path of word blocks identifies a prefix. The first reader produces a shared full page. Followers wait for publication on `done`, then take read-only references. A change inside a saved page forks its matching leading rows into a private page in each applicable pool. At exact capacity where a temporary copy cannot fit, read again from the preceding whole page. Rejected drafts can be overwritten only in private rows.

**Reuse.** A table addition starts at `first / PAGE` in absolute coordinates. Copy `fork` to the page at `read_only / PAGE` before use. Skip all stores below `read_only`, including on restore. Old entries outside the window are never consulted. A slot with state can use `Start::Slot` and `from_copy`. Free slots go first, then the longest idle. Idle pages survive slot reuse.

**Exact starts.** Choose the greatest n within the matching words that leaves a row to read and has all common rows before n and every window row in `[max(0, n − W), n)`. After a hole only a run of at least W consecutive rows can qualify. Remember the best earlier start while walking forward. With no such run, start at zero. A window layer's earlier inputs depended on their own windows, so rebuilding just the last W rows from scratch changes the answer. Common rows that still exist stay read-only.

**What goes first.** Common pages go by time idle, suffix before ancestor on a tie. Windows go by what they are good for, the longest idle first within each kind:

1. what no start needs, since a page in front of it is gone
2. the middle of a text, where only an edit would go on
3. the window in front of a **place**: the end of a text, the end of its last question, and where two questions part, such as a system prompt or a document in front of several questions

The end of the last question counts because many clients do not send the model's reasoning back: their next turn goes on from there. When it has, nobody comes back to the end of that answer, and it goes with the middles. So a long talk holds two windows at most and its shared beginnings. A place keeps its whole last page and the 2,047 rows before it (Muse), and gives up all of that at once. A pin always wins. The desk needs no marks for this. It reads it from the tree, where each page says how many of its words stood in a question.

**MEASURED on the desk alone,** 2026-12-29: `desk-keep WINDOWS SHORT LONG`. Ten talks of 5,000 words, then somebody reads a long text. Known of each talk at its next turn:

| Windows | Somebody reads | Ends first (until then) | Middles first |
|---:|---:|---|---|
| 60 | 100,000 | two 0, eight 2,944 | all ten 5,000 |
| 60 | 200,000 | none | all ten 5,000 |
| 12 | 100,000 | none | the last nine 5,000 |
| 8 | 100,000 | none | the last five 5,000 |

**The price is an edit far back, ESTIMATE from the simulator.** Four 4,096-word prompts share a pool. Repeat one, append 976 words to one, edit two at rows 3,072 and 2,048. Rotate the four assignments and total the rows in the follow-up orders. With 512, 640, 768 and 1,024 window pages this rule reads 69,440, 69,440, 36,676 and 23,364 rows. Giving up ends first reads 69,440, 48,960, 36,672 and 21,315: one middle can serve several edits. With 768 pages the longer question reads 3,904 rows in place of 12,096, an edit all 16,384 in place of 8,192. Run `desk-sim` for the four lines.

## Pinned pages

The [store design](STORE.md) is optional. Use one desk and one pinned image per model revision, layout and rank group. A desk requiring slot state cannot use this page-only store. A separate `Offer` still competes for the best start. The engine connects the two as follows.

1. Supply `Desk::with_store(plan)`. Set `StorePlan.cards` to the number of ranks, common and window capacities in pages per rank, and copy and setup times in microseconds for the slowest rank. Include draft KV and launch overhead when pricing. A disabled pool has zero pages on both sides.
2. Before announcing readiness, call `runner.with_store(PageLayout::new(plan, common, window)?)?` on each rank. A `runner::PagePool` gives the card page count and every key and value array indexed by those pages, including any draft planes. The runner checks disjoint ranges and sizes, pins the image and opens two queues. No device allocation during service.
3. Drain `Desk::next_command(now)` until it returns `None`. Give every rank the same `PageErrand::new(command, watch)`. For a pass wait for rank zero's words and all peer checks before calling `done` once. Feed the second callback of `StoredRunner::work` into `Desk::copied(piece, card)` once **per rank**. Watch transfers as well as passes. A fault ends the desk. A client leaving never cancels a transfer. Drain until `is_idle()`.

A released chat offers its last complete start, including common ancestors and its final window. Include an extra preceding window page when leaving one input crosses a page boundary and the page is available. Recent branches share identical blocks. Reclaim the least recently used complete sets until both pools fit. A save reserves its host blocks but publishes none before the final receipt. Only committed leading rows travel. A host block keeps its save number until replaced. Aliased, stale and duplicate transfers are faults.

The cards copy beside their passes, whatever these do. What the head of the line needs from the host is fetched as soon as it is the head, also in the middle of a pass and of somebody's prompt: nobody waits until a long text is through. Three things keep a fetch back. A running chat may still put a page of the same path into the tree: every one of them must have gone another way within the pages it has there already. A chat of the pass under way may have left: the cards still write to pages that nobody holds, and only the next pass comes behind that. And there may be no room. A waiting chat whose text comes sooner from the host than by reading waits for its turn, one after the other; any other comes in. Compare the read table from the best local or offered start with the table from the combined start plus setup and missing pages. Keep a cheaper or tied read. Pin surviving pages before assigning the holes. Only after all ranks finish can any waiter use the new tables. The fetched pages then rest until their chat comes in with the next pass, and until then no window is given up ahead of time. While a fetch is under way a pass takes no longer than beside a writer, for whoever waits for the pages comes in behind it. A save goes behind the order of the next pass and beside that pass, so the cards never wait while the desk looks for what to save. A save may overlap a fetch and independent work. Pages lie still while they are copied, but only for a moment: count every transfer pin, and start a copy only if each resident can still grow to its end or by 128 rows, more than it writes while the longest text is copied. A reader admitted during a save must leave that room, too. Should it not be enough, the writers wait for the receipt, and nobody is put back for it. Defer an unsafe save. New pages are taken in address order on both sides, for pages that are neighbours on the card and on the host are one copy, and a pool that has once been full hands its pages out backwards. Continuous traffic may discard old unsaved candidates. The runner checks computation between groups of at most 16 copy commands per direction. Disk reads finish before readiness and disk writes begin only after orderly shutdown drains the cards.

## Why work ends

A writer group takes the oldest orders first, breaking ties by chat number. For n selected writers and R maximum write rows, each gets at most `min(1 + model.drafts(n), floor(R/n))` rows, clipped by available drafts and remaining length. Thus every writer gets a row within `ceil(slots / R)` groups. No recent arrival can repeatedly pass an older writer.

For that many groups, divide `max_wait` equally and subtract the worst write cost from each share. Use the largest read that fits the remainder. A family may keep a pass for the time in which two or more prompts are to be read (`Pass::for_several`): one prompt alone gains less by it than who writes beside it loses, but when prompts wait for each other the last of them gains by all. Reject a plan if no read fits. Only one read may precede the next writer group. A model may put that group into the read if all rows fit and its read times include that cost. A change of width cannot erase a turn owed. With no writers the full read table applies. This bounds gaps for **resident writers** if pass costs are upper bounds and the caller dispatches promptly. Time back in line can exceed that bound.

Who is read next is a question among all residents whose prompts are not through. Every other pass begins with the prompt that is due first. A prompt is due when it has waited twice as long as it takes to read alone: `came + 2 × rows to read × cost / rows of the largest pass`. In the passes between, and behind the first prompt of each pass, those that end in the pass go first, for only they get a word by it, and among them the one that is due first. So a short question waits for the pass that runs and at most one more before its own, however many long prompts came before it, and equal prompts are read one after the other and not by turns, which brings the first of them its word in half the time and the second no later. Who comes after a prompt was due is due later still, so only finitely many begin a pass before it, and from then on every other pass is its. Where a family has slot state, somebody new and the residents take turns, chunk by chunk. While a reader waits, at most one pure writer turn intervenes between opportunities to read.

Where nobody writes, a pass in which a prompt ends takes no rows of one that goes on beyond it: its first word would wait for them, up to two seconds in the longest pass, and what a pass costs beside its rows is a hundredth of that.

**ESTIMATE** of the order, from a made-up load with the prices of Muse on four cards: twenty crowds of sixteen callers for five minutes, prompts of 100 to 12,000 words. The longest wait for the first word of a prompt under 1,000 words is 1.0 s, one in twenty of all first words takes 3.32 s or more, words a second are 383.

**The oldest never goes back.** Residents followed by waiters are always in arrival order. Taking only the last resident and putting it first in line preserves that order. One resident always fits alone. For the oldest count `E + 1 − committed rows`, zero at completion. It cannot increase. Every pass serving that chat reduces it, even if all drafts fail. The reader and writer turns above guarantee such a pass within finitely many orders. A younger chat can lose work but cannot put its predecessor back. Thus the oldest ends and each finite set of predecessors drains. This assumes that the cards complete every order or declare a fault.

## Checks

- `src/store_walk.rs` explores arrivals, departures, faults, reads, writes and either rank completing either direction, for one chat at a time and for a text that comes back from the host while others read, write, leave or read the very same text anew. Independent receipts check publication, generations, counts, oldest-chat progress, and that no page is copied to or from where the pass under way writes. `tests/store.rs` checks price, eviction, shared loads, edits and bad receipts. `../runner/tests/pages.rs` compares committed bytes after full eviction using Muse plane sizes on the CPU and spoils one saved byte. The card checks in `../honeypot/tests/host.py` and `host_http.py` cover eviction, overlapping traffic, cold and restored draws, SIGTERM, a damaged file and a changed library. Run `host.py` again with `--price` for sixteen saves and fetches beside one-row writes.

- `src/page_walk.rs` enumerates finite casts with two slots, two or three arrivals, shared and private beginnings, small pools and mixed passes on and off. It checks slot uniqueness, pool partitions, counts, immutable sharing, row and reply order, departures and faults. It reconstructs both tables for every pass. A separate row-by-row search checks every loss pattern across two sets of four pages and all 65 prompt lengths. Under pressure it checks the return position, remaining words and the oldest chat's progress.
- `src/walk.rs` explores repeated clients in the pipeline and checks the state graph for a cycle of indefinite waiting. Run `./build.sh OUT test -p desk --lib the_whole_walk -- --ignored --nocapture` for all 39 casts. The normal suite includes the page walk and two short pipeline casts. `lockstep/controls.py` deliberately spoils individual rules.

## What the timing comparison says

**ESTIMATE for 16 requests without a limit.** All arrive together with different cold 4,000-word prompts and end on word 400. The context limit is the lesser of 262,144 and the common capacity in rows. Full holds through E. Starts counts distinct chats started before the first answer ends. Rate includes reading and waiting.

The [pressure function](examples/desk-sim.rs) estimates two one-card Muse schedules. Eight handles at most eight rows at a time. Grouped uses 16 slots here, 130 pages for each of 16 windows of 2,048 rows, 256 more pages for one prompt pass and no drafts. Round up to the next recorded size n. A read costs `30,000 + 770n` µs for 8, 64, 256, 512, 1,024, 2,048 or 4,096 rows. A write costs `26,000 + 500n` µs for 8, 16, 32 or 64 rows. Allow 600 ms between resident writer results.

| Common pages | Hold in rows | Starts | Put back | Words/s | Worst first ms | Worst gap ms |
|---:|---:|---:|---:|---:|---:|---:|
| 68,037 | Full | 4 | 0 | 62.18 | 90,958 | 454 |
| 68,037 | 1,024 | 16 | 0 | 91.31 | 56,777 | 458 |
| 68,037 | 64 | 16 | 0 | 91.31 | 56,777 | 458 |
| 4,000 | Full | 1 | 0 | 26.40 | 230,493 | 30 |
| 4,000 | 1,024 | 12 | 0 | 80.52 | 67,419 | 458 |
| 4,000 | 64 | 15 | 1 | 77.63 | 69,811 | 10,403 |

The 1,024-row default covers all 400 words of each admitted answer. With only 64 rows held, one writer on the smaller pool goes back. Its wait includes time out of the slot.

The default improves speed and first wait over holding the maximum, at the cost of longer gaps. The shorter hold buys no further gain. `desk-sim` prints the comparison.

For the warm-chat estimates, each chat starts with a cached 4,000-token prompt and requests 500 words. The input mix alternates prose, law, code and reasoning.

**ESTIMATE.** Run `./build.sh OUT run -p desk --release --example desk-sim`. FIFO finishes one chat before the next. Batches use up to 16 slots. Elapsed rate divides all words by time from the first arrival to the last reply, including waits. The simulator also prints the published measure, which can flatter even a serial queue. Use these estimates to compare schedules. Device speed still needs measurement.

| Warm chats | Estimated batch sum | FIFO elapsed words/s | Batch elapsed words/s | FIFO worst first ms | Batch worst first ms |
|---:|---:|---:|---:|---:|---:|
| 2 | 334.9 | 210.2 | 313.4 | 2,580.2 | 31.4 |
| 4 | 634.7 | 249.5 | 498.6 | 6,701.5 | 31.8 |
| 8 | 1,215.0 | 249.5 | 943.6 | 14,717.5 | 32.6 |
| 16 | 1,628.5 | 249.5 | 1,620.5 | 30,749.4 | 34.2 |

**UPSTREAM inputs.** The Muse timing record, Dec 27 at 18:16 UTC, reports four linked V100s with one or two chats behind 1,800 words. Passes of 2, 3, 5, 8, 16 and 32 rows cost 9.97, 10.19, 10.57, 11.35, 14.69 and 19.63 ms. At 19:08 the same log reports about 31 ms fixed per prompt pass. The reference policy targets 500 ms beside a writer, prices reads from observed time per token, rounds down to 256-row tiles with a 512-row minimum, then owes a writing turn.

**ESTIMATE inputs.** Price a pass at its next table entry. Charge a read 31,000 µs plus 198 µs per row, rounding up `(4,096 / 4,883 × 1,000,000 − 31,000) / 4,096` from the published 8,136-token read. Allow 8,192 common and 6,200 window pages, a 2,048-row window, at most seven drafts and 32 writing rows. Carry fractional words forward using the two-run solo means 2.248, 2.606, 3.018 and 4.336 per round, capped by width. The estimate extrapolates short-context costs to large groups. It overstates the 16-chat stream sum by 29%.

**ESTIMATE with arrivals.** The warm groups have no competing reads after the first pass. To exercise that decision, start one warm chat and add cold prompts of 29,952, 1,157 and 8,136 words at 100, 200 and 300 ms. Each writes 500 words. Separate uses the old time target with our fixed table. Bounded halves the target. Mixed assumes a writer row costs the same as a prompt row in a combined pass.

| Rule | Elapsed words/s | Mean first ms | Worst first ms | Worst writer gap ms |
|---|---:|---:|---:|---:|
| FIFO | 122.1 | 8,715.7 | 14,759.0 | 11.3 |
| Separate, 500 ms | 160.3 | 3,026.9 | 8,781.5 | 456.1 |
| Bounded, 250 ms | 145.3 | 3,357.6 | 10,358.8 | 202.7 |
| Mixed, 250 ms | 153.2 | 3,131.7 | 9,662.4 | 183.1 |

Batching wins all four elapsed comparisons. Choose the wait limit according to the tolerated pause. The tighter limit costs about 9% of the rate on staggered arrivals. At 250 ms the mean first wait is 3,358 ms and the worst 10,359 ms. Mixing is opt-in. Its estimated advantage disappears at about `(2,000 / 145.3 − 2,000 / 153.2) / 53` seconds of extra work per combined pass, about 13 ms. The public runs give no paired cost for this pass. Measure it on the intended family before enabling it.

# DeepSeek on three stages

Reference scheduler `ffab85b` used three stages of 14, 14 and 12 layers, eight chats, 4,092 rows a step, five drafts, `READ_SLICES=30` and `slices=1 groups=0`.
READ = read in the source. RUN = seen when the reference scheduler ran on the CPU. The files lie in `vllm/v1/core/sched/` unless a path is given:
MS `v41_multi_seq.py`, RS `v41_read_slices.py`, S `scheduler.py`, U `utils.py`, ST `v41_store.py`, KM `vllm/v1/core/kv_cache_manager.py`, KS `vllm/v1/core/single_type_kv_cache_manager.py`, C `vllm/v1/engine/core.py`. That state of the scheduler is not published. The same files in another state, with other line numbers, are in [the V-12 package](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-12-DeepSeek-V4.1-Flash-1214-NVFP4-12x32GB-PP3xTP4/tree/17f5e027f460a7cef1cd5724d9f847789846ed95/engine/src/vllm/v1/core/sched).

Words: a **round** is one step of a chat that writes. A **chunk** is one step's worth of prompt. A **part** is about 30 ms of work on every stage at once, cut between layers. The pipeline holds one in-flight chunk per stage.

What happens to a rule: **desk** = taken over; **model** = taken over, behind the small interface (`src/model.rs`), because only this model or this cut of it has it; **changed** = taken over with a change; **dropped** = not taken over, with the reason. Everything taken over was compared order by order with the reference scheduler.

## 1. One turn of the loop, in this order

| Rule | Where | |
|---|---|---|
| Arrivals and departures are taken in before every step. A departure that is heard while an answer is awaited counts before that answer | C 912, 1094 | desk: events count in the order they are told |
| First the slots of chats that ended in mid-read are given back, if their last chunk has left the pipeline | S 1548-1551 | desk (`settle`) |
| Then one choice: a round, a chunk, a part, or wait for the oldest answer | C 873-877, RS 443-479 | desk (`policy.rs`) |
| An answer: the rows of refused drafts are taken back, the words are added one by one until one ends the chat, a chat that ended gives its slot back at once, then the next drafts are noted | S 2299-2311, 2606-2614, 2418; C 914 | desk |
| An answer for a chat that has gone is thrown away; its step still counts as under way until then | S 2281-2289 | desk |
| Answers are applied in the order the steps were sent | C 902, RS 542 | the desk takes them in any order; the walk through all states does so |

## 2. How much may be under way

| Rule | Where | |
|---|---|---|
| One chat a step | MS 2795 | desk: an order names one chat |
| A chat's next round goes only when its last one is back; chunks of one chat follow each other without waiting | MS 2219-2228, S 1667 | desk: only a chat whose drafts are here can be ordered to write. A writer that is alone may be ahead of that, see below |
| Nothing cut: three steps, one a stage | RS 456, C 973 | desk |
| Something cut: two parts, and as many steps as chats write plus two | RS 472, 477 | desk |

**A writer that is alone** may have as many rounds in line as there are stages, one behind the other on every stage, and one more that was begun early (`lanes/write.rs`).

- **A passage that stood before.** While the words come as they stood there, the next six go out without waiting for an answer. A word that comes otherwise makes the rounds behind it void, and the chat waits until they are back.
- **A round begun early.** Before a round with five guesses goes out, the last stage is asked what comes behind them (`Order::Guess`): it has nothing to do until the first stages are through. If its first word has at least one chance in four and the round would then bring two words or more, that round goes out at once. It is right when the round before it keeps all five guesses and ends with the word it begins with. Otherwise it is void, and the right round goes in behind it without waiting. One guess is asked for at a time. Nobody is asked behind a round that kept two to five words while a void one followed it: the void one has written over the keys that the last stage would guess from.

What is void has no recipient any more, and nobody reads what it wrote: every row is written again before a round looks at it. `walk/early.rs` runs 20,000 courses on two stages and as many on three with every mixture of right and wrong guesses, passages, departures and company against a text that is known beforehand; `strangers.rs` of DeepSeek's crate follows on twelve cards what each step reads and who wrote it. On two stages a round begun early was measured with DeepSeek and brought nothing (1.5 % fewer words a second), so its eight-card packs have only the passages.

## 3. Which of the two orders of work holds

| Rule | Where | |
|---|---|---|
| Chunks are cut into parts while one is in the pipeline; when one chat writes and another reads or may come in; and for a chat that is alone, up to 60 s after there was another | RS 436-441, 433 | desk |
| Otherwise chunks go whole. Then either only writers are there, or only readers | RS 453-456 | desk |
| The company file can turn the cutting off while no chat is open | S 1611-1625 | dropped: a switch for a trial, it says "on" |

**Only writers:** the one whose last step is longest ago (MS 2750). Desk.

## 4. Only readers: who reads next

| Rule | Where | |
|---|---|---|
| A chat in the last rows of its prompt (at most 3,072) goes before one that is not. Once such an end has begun it is read through; two of them take turns | MS 2637-2654, 2387-2398 | desk |
| After one chunk a second one of a chat that is already reading, before anybody new is let in | MS 2399-2401 | desk |
| Otherwise a waiting chat and a reading chat take turns; among those reading, the one whose last step is longest ago | MS 2412-2418, 2103 | desk |
| The chunks of an end count as a turn of those who read, like any other | MS 2752, 2135 | changed: they are no turn of their own, they belong to the chunk before them. See section 11, 4: counting these turns separately can starve a long read |
| Two to four reads of about one length (from 8,184 rows, arrived within a second, answers of 64 words or more) are lined up: the longest rest first, and one that waits is let in at once, so that their answers overlap | MS 2314-2354, 2557-2600 | desk (`lineup.rs`) |
| The same for four or more reads from 65,472 rows, when nobody waits | MS 2355-2361, 2602-2627 | desk (`lineup.rs`) |
| Once more than four long reads ran together, the lining up of two to four stays off until all of these have ended | MS 2304-2316 | desk (`lineup.rs`) |

## 5. Readers beside writers: parts

| Rule | Where | |
|---|---|---|
| After every part each writer is owed one round; no further part before all have been sent. Among those owed, the first whose last round is back | RS 473-479, 539 | desk |
| A chat that begins to write is owed a round, and so is one that writes when the cutting begins, unless a round of it is under way | RS 458-464 | desk |
| In which order several writers are owed after a part **varies in the reference**: it is the order of a Python set of strings, another one at every start of the program | RS 404, 539 | desk: in the order they came in. The lockstep gives Python the same order |
| Nobody writes: one part at a time up to 60 s after company, then whole chunks through what is left in the pipeline | RS 465-468 | desk |
| Who reads next: ends first, then turns between waiting and reading, as in section 4, without its second and its last three rules | MS 2075-2108 | desk |
| A chunk enters when fewer than three are in the pipeline and the first stage has none, begun or not | RS 490, 496 | desk (`lanes.rs`) |
| A chunk begins on the next stage at the earliest in the next part; between stages 1 and 2 one part after its end, between 2 and 3 two | RS 299-306, 136 | desk; the numbers: model |
| A stage does not do a chunk's last part while the chunk before it waits, not begun, on the next stage: there is one landing place | RS 255-258, 283-290 | desk |
| A part goes also when no stage can work in it: the lines between the boards do | RS 275-307 | desk |
| A first chunk of at most eight rows is not cut; it goes whole in place of a part | MS 2183-2189 | dropped. See section 11, 3: with it two chats can wait for good. It pays only for a prompt like "Hi" beside somebody else's long read (first word some tenths of a second sooner); a chat that goes on always has 17 rows or more to read |
| It waits while a chunk in the pipeline will be saved, or fills blocks it starts from | MS 2139-2150, RS 429, S 1592-1598 | dropped with it; through the pipeline it comes behind that chunk on every stage |
| If the chat whose turn it is cannot come in, the part goes without a new chunk and the turn is used up | MS 2128-2132, 2186-2189 | desk |
| After such a turn the waiting chats are not looked at in the next step | MS 2807, 2096 | dropped: the used-up turn does the same; what is left of it is one step's delay. RUN: 185 used-up turns in 1,000 courses, a delay in 15 |
| A part in which nothing is sampled is answered by the first stage that works in it | RS 533-536 | desk |

**A short question is read at once** (`lanes/short.rs`, three stages only). It has fewer than 2,048 rows to read. In parts, with everybody's rounds between them, it takes twice as long as it does by itself, and all that time the others write at half their speed.

- While nothing is in the lanes its chunks go whole, one behind the other, and no round comes between them.
- Before the first of them every writer has the round that it is owed. So between two questions each writes at least once.
- While a chunk is still on its way, the next short question may follow at once, as long as every writer has seen fewer than five orders go by since its own last one: four questions of a thousand words. So nobody waits longer than seven passes.
- At most three passes are under way, a bank for each. Nobody comes in ahead of what a chat that has gone, or a void round, still has under way.

`tests/deepseek_time.rs` has the times worked out by hand, `tests/courses.rs` runs 1,500 random courses, and `strangers.rs` of DeepSeek's crate follows whose rows each step takes.

**Pictures before a tower with orders of its own** (`gallery.rs`, `Model::tower`; DeepSeek).

- In place of the first chunk that has rows of a picture the tower looks at that picture, in parts of about 30 ms (`Order::See`). Each counts as a part: every writer has its round behind it.
- What it has seen stays in a gallery on the first board, a ring of rows; the oldest picture makes room. A chunk may end anywhere in a picture, and a follow-up finds it there. One that lies there no longer is looked at again.
- The tower has room for one picture at a time. One that was begun is finished before another begins, unless its chat has gone.
- A question with a picture that is still to be looked at does not count as short. After that it does.
- A chunk's order carries the places of its pictures in the gallery (`Prompt.shown`). By the time that a later picture may take them the first layer has read them, for an order goes out only where a chunk could begin.

`tests/pictures.rs` plays a board that keeps the rows of the gallery, on 400 random courses, and finds that texts get the orders that they get without a tower.

## 6. How a prompt is cut

| Rule | Where | |
|---|---|---|
| Fewer than 2,048 rows to read: one chunk (at most 4,092) | MS 356, 303 | model |
| Else the last 3,072 rows are read in three equal chunks (a multiple of 64), the rows before them in chunks of 4,092, the last of which ends where those 3,072 begin; fewer than 64 rows never stand alone. On three boards this engine ends a read of 2,048 rows or more with 2,560 in chunks of 1,216, 896 and 448, unless somebody wants the prompt's probabilities | MS 308-370 | model |
| A chunk that ends 3,072 rows or more before the prompt's end (2,560 on three boards) runs only the first 21 layers, unless somebody wants the prompt's probabilities | MS 2195-2198, RS 48 | model |
| Parts of a chunk on a stage: layers it runs there, times 4 ms and its share of 25, 26 or 30 ms a layer, by 30 ms; at least one, at most one a layer | RS 117-137 | model |

## 7. Who may come in

| Rule | Where | |
|---|---|---|
| First come, first served. A chat that cannot come in now is passed over and keeps its place | S 1071-1106, 1389 | desk |
| At most eight chats, a slot each | S 1076, MS 1526 | desk |
| Structured output runs alone: it comes in when nobody is there, and nobody joins it | MS 1753-1767, 2089-2095, 2369 | desk. The door says who wants to be alone; if the new cards can do grammars beside others, nobody does |
| While it waits nobody is let in, **not even a chat that came before it** | MS 1759-1767 | changed: the line stays in order. Who came before it comes in, who came after it waits. See section 11, 2 |
| A chat that goes on where one has just ended whose chunk is still in the pipeline waits for that slot | MS 2152-2162 | desk; how near the end it must agree: model |
| A chat whose grammar is not compiled yet waits, and holds up the others as if it were ready | S 1086, 3205 | dropped: the door tells the desk of a chat when it is ready |
| With no blocks left the youngest chat is set back and reads again; before that the pipeline are run empty | S 935-977, 1632; RS 446-452 | dropped: block pool. RUN: never happened. The slots hold eight chats of full length |

## 8. Slots and what is kept in them

| Rule | Where | |
|---|---|---|
| A slot is free as soon as its chat ends or its client leaves, also while a round of it is under way: the next chat's rows are queued behind that round | S 2418, 2884, 2910 | desk |
| Only a chat of which a chunk is still in the pipeline keeps its slot until that has left the last stage | S 2900-2905 | desk (`Leaving`) |
| A chat that ends leaves its words and its rows in the slot | MS 1668-1674 | desk (`Kept`) |
| A chat that wants the probabilities of its prompt uses nothing that was read before | `vllm/sampling_params.py` 480-484, KM 547 | desk |
| Not if it ended in mid-read with fewer than 2,560 rows read past the point where layers were skipped, or before its prompt was read when it had started from a saved place | KM 861-869, `prefill_skip.py` 184-195, MS 1657-1664 | desk, in one sentence: a chat that was not read to its prompt's end leaves nothing. It is the same: the last chunk of a longer read never has fewer than 704 rows, so nobody ends with the last 512 half read |
| Which slot: the one that holds the chat (the desk: the one where its rows reach furthest); else the lowest that keeps nothing; else the one given back longest ago. Only then a kept chat is lost, without a word | MS 1543-1565, 1604 | desk |
| Where a chat finds its earlier rows: the slot it ended in, else the end of a slot's last prompt, else the store, else it reads all | KM 556-606 | desk asks in this order |
| The slot it ended in: the new prompt agrees with it up to a place at most 124 rows before the last computed row, and the 127 rows before that place are still in the ring of 256 | MS 1389-1408, 571-577 | model |
| The end of the slot's last prompt: the new prompt contains all of it; its ring was saved there; the place is at most 124 rows before that end | MS 697-720, 1410-1433 | model |
| The place is a multiple of 16, one more 16 is read again, and at least one word is always read | KM 557-562, KS 843-941 | model, with the same numbers: they are proven on the cards, and a smaller step saves at most 31 rows a turn |
| The rows count only up to the words that were there when the chat's last step was sent | KM 832-836 | dropped: the pool names its blocks when a step is sent. The rows of kept drafts are as good as any others, the chat's own next round builds on them. RUN: 236 chats of 1,000 courses go on 16 rows later |
| What a ring holds after a chunk, after a round, after a start | MS 537-656 | model |

## 9. The store of saved chats: what the desk needs of it

| Rule | Where | |
|---|---|---|
| It is asked when no slot has the chat, at every try to let it in | KM 582-584, 603-605 | an event: what the store can give a chat that waits |
| Its answer: the longest saved chat whose whole prompt the new one contains; or a saved place inside a cold read, at least 3,072 rows before the new prompt's end | ST 1101-1163, 544-554 | the store's part |
| The rows come back in front of the first chunk, in the same step; the slot is chosen as for a cold read | MS 1609-1637 | desk: `Start::Store` stands in the order to read |
| The slot is saved behind the chunk that ends a prompt | MS 1483-1499 | desk |
| A read that began at 0 or at a saved place, and has gone in whole chunks since, is also saved behind chunks 1 to 4 and every eighth, up to 3,072 rows before its end | MS 659-684, 1503-1519, 1591-1602 | model says where; desk orders |
| A saved chat is not thrown out while a chat starts from it; pinned chats; reading without the store | S 2193-2198, MS 445-476 | the store and the door |

## 10. The end of a chat

| Rule | Where | |
|---|---|---|
| In this order after every word: a word that ends it; the longest chat (524,288); the most words asked for | U 94-117 | desk |
| Words behind the end in the same round are thrown away, but their rows count as computed: what the slot keeps can be longer than the chat's words | S 2611-2614 | desk. RUN: every third chat |
| A round is one row and its drafts, never past the longest chat; drafts are not cut to the words still allowed | S 782-785, 857 | desk |
| Stop strings, a chat that repeats itself | U 119-128 and the web door | the door: it says "leave" |

## 11. Nobody wrote these down

1. **The order of several writers after a part is chance** (section 5).
2. **A normal chat can wait for good while chats with structured output keep coming**: each of them goes before it (section 7). The walk through all states finds it as soon as that rule is put into the desk. The reference scheduler uses "first come, first served, and who wants to be alone goes to the front of the line"; in the lockstep the desk is given the line in that order.
3. **Two chats can wait for good while prompts of eight words or fewer keep coming** (section 5; found by the walk). One that writes: a round is owed to it only after a part, and the small prompt goes in place of the part. One that waits for the slot it was stopped in: the chunk in that slot does not move while small prompts go past it. Nobody will send such prompts without a pause; the rule went because it pays for nothing.
4. **A long read stands still for as long as others keep sending middle-sized prompts** (section 4). An end is read in three chunks; the second and the third count as a turn of those who read, so the next newcomer goes in before the long read. RUN: a prompt of 70,000 words, and two clients who send forty prompts of 3,000 words one after the other for a word each: for 19 seconds the long read gets no chunk, all 120 chunks of the others go before it. The walk finds it as soon as there are three slots.
5. **A slot that is given away while a round of its old chat is under way** is right only because every card does its orders in the sequence they were given. The new cards must keep that; the desk relies on it.
6. **The block pool forgets rows the slot still has.** It hands out the blocks from the middle of a prompt first (KS 597-617), so a question changed near its end is read again from the store or from 0. The pool also knows texts whose slot has gone; then its longest match lies beyond what the slot holds, and the slot's own rows are not used. In one CPU replay with 6,656 blocks and a 73,154-word prompt, the desk reused 69,936 words from the slot.
7. **An empty step is never needed for the order of work.** RUN: whenever the reference engine sends one, or waits because one is under way, the desk has nothing to send or sends what the reference engine itself would send if empty steps did not count (2,798 waits and 35 empty steps in 1,000 courses). They only turn the ring that carries the sampled words back to the first stages.
8. **`PP_KEEP_BATCH=1` does nothing** in the reference engine: its scheduler ignores it.

## 12. Dropped, in one list

| What | Why |
|---|---|
| Empty steps, three steps from a word to its next round, "send ahead", "no sleep" (S 1683, RS 469-476, C 922-932) | they turn vLLM's ring; with orders in card memory there is nothing to turn. Section 11, 7 |
| Prompts of eight words or fewer whole past the pipeline (MS 2139-2189, RS 429, 481-489) | two ways to wait for good, no use. Section 11, 3 |
| The pause for those who wait after a turn in which nobody could come in (MS 2807) | one step's delay, nothing else |
| Decode debt of 16 rounds a chunk, opening steps (128), decode phase (96), held steps (MS 2236-2268, 2656-2729, 2527-2555, 2814-2845) | on in the settings, dead in fact: with the cutting on nobody is ever owed anything (MS 2041-2044, 2299, 2429, 2809). RUN: never alive |
| Small prompt steps of a chat that already reads (RS 481-484) | the cut of section 6 never leaves so few rows. RUN: never |
| Short turns in chunks, lining up of eight, groups of writers, chunk cap beside writers, balanced chunks, async scheduling, five stages | switches that are off |
| Setting chats back, running the pipeline empty for it, blocks another chat fills, the pool's own memory of texts, throwing blocks out, words known when a step was sent | vLLM's block pool. A slot owns its rows |
| Company file, store dump, prefix log, warm-up requests, chats whose input comes in pieces | trial switches, tests, and a way of asking this server does not offer |

**Not the desk's:** `run_ahead.py` (a host does not wait for its card in prompt steps of 9 to 2,047 rows), `kv_pages.py` (which physical pages a slot has) and the skip itself in `prefill_skip.py` decide nothing about the order. The cards' side does them from what stands in the order: rows, place, how deep.
