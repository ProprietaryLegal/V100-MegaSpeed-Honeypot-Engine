# Second home for idle pages

## Across restarts

`--store DIR` opts in with `--host-room BYTES`. Give this process exclusive use of a private directory. Disk contains exact words and derived state. Teams divide the pin allowance equally and keep separate files in `team0`, `team1` and so on. A single team uses the directory itself. At startup report any inactive layout without deleting a different team's data. At idle, retain complete starts in pinned memory, dropping the oldest unused sets first. On orderly shutdown stop admissions, drain passes and copies, then freeze that directory of starts before `watch.end`. Card threads write only committed rows of live blocks, once per rank. No disk traffic on the serving path. A crash loses changes since the last orderly end.

One versioned file holds a checked index and checked rank data. Include family, pack fingerprint and rank headers, kernel library names and content checksums, plane geometry, pool sizes, window and rank order. Rebuild the word tree from exact IDs, including the length of each window suffix. Check CRC32C before serving. Reject corrupt files. Announce and remove incompatible files and abandoned temporary output. Restore all ranks before readiness. Only the desk decides what remains worth bringing to the cards.

Bound each image by the host allowance plus a 64 MiB index, a key of at most 64 MiB, rank headers and four checksum bytes per occupied plane fragment. Drop the oldest starts if the index fills. During replacement allow two images. Write a private temporary file, sync it, rename over the old image only after every rank succeeds, then sync the directory. Never publish a partial checkpoint on a fault.

## On the cards and the host

**`--host-room BYTES`** is off by default. Save useful starts before cards need space. The desk chooses pages and counts references. The store reserves pinned slabs at startup. `honeypot check` with the same model, room, host room and card count reports the pinned bytes and pages per team. Prepare copy queues in each direction, descriptors and events then too. Each family supplies byte ranges by layer and card.

**One lookup.** Key the word tree by pack revision, layout and card group. Each block names card and host copies by pool, generation and valid rows. Keep the path while either copy exists. Walk the exact words once, filling card holes from host pages. Starting at n requires common rows below n, window rows in `[max(0, n − W), n)` and any slot state. Leave one input for the draw. Keep `Offer` for saved chats.

**Orders.** Give every card the same numbered `SavePages` or `LoadPages` with pool, card page, host block, generations and committed rows. Reserve the complete destination set and pin every source first. Wait for matching completion events from all cards before publishing a save or reusing its card pages. Share a load among waiters. Publish the table and allow the dependent `Read` only after the whole set arrives. Fork partial pages before writing. Unrelated passes and opposite transfers can overlap. Cancellation leaves transfer pins in place until completion. A copy fault ends service.

**What pays.** Prefer shared common prefixes and complete windows at recent ends and branches. Skip rejected drafts, orphan fragments, duplicate saves and saves that delay a writer. Drop the least recently used idle host sets first. Compare copy time including queues and launch overhead with reading from the best earlier exact start.

**ESTIMATE for Muse.** At the proposed 12 GB/s each way, a 212,992-byte common page takes 17.7 µs. A 2,048-row window takes 128 × 638,976 bytes, about 82 MB or 6.82 ms. An unaligned start can need 129 pages. Combine adjacent spans. The [single-card test](../../docs/v100/pcie-pex.md#pinned-host-memory) measured 6.6 GB/s one way, implying 12.4 ms. Measure both directions together on the serving cards.

**MEASURED on 28 December 2026.** One RTX 3090 at a 300 W limit, twelve-layer Muse cut, shared card. In one run of `crates/honeypot/tests/host.py PACK LONG-QUESTIONS CARD --price`, 16 one-row writes submitted during saves averaged 13,987 µs against 14,002 µs for 239 other writes. After restart, 15 submitted during loads averaged 14,632 µs against 14,300 µs for 481 others. Each of the sixteen prompts reused 511 of 512 rows and returned the same first word. These are times from submission to receipt. They exclude the intervening prompt passes. More cards and the full pack still need measurement.

**Proof.** Walk arrivals, pressure, cancellation, failed and reordered completions in two small pools. Check exact rows, balanced pins, one producer, no early reuse, no stale generation and progress of the oldest chat. Spoil a window and a completion. Compare restored bytes and drawn words against a cold run.
