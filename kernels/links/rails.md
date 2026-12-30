<!-- SPDX-License-Identifier: Apache-2.0 -->
# DeepSeek across two or three boards

Run one process with four consecutive ranks per board, X Y P on twelve or Y P on eight. Each rank sends to its peer at the same board position `i = rank % 4`. All threads receive each desk order. Each uses `work[rank / 4]` for a part. An idle board still returns a completion and takes any receipt. Rank zero interprets the words. The engine waits for every completion before giving them to the desk.

## Where the bytes go

* Within a board, four ranks share the ordinary two-bank NVLink boxes. Across X and Y, map only corresponding peers. Check the common switch, access both ways and the startup pattern. X writes into four permanent banks on its matched Y card. The 12-rank plan costs each Y another 370,260,992 bytes. No other board pair gets peer access.
* Y writes into pinned RAM. P reads there and returns the words to **each** earlier board through separate host mailboxes. Direct writes from P to the other boards have misplaced words by 65,536 bytes. A kernel loop cannot claim the separate-copy-command guarantee. [Directed fault and paths](../../docs/v100/pcie-pex.md#copy-fault)
* Rank zero binds one anonymous region near its PCI device before registration. Use the NUMA node local to the device. Four pairs times four 92,565,248-byte banks, plus two 64-byte mailboxes per returning pair, use 1,481,044,480 bytes on eight ranks or 1,481,044,992 on twelve. Both round to 1,481,048,064. On twelve the answers of shared prompt reads take 24 banks of 1,023 rows × 10,240 bytes + 256 more, 251,418,624 bytes. A missing mapping or placement fails startup.
* The proposed family shares checked Engram files and the index once per fit, 202,758,549,520 bytes (188.83 GiB). Input ranks gather selected FP8 rows into their own pinned letters before launch. Two tables × 24 rows × 264 bytes per token give 76,032 bytes per six inputs or 51,853,824 per full chunk per input rank, split over the parts that use them. The GPU sees the selected rows. There is no host lookup inside a graph.

## Ownership and order

1. A sender acquires **empty** and packs a contiguous quarter of each field. Wide and pre give 20,484 bytes per row per pair. The second edge on twelve adds layer 20's mirror at the actual starting row (89) and candidate blocks (2,048). A shallow pass over this edge carries only the mirror. Odd quarters may begin inside a word.
2. All producing blocks finish. One block finishes CRC32C, writes the 64-byte header and publishes **ready** with `st.release.sys`. One receiver thread uses `ld.acquire.sys` and checks both chunk words, slot, position, number of rows, fields, lane and, on a write, both piece words. A prompt can arrive in a later piece. Each receiver writes its quarter locally and into its three NVLink neighbours' boxes in strips. The four peers agree on generation, stride, field set, position, slot and chunk before gathering. CRC32C over the actual received bytes must match before **empty** is released. [Volta ordering](../../docs/v100/nvlink.md#flags)
3. The write graph uses bank zero. Two packets of at most six rows have a place each there, by the piece's parity. No board waits until its packet is taken: the next packet for the same place looks first, on the card, and no host intervention is needed. (Until 2026-12-29 the sender waited. While Y was in a layer of somebody's prompt X stood still, and while P answered for X, Y did: with one writer beside a read of 128,000 words 7 of the 27 ms from round to round, MEASURED on twelve V100s.) A prompt parks in bank `1 + chunk % 3`. The runner announces a completed send outside the graph. Only then can a downstream part arm its device wait. Three chunks may be parked on an edge. An active reader keeps its slot and layer position across writes.
4. P's 56-byte report comes back **without a program that waits on the card**. Behind a writing round the host thread of each X and Y card first sees its own card done, then takes the oldest report out of a 64-byte mailbox in host memory, checks piece and CRC and empties the mailbox. Passes that read keep a second queue, which waits on the report's first word (`cuStreamWaitValue32`) before a program takes it. P goes on at once and looks whether the mailbox is empty before it uses the same one again, two pieces later. While a program waited there, the program that starts one block on every place of the card (`experts_six_moe`) could not begin, so round after round stood in line: 12.9 ms for each instead of the slowest board's 4.6. MEASURED on one V100: such a program beside a waiting program is held until the wait ends, beside a waiting queue it runs in 35 µs, and the queue goes on 6 to 8 µs after the word (longest of 200: 17). The desk pocket stays owned through the return tick. Thus P can finish writing W while Y reads A and X starts B. W can pass parked A. Readers keep FIFO order. Leaving cancels delivery. Issued work, banks, letters and slots drain normally. Passes with answers meet before arming mailboxes. A transition out of a long pass meets before starting the next write.
5. A bad header or CRC breaks the exchange. A missing partner trips a sticky device fault a millisecond before the patience of `kernels/common/patience.cuh` ends (5 s). Later calls using that status skip waiting. Each host check names both ranks. Losing a pass sender closes its channel. The ordinary host deadline covers long prompt work and startup, separately from a device handshake.

## What to measure

**ESTIMATE** per pair including one header, bytes divided by the UPSTREAM rates from the PLI Labs interconnect tests. These figures exclude synchronization, CRC and the gather.

| Edge | GB/s | 6 rows | 4,092 rows |
|---|---:|---:|---:|
| X → Y, direct | 5.3 | 122,968 B / 23.2 µs | 83,820,592 B / 15.82 ms |
| Y → P, full on twelve | 2.1 | 135,790 B / 64.7 µs | 92,565,196 B / 44.08 ms |
| Y → P, shallow on twelve | 2.1 | — | 364,252 B / 0.17 ms |
| Y → P on eight | 2.1 | 122,968 B / 58.6 µs | 83,820,592 B / 39.91 ms |

**ESTIMATE** with contention. At the survey's [four-card host rates](../../docs/v100/sources/pcie/INDEX.md#pinned-host-copies-results-excerpts) (6.2 GB/s out, 26.5 back), four full second-edge frames cost 59.7 + 14.0 ms. Park whole frames on long reads so later parts can consume them without tying up the producer. Return 64 bytes per earlier rank. Our [earlier hand-off](../../docs/v100/sources/pcie/INDEX.md#round-trip-between-boards-results-excerpt) at 185 W saw 119 and 243 µs there and back, against NCCL's 255 and 355. Its framing differs. The trial times the slowest sender, median of 151 trips, and adds the slowest send and receive service times for each of five parked passes. It also times the complete return with acknowledgements.

## Trial

The Rust test loads a real FP16 tensor and exercises transfers, probes and cancelled orders. The independent CUDA test checks every byte and 10,000 changing graphs. On two RTX 3090s the test uses four X queues on one card and separate Y and P queues on the other. This checks the transfer protocol. It cannot predict V100 throughput or verify the full model.
