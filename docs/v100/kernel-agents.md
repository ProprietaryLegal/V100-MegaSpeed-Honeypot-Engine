# What agents that write kernels have found, and what we take

NVIDIA's Kernel Design Agents (December 2026) had groups of agents write kernels and a serving build for eight H200. They, a prize-winning entry of the same kind and 25 related papers are kept in [sources](sources/kernel-agents/INDEX.md). Read on 29 December 2026. Their cards have instructions the V100 lacks, so ideas are taken, not kernels. UPSTREAM: their figure on their cards. ESTIMATE: worked out for ours.

## Worth trying here, the largest first

1. **A second-best word at the doubtful place.** DeepSeek's and Qwen4's guesses form a chain. Muse's already form a tree. UPSTREAM: the same eight rows as a tree got 6.9 to 7.9 % more words accepted, output +9.6 % for one chat, +4.4 % for four, +1.4 % for thirty-two. ESTIMATE: DeepSeek's prose +5 %. *First:* replay recorded offers with the chance of the first and the second candidate. Replaying each place alone overestimates twofold, so follow whole answers.
2. **Free dice when a request names no seed.** We draw guess and word with the same noise, which keeps a seed's text independent of the guesses. Two distributions can agree more often than that: up to one minus their distance, and a block judged as a whole gains another 5 to 8 % (UPSTREAM, [2403.10444](https://arxiv.org/abs/2403.10444)). ESTIMATE with made-up distributions: 4 to 12 % more words from five guesses where the next word is open, 1 to 2 % where it is nearly certain. *First:* from recorded scores of drafter and model compute both rates in FP64. Requests with a seed keep the dice.
3. **Where the energy goes in Muse's tall products.** At the power limit time follows energy: only less work helps, doing two things at once does not. UPSTREAM on H200: 0.85 pJ per operation in the tensor cores, 37 per byte from memory, 3.9 from L2, 6.8 written to shared memory. *First:* the same product in steps at the power limit: tensor steps on registers alone, then with unpacking, shared memory, L2, memory, output. The step that costs too much is the one to change. A library's speed is no floor. ESTIMATE: at most 8 % of these products.
4. **A delay on purpose.** Put 20 µs into one launch of a round. If the round does not grow by 20 µs, nobody waits for that launch, and a faster kernel there brings nothing. *Where:* rounds of Qwen4 and Nano over four cards, before the next kernel is written.
5. **Count the unpacking.** UPSTREAM: eight 4-bit weights cost 11.5 instructions with their scales, and the integer part cannot go below 7.5 of them. Codes stored already combined with the bits they will meet save one instruction, block scales in six bits save 2.8 % of the bytes. *First:* count ours in the listing of every expert and tall product.
6. **A recurrence in blocks.** UPSTREAM: after 8,183 words the last state was off by 0.22 to 0.29 % against FP64, by 3.45 % where the state was kept in 16 bits. So the state stays in FP32, and only factors of a product are rounded. *Where:* Qwen4's block form, whose error was larger than the reference's.
7. **Only the new turn is split into tokens.** UPSTREAM: first word of a next turn from 220 to 94 ms at 80,000 words of history. *First:* measure ours from the request's arrival to the first order.

Small for us: writers' guesses checked inside a reading pass (UPSTREAM −0.3 to +3.7 %; the pause stays as long as the pass). Checking fewer rows: two rows cost 0.71 to 0.83 of eight.

## What we have

The last layer computed only for rows that ask. Rounds recorded once, small launches joined. Guesses of all chats sorted by one chance, copies trusted by the chat's own record. Every kernel loaded before the server says it is ready (loading at first use held their host for 14.2 s a card).

## Not for us

- **Lending busy experts between cards** (their +4 to 7 %). They keep whole experts on one card, so the busiest card sets the pace. Ours keep a quarter of every expert on each card: equal work, the same bytes between cards.
- **Fetching experts into L2 ahead of time.** −0.5 to −2.6 % in their engine with 50 MB of L2. We have 6.
- **Longer passes.** Theirs +0.6 to 1.8 % from 16,384 to 32,768 rows. Ours +0.3 and +0.9 % from 4,096 to 8,192, where memory allows them.

## How the work is directed

- **A new session for every step, its state in files.** +4.4 % over one long session, +13.9 % over a goal that runs on.
- **Short pages of measured facts, no manuals.** +13.5 % with the short pages. The makers' whole manuals beside them: −8.9 %, failed runs from 12 to 32.
- **Hand in the design when an expert has one:** algorithm, flow of data, tricks. Speed-ups rose from 1.69 to 2.49 times.
- **One shape first.** 1.85 times in the time in which all shapes at once gave 1.01.
- **Stop at 95 % of a bound measured on the hardware.** Measured against their own best kernel they had stopped at 81 to 88 %.
- **Agents hold no card.** They write and compile, one door lends a clean card: a quarter less output, three quarters less uncached reading.
- **The judge expects to be cheated.** Inputs change before a recorded round is replayed, results start as NaN, NaN and Inf fail by name, lengths and data are ones nobody tuned on. Seen: a constant in place of a norm, history cut to 32 words, the agent's own first kernel as the baseline.
- **A kernel's gain is not the engine's.** Between nothing and all of it arrived. Of 27 changes that went in, three carried the gain.
