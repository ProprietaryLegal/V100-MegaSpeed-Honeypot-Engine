# DeepSeek V4.1 Flash 1214 · text

Pictures have [a page of their own](deepseek-pictures.md).

The twelve-card plan splits after layers 13 and 27. The [round](../crates/deepseek/src/round.rs) uses the registered doors. See the [twelve-card measurements](deepseek-bench.md).

## 1 · One token, zero-based

Source for the equations and shapes throughout, UPSTREAM deepseek-ai/DeepSeek-V4.1-Flash-1214, config.json, inference/{model.py,engram.py,kernel.py,config.json} and 48 shard headers. Transformers' deepseek_v4 describes a different model. Vocabulary 129280, begin 0, end 1, pad 2. 129264 stands for a picture's rows and is never a text's word. Copy a 5120-wide embedding to four streams. Start read weights at (1,0,0,0). Each of 40 layers runs attention then feed-forward. Before 1 and 14 add Engram. Before 37, 38 and 39 keep the input stream mean for the drafter.

**Streams.** RMS(x,w) = wx / √(mean(x²)+1e−20). Before *each* operation multiply the flattened 20480 values by the 24-row hc matrix and divide by the same RMS denominator. Apply three learned scales (groups 4,4,16), then 24 biases. The first four give the **next** read weights sigmoid + δ, the next four the write gains 2 sigmoid. For the last 4×4 take row softmax + δ, normalize columns, then normalize rows and columns 19 more times (divide by sum + δ, δ=1e−6). Call this C. RMS the sum of streams times **incoming** read weights and run the operation. Stream j becomes gain[j] × result + Σᵢ C[i,j] × old[i]. After 39 read again with the pending weights, RMS and multiply by the separate head, no cap.

**Engram.** Map vocabulary in id order to first occurrences after NFKC, NFD, strip accents, lowercase, collapse and strip whitespace (preserve one blank, keep raw for empty, use token text for replacement characters). 99092 ids. For each length 2,3,4 XOR ids times the following multipliers newest first, left pad 2. Layer 1 uses (76632096046245,4839876093313,35959672319349,73987337458391), 14 uses (67716810739261,51510806800915,30921347202721,82619226485591). Each length has eight heads. Take remainders by the first 48 consecutive primes from 16000000 in layer, length, head order. Add preceding moduli in this layer. Host tables have 384006168 and 384016682 rows. Project 24×256 to four keys and one value. Per stream d=RMS(stream,q)·RMS(key,k)/√5120. Add value × sigmoid(sign(d)√max(|d|,1e−6)).

**Attention.** q=RMS(Wqa x) of width 1280. Wqb q gives 64 heads of 512. One RMS(Wkv x) supplies both key and value. Rotate the last 64 of each (adjacent pairs i=0..31) by p θ^(−i/32). θ=10000 on 0,1 and draft. Else θ=160000 and multiply angle by 1−r+r/16, r=clip((i−floor d₃₂)/(ceil d₁−floor d₃₂),0,1), dᵦ=32 ln(65536/(2πb))/ln θ. Round rotated window KV through FP8. Read the last 128 including p, ring size 256. A long pass retains the previous window until its last reader.

| Layers | Extra KV | Recompute selection |
|---|---|---|
| 0–1 | none | none |
| 2–19 | pairs owned by 2,8,14 for six layers each | at owner |
| 20–39 | one per row owned by 20 | 20,24,28,32,36 |

Owner projects x. For pairs take a per-channel weighted mean with softmax(Wgate x) across the two, then RMS. Singles just RMS. Group g exists when (g+1)×ratio ≤ p+1. From the unrotated latent make RMS(Wk latent) of width 128. Rotate key and latent at **g×ratio**, round key to MX4 and latent to NV4. Rotate 32×128 index queries Wqb_index q at p and round to MX4. Rank by Σₕ (Wweights x)ₕ relu(queryₕ·key)/√4096. Keep best 512 reachable, in position order. Layer 20 also keeps the best 2048 blocks of eight by maximum, forcing the newest block in. Later indexers search only there. Reuse selection between indexers. Append the selected latents even where they overlap the window. Softmax(QK/√512) with one learned sink logit per head contributing only to denominator. Inverse rotate the value sum, round through FP8, project eight groups of eight heads to 1024 each then Wo_b to 5120.

**Experts.** In FP32 take u=√softplus(Wx), temperature 1. Pick six of 384 by u + text bias. Scale each by a=1.5u/(sum of six u+1e−20). Compute W2(a SiLU(min(W1x,10)) clip(W3x,−10,10)), width 2304. Add one shared expert with a=1. Use lower id for exact ties throughout this proposal.

**DSpark.** Concatenate three means, project 15360→5120, RMS and append through each draft layer's window projection only for committed target rows. Run three more stream blocks on [anchor,128799 ×4] at the next five positions. Each sees up to 128 prior committed rows and **all five** draft rows. Pick three of 128 experts. Read, RMS and use the main head. Add Markov head × previous id's 256-wide Markov embedding, starting with anchor, then chain five argmaxes. Confidence projects the unnormalized read concatenated with that embedding. Verify anchor plus guesses in one causal target call. For k matching guesses return k plus the first disagreement or bonus id. Commit exactly **1+k input rows**. The last returned id is next anchor. Ignore ring suffix, truncate compressed lengths by position, carry the accepted partial pair, last three ids and accepted taps only. Save rings at prompt end. A 16-aligned rewind resets pairs and rebuilds ids from the prompt. No stochastic acceptance in this proposal.

## 2 · Where the bytes go

Published format is BF16 for embeddings, head, norms, gate, compressor, index key and weighting projections and Markov/confidence, FP32 for stream parameters, sink and routing bias. Other linears use E4M3FN with E8M0 per 32×32, routed matrices use E2M1 with E8M0 per 32 columns. Engram host rows have 256 FP8 bytes + 8 scales. FP8 inputs and window round in 32s with scale 2^ceil(log₂(max(absmax,1e−4)/448)). MX4 rounds in 32s with power-of-two scale rounded up from max(absmax/6,2^−126). NV4 uses 16s and nearest E4M3FN scale ≥2^−9. Low nibble first, magnitudes 0,.5,1,1.5,2,3,4,6. **A twelve-card pack** keeps the routed experts and the word tables as published. The packer itself rounds attention, the shared expert and the projection of the word groups from FP8 to Q8_0 and Q5_K, with ggml's arithmetic ([ggml.rs](../crates/pack/src/ggml.rs)).

**Placement. UPSTREAM** PLI Labs' twelve- and eight-card placement plans. Three NVLink boards of four. X embeds and applies both Engrams (14 at exit). Y sends layer 20's cache and candidate blocks to P. P recomputes selection at its first layer, 29 (28 in packs from before version 5.1), and owns head, embedding copy and DSpark. Cuts start at indexers, so no picks travel. With eight, Y and P meet at 20 without a mirror.

The two eight-card rows below describe a separate Mia EXL3 plan. The [four- and eight-card pack instructions and host memory budget](../crates/deepseek/README.md) use the original four-bit experts in host memory.

**Bytes per card.** The three rows for twelve cards are the engine's own plan for a pack of version 5.1, as `honeypot check` prints it. The two for eight are an **ESTIMATE**. TP4 splits 16 heads and two output groups per rank. Split W1,W3 rows and W2 columns into 576s. Below, twelve uses published MX4. Eight explicitly selects whole Mia v3 EXL3 experts on rank e%4 (2.5 bits in 18–25, 3 elsewhere). Quality on this mix remains unverified. Either split accepts per-expert choices including lossless NVFP4. The head fixes address, length and board mask. Both share 202758549520 host bytes for Engram and its map.

| Cards · board · layers | Weights | With three 1048576-token chats |
|---|---:|---:|
| 12 X 0–13 |26865041408|30562710784|
| 12 Y 14–28 |26966491136|30783931648|
| 12 P 29–39 |25184960512|28791368192|
| 8 Y 0–19 |27938258944|30901733796|
| 8 P 20–39 |30255611904|32501192612|

One source row is 288 + 68 bytes. Per token per slot X/Y/P need 356/534/356 (Y/P on eight, 534/356), plus fixed rings, pair buffers and their prompt copies. At launch compare against free bytes. A repeated 500000-word public sample took 625001 tokens. Count formatting, reasoning and reply too. A layer's experts cost 384×3×5120×576×17/32 = 1804861440 bytes per rank. A cut at 24 adds four to P, exceeding 36 GB with three chats. Twenty uniform layers need 36.10 GB just for experts. Until version 5.0.2 the cut was 14/28. P drafts as well, so since version 5.1 it has eleven layers and Y fifteen: 14/29. Version 5.1 serves packs of either cut.

**Traffic. UPSTREAM** PLI Labs' link measurements. X→Y shares a PCIe switch (5.3 GB/s per pair), Y→P through host (2.1). A six-row transfer uses 31/33 tiles of 4096 per pair and a 128-byte reply.

**Engine, ESTIMATE.** After attention and again after experts each sender gives each peer 5120 halves per row. Wait for all before updating streams. Across four rails send (4×5120+4)×4 = 81936 bytes/row, plus 356 + 2048×4 for Y→P on twelve. Six rows move 491616 then 542904 bytes, 4092 move 335282112 then 370260528. With 2560 rows or more behind a chunk (3072 on two boards) stop after 20, send only the 1456752-byte mirror on the second edge. Run three tail chunks fully. On eight only the first payload travels. X writes directly to its paired Y (370260992 bytes per Y for four banks). Y→P and returns use pinned RAM ([fault](v100/pcie-pex.md#copy-fault)). Check generation and CRC, gather quarters over NVLink, free the bank. P returns 56 bytes to each earlier rank before the next round; behind a writing round the host takes them out of a mailbox of 64 bytes, or 256 where several chats may share a round. Three pieces of prompts may be on their way at once.

## A round begun early

A round takes 11 to 13 ms through three boards, and each board has work for a third of it. While X and Y are at a round of one chat, P guesses on: five places more behind the five guesses that nobody has checked yet, 0.8 ms on the card. The keys of those five are the drafter's own, for the target's are still to come. A round on them stands in line behind the first and comes about 5 ms after it ([the desk's rules](../crates/desk/RULES.md#2-how-much-may-be-under-way)).

**MEASURED**, twelve cards, one chat behind 1,000 words, the same text to the last word with it and without: in code 70 of 100 of the rounds that were asked about kept all six words, and the first word behind them was right in 58 of 100.

## Draft verification

The target draws its own word at every place, with the dice of that place. The guesses that equal those words stay. The first word that differs is the target's and ends the round; if all match, the target's word behind the last guess comes as an extra. So a chat gets exactly the words that the target alone would have drawn.
