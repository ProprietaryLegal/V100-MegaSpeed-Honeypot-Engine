# Qwen4-35B-A3B on Volta

To run it on four cards, see [Qwen4 on four V100s](qwen4-run.md). This page explains the model for those who work on its code.

**One card fits if the word-group table stays in host RAM.** Below is the text target of [RadixArk b5e5f103](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4/tree/b5e5f103d0413640b83981af5b9cb932fd0e6d53). The picture encoder and MTP are left out here. A drafter is optional. Sources for the math are the checkpoint configuration and buffers, and Transformers 5.27.1, `models/qwen4_moe/modeling_qwen4_moe.py` lines 385–754, 796–993 and 1041–1684. See [door shapes and arithmetic](qwen4-doors.def).

## One token

UPSTREAM dimensions below. Start with four copies of the 2,048-wide embedding. Do **(Delta, Delta, Delta, indexed) × 10**, in order. The config calls every fourth layer “full_attention”. Every layer reads the four streams, runs its attention, injects the result, reads again with fresh weights, runs the experts and injects again. Just **before layer 2** (index 1) add PLE. After layer 40 read once more without injection and project through the separate 248,320-row head. No final norm, bias, logit multiplier or cap. Greedy uses the lowest ID on ties. Token 248044 bounds n-grams. Generation stops on 248046 or 248044.

* **Read and inject.** Unless stated otherwise RMS means `x(1+w)/sqrt(mean(x²)+1e-6)`. Normalize each stream separately. Flatten as x. Compute `m = sigmoid(up SiLU(down x / 4))` through rank 256. Feed the mean of the four streams of `m*x` to the block. Add the block output times `2 sigmoid(inject x / 4)` to each original stream with its own scalar.
* **PLE.** XOR current and preceding IDs times 23703573157769, 20109073645365 respectively. For trigrams XOR in the second preceding ID times 8052911324071. Pad missing history and history across EOS with 248044. Take eight 128-wide rows per hash. Moduli in checkpoint order are 10,000,000 plus [19,79,103,121,139,141,169,189,223,229,247,253,261,271,303,339]. Add the sum of earlier moduli to each remainder. Concatenate bigrams first. For each stream take d = dot of normalized projected key and normalized stream divided by √2048. Multiply the common projected value by `sigmoid(sign(d) sqrt(max(abs(d),1e-6)))`. Add this product and SiLU of its normalized depthwise convolution at lags 9,6,3,0.
* **Delta.** Project Q,K,V,z,b,a. Depthwise convolve raw QKV at lags 3,2,1,0 then SiLU. Each of 16 Q/K heads serves two consecutive V heads, all width 128. Divide q and k separately by `sqrt(sum(x²)+1e-6)`. For each V head scale S by `exp(-exp(A_log) softplus(a+dt_bias))`, then add `outer(k, sigmoid(b)(v-kᵀS))`. Read `qᵀS/√128`, RMS with **w** alone, multiply by sigmoid(z), then project out.
* **Indexed.** Sixteen [Q,gate] heads share two KV heads in groups of eight, width 256. RMS and rotate Q,K. The index projects four queries and one key of width 128. RMS and rotate each query. Average four raw keys before RMS and rotation at their first position. Both rotations pair i with i+32 for i=0…31 at angle `position × 10000000^(-i/32)`. Text has equal time, height and width positions (11,11,10). Rank complete groups by the sum of four rectified query-key dots divided by √128. Keep up to 512 groups, earlier first on ties, plus all 0–3 causal tail tokens. Visit in position order through 16-row pages. Apply `softmax(QKᵀ/16)V`, multiply by sigmoid(gate), project out.
* **Experts.** FP32 softmax over 256, keep the largest eight (lower ID on ties) and divide by their sum. Each does `down(SiLU(gate x) * up x)` of width 512. Add to their weighted sum one shared expert of the same size times the sigmoid of its own scalar projection.

## State and space

ESTIMATE from these shapes. Each boundary holds 30 FP32 matrices of shape [32,128,128] and 30 FP16 tails [3,8192], one FP16 PLE tail [9,8192] and ten FP16 index tails [3,128]. That is **64,544,256 bytes** plus two host IDs. Start empty with zero histories. Keep the incoming boundary and one result per input, up to eight. The next order's `from` selects the accepted boundary including the anchor. Cancellation before completion leaves the incoming boundary intact. Overwrite rejected KV and index entries as their positions recur. Copy the prompt boundary separately on `Save::Prompt`. Restore it on `Start::Slot { from_copy: true }` at the saved count, with the matching pages. Copy a fork's partial KV page and its complete index groups. A branch in another slot also needs a named source snapshot. Page hits alone cannot resume state.

UPSTREAM BF16 becomes FP16 row-major, including both word matrices, routers, shared experts, norms and all projections outside routed experts. The 128 PLE shards in numeric order form one **20,480,458,752-byte** host file, E4M3FN × 0.005126953125. Send 2,048 bytes per row. Routed experts use [QPN2](formats.md) panels for the Apache `skinny_moe_nvfp4` non-Vec4 path. Within each layer store gate then up for each expert, codes before scales, then down in the same expert order. Each group of 16 E2M1 values uses one E4M3FN scale and its projection's FP32 `weight_scale_2`. Gate/up globals match pairwise. No activation quantization. On two or four cards split gate/up rows and down columns into stripes of width 256 or 128. Only rank zero contributes the shared expert. Split ranks exchange FP32 expert contributions and compare FP32 greedy scores. Sampled draws gather half scores.

## Serving

* Set `--chats 1` through `--chats 8`. The desk can issue several writers together. Each keeps its own state, PLE history, pages and answer. On four cards the rows of up to eight chats, sixteen at most, go through one launch, and a row has the same bits as alone. On one card the chats' steps use the same work buffers in turn.
* `--drafts 0` through `--drafts 7` sets how many words a round may guess. Without it the number depends on cards and chats, as measured; a pack with a drafter guesses up to seven. Stop at the first mismatch, return the correction with its log probability and use the state after the accepted prefix on the next order. A long read retains just the last boundary. The desk takes the latest available boundary at or before the page hit. It can fork a live writer’s saved prompt into another slot, including its partial page and PLE history. A missing snapshot costs replay. There is no disk restore.
* Temperature, top-p, top-k, seed, penalties, bias, masks and log probabilities use the shared draw path. The tokenizer has 248,077 IDs. Never sample head padding. The chat form selects Qwen’s XML tool grammar or a constrained final answer. With thinking on, final-answer constraints begin after the closing think tag.
* Qwen chat accepts thinking settings, tool definitions, prior calls and results. Automatic calls stream as name, JSON arguments and end once the complete XML call validates. Malformed calls remain text.
* The IncoAI DFlash 2 checkpoint has five 2,048-wide taps and 5,120 bytes of KV per token. Sized doors take the hidden width, Q and KV head counts, RMS epsilon and vocabulary sizes. The dense tap projection consumes FP16 weights. Run `./build.sh "$out" run -p qwen4 --example draft-fit -- "$DRAFTER"` to check the buffers. A pack with it uses its proposals.

## One verification round

ESTIMATE by counting CUDA launches for one greedy chain of 1–8 tokens. An ordinary layer uses two five-launch mixers, two projections, three recurrent or four attention launches, one router, three routed-expert launches and two shared-expert launches. That makes 21 or 22. The gain shares the gate launch. A winning slot is its own expert group. The next mixer injects the previous result during its first read. The PLE boundary still needs a separate injection.

On one card the total is 863 including expansion, four lexical launches, final read and head. Two cards add 40 sums and one winner exchange. On four cards all half layers between two layers of heads are one program (`kernels/round/qwen_layers.cu`), with the sums in it; the heads' half layers have a launch each, and one finds the winner.

Each rank computes attention and state in full. Routed projections split the 512 intermediate units across ranks. Each stripe reduces its eight contributions in pairs. The exchange adds FP32 stripes in rank order before the shared branch. Greedy selection compares FP32 scores and global word numbers. Draws gather the entire padded half score matrix and mask padding. All three use alternating mail banks with a generation alongside each 32-bit payload. This preserves even the low bit. After the routed sends and before polling, the same CUDA program issues L2 prefetches for the gate and up matrices of the shared expert. The status at the end of the answer exposes peer timeouts.

## Capacity

What the program's own plan gives on four cards without the drafter, in tokens of all chats together. `honeypot check PACK --room BYTES --pass P --chats N` prints it for yours.

| Free on each card | Read at once | One chat | Four chats | Eight chats |
|---|---:|---:|---:|---:|
| 16,144 MiB | 256 | 605,792 | 583,312 | 553,328 |
| 16,144 MiB | 4,096 | 361,504 | 344,800 | 322,512 |
| 32,494 MiB | 4,096 | 1,048,576 | 1,048,576 | 1,048,576 |

All chats draw from the same 65,536 pages of 16 tokens at most. The PLE table (20 GB) lies once in the computer's memory. One chat of 230,400 tokens at a pass of 4,096 plans 14,359,366,400 bytes of each of four cards, and 31,083,830,528 of a single one. The start also needs that much to be free. See [commands and test conditions](../crates/qwen4/README.md).
