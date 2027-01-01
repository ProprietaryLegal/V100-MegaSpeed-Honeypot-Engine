# V100 • GV100 hardware

[Boards](#boards-and-clocks) · [SM](#one-sm) · [Cycles](#dependent-instructions) · [Tensor cores](#tensor-cores) · [Caches](#cache-map) · [HBM2](#hbm2) · [TLBs](#address-translation) · [Copies](#copies-and-hardware-queues) · [CUDA recipes](kernels.md)

[Board and paper keys](sources/architecture/INDEX.md) · [CUDA manual keys](sources/kernels/INDEX.md) · [PLI records](sources/kernels/INDEX.md#pli). Page numbers printed in the source. Cycles are GPU clocks unless stated. GB/s is decimal.

## Boards and clocks

**MAKER** [DS p. 1](sources/architecture/INDEX.md#ds), [P tables 1–2](sources/architecture/INDEX.md#p), [PS pp. 3–4](sources/architecture/INDEX.md#ps), WP table 1. Peaks per card. **MEASURED** entries marked * are device reports [ESC](sources/architecture/INDEX.md#esc) and [UGA](sources/architecture/INDEX.md#uga). A dash means unverified.

| Model | HBM2 GB | Base / boost MHz | HBM MHz | GB/s | FP32 / FP64 / tensor TFLOP/s | Board W |
|---|---:|---:|---:|---:|---:|---:|
| V100 SXM2 | 16 | — / 1,530 | 877 nominal [BP §11.2.1] | 900 | 15.7 / 7.8 / 125 | 300 |
| V100 SXM2 | 32 | — / 1,530* | 877* | 900 | 15.7 / 7.8 / 125 | 300 |
| V100 PCIe | 16 | 1,245 / 1,380 | 877 | 900 | 14 / 7 / 112 | 250 |
| V100 PCIe | 32 | 1,230 / 1,380 | 877 | 900 | 14 / 7 / 112 | 250 |
| V100S PCIe | 32 | 1,267 / 1,597 | 1,107 | 1,134 | 16.4 / 8.2 / 130 | 250 |

**MAKER** [DG §1.3, DW §2.1](sources/architecture/INDEX.md#dg). DGX Station shipped with four V100-DGXS-16GB or four V100-DGXS-32GB. DW gives 900 GB/s, 80 SMs, 125 tensor TFLOP/s and four NVLink connections (200 GB/s bidirectional per GPU) for the 32 GB system. Server SXM2 has up to six links (300 GB/s) [WP §NVLink]. PCIe boards use PCIe Gen3 [DS p. 1]. Verify actual links before sizing peer transfers.

**DGXS power.** **MAKER** [DW §2.3] describes a water block on each GPU. **MEASURED** [DGP](sources/architecture/INDEX.md#dgp), one 2019 DGX Station snapshot, driver 410.129. All four 32 GB boards reported a 300 W limit. The 16 GB limit remains unverified.

**FHHL.** **MAKER** [Lenovo p. 2](sources/architecture/INDEX.md#lenovo) confirms the 16 GB PCIe option. **MEASURED** [Wang, cards](sources/architecture/INDEX.md#wang) observed 937 MHz application clock, 1,290 MHz reported maximum, 810 MHz HBM and a fixed 150 W cap on the half-length card. **ESTIMATE** 810 MHz × 2 × 4,096 / 8 = 829.44 GB/s, assuming the full bus [FHHL lead]. Keep this board separate from the 250 W PCIe versions.

**MEASURED** Wang's V100S application clock was 1,245 MHz. Use PS's 1,267 MHz for the specified base. An application setting can differ from base. Profile at the observed clock.

### Power states and temperature

- **MAKER** [P tables 4–5 and p. 6]. V100 PCIe ambient 0–45 °C. GPU qualification 80 °C, maximum operating 83 °C, HBM maximum 85 °C, GPU slowdown 87 °C, shutdown 90 °C. Max-P uses the 250 W budget. Max-Q is a workload-dependent lower cap.
- **MAKER** [PS pp. 3–6]. V100S allows 100–250 W, reference Max-Q 180 W. Ambient 0–45 °C. No chip trip points given there.
- **MEASURED** [Thermal](sources/architecture/INDEX.md#thermal), one SXM2 32 GB adapter installation, undated. Reported GPU/HBM maxima 83/85 °C and slowdown/shutdown 87/90 °C. Verify each firmware's limits.
- **MAKER** [SMI](sources/architecture/INDEX.md#smi). P0 is the highest performance state, P12 the lowest defined. States available vary. Read actual SM and memory clocks, power limit, temperatures and clocks event reasons together. Boost is a ceiling. Power capping, idle and thermal slowdown have separate indicators.

## One SM

**MAKER** [WP pp. 8–13, tables 1–2](sources/architecture/INDEX.md#wp). Full GV100 has six graphics processing clusters (GPCs), seven texture processing clusters (TPCs) per GPC and two SMs per TPC. V100 enables 40 TPCs, 80 SMs, 5,120 FP32, 5,120 INT32, 2,560 FP64, 640 tensor and 320 texture units. **ESTIMATE** 6 × 7 × 2 = 84 possible SMs. All six GPCs must contribute because five hold at most 35 TPCs. Never assume which two TPCs are disabled.

**MAKER** [WP table 1]. 21.1 billion transistors, 815 mm², 12 nm FFN.

**MAKER** [WP fig. 5, VT §§1.4.1–2, PG §19.6 and table 4]. Per-clock arithmetic rates below count results. One fused multiply-add gives one result and counts as two FLOPs.

| Resource | Each of four partitions | Whole SM | Peak per SM clock |
|---|---:|---:|---|
| Scheduler and dispatch | One each | Four each | Up to four independent warp instructions issued |
| FP32 / INT32 | 16 / 16 | 64 / 64 | 64 FP32 adds, multiplies or FMAs and 64 integer adds on separate paths |
| Packed half | — | Packed pairs | 128 FP16 results for packed add, multiply or FMA |
| FP64 | 8 | 32 | 32 adds, multiplies or FMAs |
| Tensor | 2 | 8 | 512 FP16 products accumulated, 1,024 FLOPs |
| Special function | One SFU group in fig. 5 | 16 units [PG §19.6.1] | 16 FP32 reciprocal, reciprocal square root, log2 or exp2 results |
| Load/store | 8 | 32 | **ESTIMATE** 32 × 4 B = 128 B of scalar words. See measured L1 and shared rates below. |
| Registers | 16,384 × 32 bits | 65,536 × 32 bits | 256 KiB per SM |
| Texture | Shared | 4 | Format and filtering dependent |

**MAKER** [VT §1.4.1]. A scheduler owns its warps, issues one ready instruction per cycle and takes two cycles to pass a warp through 16 FP32 lanes. Four warps with four independent operations each can hide a four-cycle FMA dependency. Interleave next-tile address calculations with math. Use more outstanding work for memory.

**MEASURED** [J §§2.1–2.2](sources/architecture/INDEX.md#j), V100 PCIe, 2018. Warp index modulo four predicted scheduler contention. Avoid putting all the work on warps 0 and 4. No dual dispatch was observed within one partition.

**MAKER** [PG table 24, VT §1.4.1.3]. At most 32 blocks, 64 warps or 2,048 threads per SM, 32 threads per warp, 1,024 threads per block and 255 registers per thread. **ESTIMATE** 80 × 64 = 5,120 resident warps chip-wide before resource limits.

**MEASURED** [J pp. 6–9, 13 and §3.5]. Two 64-bit register banks, selected by register index parity. Three fresh same-parity 32-bit FFMA inputs conflict. Operand reuse can spare a read. Remapping plus reuse raised the paper's 128-thread inner loop from 132.05 to 152.43 GFLOP/s per SM with CUDA 9. Inspect `.reuse` and spills before changing the tile.

## Dependent instructions

**MEASURED** [J tables 4.1–2, JT table 4.1](sources/architecture/INDEX.md#j). V100 PCIe at up to 1,380 MHz, April 2018. Producer-to-consumer delays in cycles. The authors varied stalls or subtracted a known dependent instruction. Power and repetitions unspecified. These numbers do not predict throughput.

| Cycles | SASS |
|---:|---|
| 4 | IADD3, SHF, LOP3, SEL, MOV, FADD, FFMA, FMUL, ISETP, FSET, FSETP |
| 5 | IMAD, FMNMX, DSET, DSETP |
| 6 | HADD2, HMUL2, HFMA2 |
| 8 | DADD, DMUL, DFMA |
| ≈10 | POPC |
| ≈14 | FLO, BREV, MUFU |

**MEASURED** [Bristol appendix A](sources/architecture/INDEX.md#bristol). Single-thread V100 chains, CUDA 9. Square root took 60 cycles, division 132 and up to 288 for exceptional ranges. Fast math gave 15 and 4 in that test. Those are compiled expressions. A reciprocal multiply or special-case path can change the instruction sequence.

**MEASURED** [J §4.2]. Atomic followed by same-location load, subtracting the load. Costs depend on contention and the operation. Reduce within a warp before a hot global update.

| Contending lanes | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---:|---:|---:|---:|---:|---:|
| Shared, cycles | 6 | 7 | 11 | 18 | 24 | 66 |
| Global, cycles | 36 | 31 | 32 | 41 | 58 | 76 |

## Tensor cores

**MAKER** [WP pp. 14–16, VT §1.4.2, PTX §9.7.14.5]. One tensor core forms a 4 × 4 × 4 update `D = A × B + C` each clock. A and B are half. Accumulation/output may use FP16 or FP32. **ESTIMATE** 4³ = 64 FMAs per core × 8 cores × 80 SMs × 2 FLOPs × 1.53 GHz = 125.34 TFLOP/s.

**MEASURED** [J listing 4.1, figs. 4.2–7, PLI assembler](sources/kernels/INDEX.md#asm). One warp's PTX `mma.sync.m8n8k4` computes four independent products. FP32 accumulation lowers to four `HMMA.884` steps, packed FP16 to two. For FP32 WMMA 16 × 16 × 16, Jia saw four sets of four steps. **ESTIMATE** 4 × 8 × 8 × 4 = 1,024 FMAs per PTX instruction, hence 256 per FP32 step or 512 per packed step averaged over the set. At 512 FMAs/SM/clock that is two FP32 steps or one packed step per SM clock at peak. Dependency latency needs a separate measurement.

**MEASURED** [R fig. 9](sources/architecture/INDEX.md#r), Titan V, 2019. A full 16 × 16 × 16 WMMA sequence took 54 cycles with float accumulation and 64 with half. Fewer steps did not win this test. Use these as Volta comparison points only. A V100 dependency chain still needs timing.

**MEASURED** [F §4, Li table III](sources/architecture/INDEX.md#f). V100 tests support subnormal inputs and outputs. Four exact half products align with the accumulator to the largest magnitude. Additions truncate, with two high carry bits and no extra low fraction bits. Normalization waits for the group. Final half conversion rounds to nearest, ties even. A small positive change can even decrease a result. **MAKER** [PTX §9.7.14, mma]. Accumulation order, rounding and subnormal handling are unspecified. Keep the same reduction order and test difficult rows.

**MEASURED** here on 29 December 2026 on a V100-SXM2 at 185 W, with [meters/tensor.cu](meters/tensor.cu). Cycles until a warp's next instruction of the same sort, by the warps on a processor:

| Instruction of a warp | 1 warp | 4 | 8 | 16 |
|---|---:|---:|---:|---:|
| `mma.sync.m8n8k4`, FP32 sums, each waits for the one before | 10.8 | 10.8 | 19.1 | 35.9 |
| the same, four chains beside each other | 9.5 | 9.5 | 16.3 | 32.6 |
| `mul.f16x2` | 2.3 | 2.3 | 4.1 | 8.0 |
| `lop3.b32` | 2.5 | 2.5 | 4.4 | 8.5 |

So each quarter of a processor begins a tensor instruction every 8.2 cycles and an integer or half2 one every 2. Codes of a few bits that become halves by four such instructions for each pair cost as much as the products themselves.

**MEASURED** [J table 5.3, M §performance](sources/architecture/INDEX.md#m). CUDA 9 cuBLAS, best sampled squares. Jia reports 83.03 / 87.42 tensor, 14.03 / 15.53 FP32 and 7.07 / 7.83 FP64 TFLOP/s on PCIe / SXM2. Markidis reached 83 tensor TFLOP/s at N = 8,192 and 1,380 MHz excluding input conversion. Use the explicit table for those runs. J §4.4's 90.2% claim cannot be recovered from 83.03 / 112.

## Cache map

**MEASURED** [J fig. 3.1, tables 3.1–4, §§3.1–5, table 5.3](sources/architecture/INDEX.md#j), checked against JT table 3.1. PCIe first, SXM2 second where paired. Latency is unloaded cycles. A dash means the work did not isolate the value.

| Path | Scope and capacity | Geometry | Cycles | Throughput in the test |
|---|---|---|---:|---|
| L0 instruction | Per scheduler, ≈12 KiB | 16 sets × 3 ways × 256 B | — | ≈2 cycles/instruction |
| L1 instruction | Per SM, 128 KiB | 32 sets × 8 ways × 512 B | — | ≈3.5 cycles/instruction |
| L1.5 instruction | Absent on Volta | Older architecture name | — | — |
| L2 instruction | Chip-wide, unified 6 MiB | Shares data L2 | — | ≈6–7 cycles/instruction |
| L1 data and texture | Per SM, nominal 32–128 KiB | Four sets reported, 32 B access, 128 B update, non-LRU | 28 | 150.56 / 160.85 GB/s per SM |
| Shared memory | Per SM, up to 96 KiB | 32 banks × 4 B | 19 uncontended | 151.76 / 168.39 GB/s per SM |
| L2 data | Chip-wide, 6,144 KiB | 16-way, physical, see sectors below | ≈193 | 2,155 / 2,321 GB/s per GPU |
| Constant L1 | Local to SM, 2 KiB detected | 8 sets × 4 ways × 64 B | ≈27 | Broadcast one address |
| Constant L1.5 | Shares instruction L1 capacity, ≥64 KiB detected | 256 B lines | ≈89 | Different addresses serialize |
| Constant L2 | Shared unified L2 | As above | ≈245 | Same broadcast test |

**MEASURED** [J figs. 3.3–7]. Instruction figures are inverse throughput from a warmed independent FFMA stream, read off a chart. They include issue stalls. There is no separate data L0 or data L1.5 in this experiment. Growing code evicted constants. **ESTIMATE** 12 KiB / 16 B = 768 SASS instructions per scheduler before accounting for set conflicts. Measure the hot path when unrolling.

**MEASURED** here on 31 December 2026 on a V100-SXM2-32GB at 185 W. Before each run of three programs of a DeepSeek layer every unit ran other straight code, up to 192 KB of it, so that nothing of theirs was left in any instruction cache. The first one then asked for its data at most 1.2 µs later, and the other two together took 2 to 3 µs longer, of about 200. Shorter program text is worth about 1 % of such a round at most.

**MAKER** [PG table 24, §19.6]. CUDA constant space is 64 KiB and the listed working set is 8 KiB per SM. **MEASURED** [J §3.4] probed a 2 KiB fast level. Use the manual for allocation and the smaller measured footprint for a hot broadcast table. [Prof §2.3.3](sources/kernels/INDEX.md#prof) uses generic TPC/GPC cache names across generations. Prefer the V100 eviction tests for the sharing seen by a kernel.

### Sectors, slices and atomics

- **MAKER** [Prof §§2.3.1, 2.3.3, BP §12.2.1]. Count 128 B L1 and L2 lines with four 32 B sectors. **MEASURED** J table 3.1 calls 32 B a line at L1 and 64 B at L2. Use NVIDIA's sector definitions for traffic and counters. Never bill a whole line for one sector. See also [L1, March 9](sources/architecture/INDEX.md#l1).
- **MEASURED** [J §§3.1–2]. L1 uses virtual addresses. Four lines were replaced first under pressure. L2 serves data, instructions and constants across SMs. A preceding `cudaMemcpy` can warm it. Exceed L2 and rotate arrays to time HBM.
- **MEASURED** [Jin table I, figs. 1–4 and 9](sources/architecture/INDEX.md#jin), V100, 1.38 GHz maximum, 2024. Across 32 profiler-visible L2 destinations, SM 24 saw 175–248 cycles, mean ≈212. A single SM reached ≈34 GB/s to one slice and a GPC ≈85 GB/s. Spread a hot table over many sectors.
- **MEASURED** here on 29 December 2026 on a V100-SXM2 16 GB, with [meters/slices.cu](meters/slices.cu). All 80 processors load 256 bytes at one address and 256 at another, at the same moment, for 8,192 distances of 256 bytes. A pair in one slice takes 6,100 to 6,340 cycles, any other pair about 3,230. 128 of the 8,192 places share a slice with the first, and they are a group under exclusive or. So there are 64 slices, each gives one 32 B sector a cycle, and the six bits of a slice's number are the parities of these address bits: {8, 12, 14}, {11, 13, 15}, {10, 12, 16, 17}, {11, 13, 18}, {12, 13, 16, 19} and {12, 16, 20}. Two pages of 2 MiB gave the same. Bits above 20 were not looked at. Bit 9 is in none: **256 bytes further is another slice, 512 bytes further is the same one again.** What every processor reads at once should lie 256 or 768 bytes apart, not 512.
- **ESTIMATE** 32 / 8 = four slices per memory partition, 6,144 / 32 = 192 KiB each if equal. **MEASURED** Jin grouped IDs 0, 4, 27 and 31 together in partition 0 by timing and selected addresses through per-slice traffic counters. The [FBP thread](sources/architecture/INDEX.md#fbp) uses different counter groupings. Do not equate every profiler instance with a physical slice.
- **MAKER** [Prof §2.3.1, PG §10.14]. L2 handles global atomics. Shared atomics stay in the block. Native `atomicAdd` includes FP32, FP64, half and half2 on Volta. Half2 guarantees atomicity per element. Combining both halves as one indivisible update requires a different protocol.

### L1 versus shared memory

**MAKER** [VT §1.4.3.2, PG §19.6.4]. One 128 KiB pool per SM. Shared options are 0, 8, 16, 32, 64 or 96 KiB. **ESTIMATE** subtract from 128 for nominal L1, respectively 128, 120, 112, 96, 64 and 32 KiB. **MEASURED** [J table 3.3]. For 0, 64 and 96 KiB shared, pointer chasing retained only 121, 57 and 25 KiB. The authors ruled out ECC.

Use `cudaFuncAttributePreferredSharedMemoryCarveout` and opt into large dynamic storage separately [kernel setup](kernels.md#occupancy-and-placement). Shared bandwidth **ESTIMATE** 32 banks × 4 B = 128 B/SM/clock with distinct banks. Same-word reads broadcast. Different words in one bank serialize [Prof §2.3.1].

**MEASURED** J table 3.2 reports 108.3 B/SM/clock L1 load, text 109.1. **ESTIMATE** table 5.3 gives 150.56 / 1.38 ≈ 109.1. Use about 109 for this stream. Jia's theoretical 32 load/store units × 8 B = 256 B/clock exceeds the 128 B/clock return path discussed in [L1](sources/architecture/INDEX.md#l1). Budget by delivered bytes. **MEASURED** [Bristol pp. 143–145](sources/architecture/INDEX.md#bristol) saw 5.3 TB/s aggregate L1 and 2.2 TB/s L2 with a different vector test.

## HBM2

**MAKER** [WP pp. 8, 21–22, VT §1.4.3.1]. Four stacks, four dies per stack in the 16 GB description, up to eight in the later 32 GB guide. Two 512-bit controllers per stack. **ESTIMATE** 8 × 512 = 4,096 bits. [DRAM §2 and SK slide 11](sources/architecture/INDEX.md#dram) distinguish 8 × 128-bit channels per stack from 16 × 64-bit pseudochannels. Across four stacks that gives 32 channels or 64 half-width paths.

**MAKER** [DRAM §§1–2.3](sources/architecture/INDEX.md#dram). NVIDIA's HBM2 model uses a 1 KiB activated row, 32 B transfers and bank groups. A bank's column spacing can exceed one bus burst. Interleave independent rows across banks to keep data moving. This is a DRAM design model. There is no verified GV100 stride-to-bank rule here.

**ESTIMATE** decimal peak = MHz × 2 transfers × 4,096 / 8 / 1,000. At the reported 877 MHz this is 898.05 GB/s [BP §11.2.1], at 877.5 MHz 898.56 and at 1,107 MHz 1,133.57. The data sheets round to 900 and 1,134.

### Whole lines, not halves of them

**MEASURED** here on 29 December 2026 on a V100-SXM2 at 877 MHz memory and 185 W, with [meters/lines.cu](meters/lines.cu). Every warp reads a stretch of its own with `__ldcs`, 512 bytes an instruction, in one piece or in several that lie far from each other, and always has the same number of KB on their way. GB/s:

| On their way | Pieces of 512 B | 256 | 128 | 64 | 32 |
|---|---:|---:|---:|---:|---:|
| the next instruction asks for what lies behind each piece, 1,280 KB in all | 828 | 815 | 818 | 758 | 610 |
| the same, 7,680 KB | 834 | 836 | 831 | 700 | 435 |
| nobody asks for a piece's neighbours at about that time, 1,280 KB | 914 | 918 | 902 | 733 | 258 |
| the same, 5,120 KB | 837 | 836 | 831 | 682 | 244 |

The third row is up to 5 % too high: some of the 128 MB are still in the second cache from the lap before. A line of 128 bytes asked for in two halves at different times costs a sixth to a third of the speed, in four quarters two thirds. **Ask for all 128 bytes of a line at once, or right behind each other,** and lay codes out so that this is easy. More than about 2.5 MB on their way in the whole card gains nothing.

### Delivered GB/s

**MEASURED** except for the first row. GB/s counts payload read plus payload written [BP §11.2.2]. Copying N bytes counts 2N. A dash means no separate test. Power or repeat count unknown unless given.

| Work and source | Read | Write | Copy or mixed |
|---|---:|---:|---:|
| **MAKER** DS, standard V100, single shared bus limit | 900 | 900 | 900 total |
| [Bristol fig. 4.3](sources/architecture/INDEX.md#bristol), 2019, 16 GiB V100, 1.53 GHz boost, CUDA 9, approximate bars | ≈890–900 | ≈890–900 | ≈810 read/write, ≈850 triad |
| [E, Hardware](sources/architecture/INDEX.md#e), PCIe 16 GB, CUDA 10 | ≈880 | — | ≈820 scale |
| J figs. 3.10–11, table 3.1, PCIe 16 GB, 877 MHz | — | — | ≈750 copy |
| [Wang, cards](sources/architecture/INDEX.md#wang), 2026-08-23, CUDA Samples 12.0.140, local-copy diagonal | — | — | PCIe 32 GB ×6 mean 804.21, V100S 1,017.25, FHHL 748.68 |
| [Skinny](sources/architecture/INDEX.md#skinny), August 2026, SXM2 16 GB, matched run | 879 | — | 822 copy |
| [PLI](sources/kernels/INDEX.md#pli), December 2026, SXM2 32 GB, 190 W, ECC on, 15 trials, 877.5 MHz | 868.4 | — | 818.6 copy |
| Same card and run, 1,053 MHz HBM, outside stock spec | 1,039.2 | — | 976.6 copy |

**MEASURED** Wang observed 190 W and 250 W settings on the full-length boards at different times. The article does not identify the cap during the copy. Only FHHL was fixed at 150 W.

**ESTIMATE** J labels 900 and 750 GiB/s in table 3.1 but plots GB/s. 750 / 900 ≈ 83.3%, its stated ratio, and 900 GB/s ≈ 838 GiB/s. Use the graph's decimal scale. Pure writes approach the top of Bristol's chart. The plot cannot resolve an exact ceiling. **MEASURED** Bristol table 4.5 gives 391–413 GB/s on its random tests. Use a random test to budget a gather.

**MAKER** [WP p. 22, P p. 1 and table 3, PS table 3, BP p. 33 n. 2]. HBM2 has dedicated sideband ECC, enabled by default on the PCIe boards. DRAM corrects single-bit errors and detects double-bit errors. The interface detects single, double and odd-bit errors and repeats a failed transfer. Each 32 B datum has 32 check bits transferred in parallel. ECC preserves the advertised capacity and streaming bandwidth. Scattered writes can incur extra traffic. Registers, L1 and L2 also have ECC. **MEASURED** [PLI] one card failed in the raised-clock group. The higher clock failed the stability test.

## Address translation

| Observation | MEASURED on V100 | Consequence |
|---|---|---|
| First-level TLB | J §3.8, 2 MiB entries, 32 MiB reach | Reuse pages before scattering to many slabs. |
| Second-level TLB | J table 3.1 and [Lutz §3.4.2](sources/architecture/INDEX.md#lutz), ≈8 GiB reach with 32 MiB groupings | Lutz proposes 16 adjacent 2 MiB pages coalesced. Never force 32 MiB allocator alignment from this alone. |
| L1 hit / L2 hit / DRAM with translation / cold data and translation | J fig. 3.2, PCIe, 28 / 193 / 375 / 1,029 cycles | **ESTIMATE** last two differ by 654 cycles with cold data. Several misses contribute. |
| Device pointer chase bypassing L1 | Lutz fig. 7, POWER9 and V100, 16/32/64 MiB strides, 151.9 ± 4.8 ns hit and 226.7 ± 4.8 ns miss | **ESTIMATE** 226.7 − 151.9 = 74.8 ns incremental mean for that sweep. |
| Host memory on that NVLink system | Lutz fig. 7, 2 MiB host pages, 449.7, 532.9 and 3,186.4 ns plateaus | The intermediate translation layer is conjectural. Do not transfer these times to PCIe. |

**MEASURED** J §5.3 reports 391 PCIe and 405 SXM2 DRAM cycles. Bristol fig. 4.4 independently found 406 at the higher boost. **ESTIMATE** 391 / 1.38 = 283 ns and 405 / 1.53 = 265 ns. J prints 28.3 and 26.5 ns, ten times too small.

**MAKER** [UM2](sources/architecture/INDEX.md#um2) uses 2 MB GPU pages. [UVM](sources/architecture/INDEX.md#uvm) illustrates variable migration sizes with 64 KB OS pages on POWER. Host pages, migration batches, translation reach and the driver's mapping granularity are different quantities. Query `cuMemGetAllocationGranularity` for the allocation [DA §6.14].

## Copies and hardware queues

- **MEASURED** [ESC], 2024 course, SXM2 32 GB under CUDA 11.4 reported six copy engines. [UGA], 2025, PCIe 16/32 and V100S 32 under 12.8 each reported seven. Both the platform and runtime differ. Query `asyncEngineCount` on the serving host.
- **MAKER** [WP p. 23, PG §§6.2.8.3–4, BP §12.1.2]. Volta copy engines can fault pages in. With pinned host buffers, independent non-default streams and concurrent bidirectional support, one H→D, one D→H and a kernel can overlap. Intra-device copies can overlap other work. Engine count guarantees no particular number of simultaneous same-direction or peer transfers.
- **MAKER** [PG tables 24, 27]. Up to 128 resident grids per device. `CUDA_DEVICE_MAX_CONNECTIONS` sets 1–32 host work queues per GPU, default 8. The separate copy setting starts at capability 8.0. **Engine rule** [DESIGN §Rules 1–6](../DESIGN.md). Never more queues than channels, and all functions warm before a queue waits. **MEASURED**, one V100, driver 580, 2026-12-29: with 8 channels none of 16 queues held up another; with 4, some of 8 queues did. A context took 0.10, 0.17, 0.26 and 0.58 s with 4, 8, 16 and 32 channels, and the driver makes one context after the other. Streams can share a channel. Do not assume separate queues make a polling pair safe.

## Not known, and how to find out

- **Board details.** Match the installed part and firmware to OEM records for FHHL, DGXS, SXM2 base clocks, allowable power ranges and all unverified trip points. Read the limits under load without changing them.
- **Cache geometry.** Sweep congruent offsets with dependent loads and controlled instruction footprints for L1 ways, fetch latency and constant bandwidth. Separate broadcast from divergent addresses.
- **Slice and bank mapping.** Sweep address pairs under per-instance counters and compare hot-row, alternating-row and random timing across allocations. The slices are known up to address bit 20, see above. The bank count per fitted die and the penalty of a row are not.
- **Remaining latencies.** Time dependent chains with SASS checked and independent chains as a control for HMMA, conversions, shuffles and barriers. Turing results in Yan and newer chips in Sun cannot fill these cells.
- **Overlap and reach.** Compare one-way, opposite-way and peer copies beside compute. Repeat Lutz's stride sweep on actual host, device and mapped pages. Record driver, ECC state, clocks, power, board and distributions.
