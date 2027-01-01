# V100 memory clock

The engine leaves clocks and power limits to the operator. The settings below are those of one trial.

**Twelve V100s were tried at 877.5 and 1,053 MHz, with limits of 185 and 200 W.** One card lost three pages above stock. PLI measured **+19.67% read bandwidth** on one card, with **6.56–9.15% less time** in three projection tests. There is no isolated PLI whole-server percentage. [Board record](sources/memory-clock/INDEX.md#trial-power-limits) · [Trials](sources/memory-clock/INDEX.md#paired-trials-on-one-v100) · [Failures](sources/memory-clock/INDEX.md#error-record)

[Boards](#boards-and-power-in-the-trial) · [HBM2](#what-is-in-the-package) · [Driver](#what-the-driver-can-set) · [PLL](#how-the-live-change-works) · [Speed](#what-gets-faster) · [Other cards](#what-other-owners-measured) · [Errors](#when-to-stop) · [Test](#how-to-catch-a-wrong-bit) · [Sources and hashes](sources/memory-clock/INDEX.md)

## Boards and power in the trial

**MEASURED · PLI, twelve V100-SXM2-32GB, DeepSeek V4.1 Flash 1214, 27 December 2026.** Each card has 2,706 samples including idle time. [Map](sources/memory-clock/INDEX.md#board-map-at-the-clock-trial) · [Limits](sources/memory-clock/INDEX.md#trial-power-limits) · [Benchmark, hardware table](sources/memory-clock/INDEX.md#december-27-board-samples-and-deepseek-results)

| Four cards | HBM MHz | Limit per GPU | Observed SM MHz | Hottest GPU | Highest sampled draw |
|---|---:|---:|---:|---:|---:|
| Raised | 1,053 | 185 W | 1,147–1,530 | 49 °C | 235.97 W |
| Stock | 877.5 | 185 W | 1,005–1,530 | 63 °C | 284.06 W |
| Raised | 1,053 | 200 W | 1,012–1,530 | 56 °C | 308.54 W |

No imposed core ceiling. A power limit does not bound every sample. Compare kernels on the same card at the same sustained clocks. Recheck identity after enumeration changes.

## What is in the package

**MAKER ·** [NVIDIA Volta whitepaper pp. 8, 21–22](sources/memory-clock/INDEX.md#tesla-v100-gpu-architecture), [PCIe brief pp. 1, 3–5](sources/memory-clock/INDEX.md#tesla-v100-pcie-product-brief), [JEDEC synopsis](sources/memory-clock/INDEX.md#high-bandwidth-memory-dram) and [JESD235D pp. 1–4](sources/memory-clock/INDEX.md#high-bandwidth-memory-dram-hbm1-hbm2-preview).

- Four HBM2 stacks share the GPU package. Two 512-bit GV100 memory controllers per stack give eight controllers and 4,096 data bits. Each stack has eight independent 128-bit DDR channels. HBM2 splits each channel into two 64-bit pseudo-channels. **ESTIMATE** · 4 × 8 = 32 channels, 64 pseudo-channels. Neither count is the count of PLLs.
- NVIDIA names Samsung for the original 16 GB board, four DRAM dies per stack. **ESTIMATE** · 4 × 4 = 16 DRAM dies. For 32 GB, four 8 GB stacks are required. With 8 Gb dies, 4 × 8 = 32 DRAM dies, excluding logic dies. [Samsung’s 8 GB Aquabolt](sources/memory-clock/INDEX.md#aquabolt-8-gb-hbm2) uses eight such dies. This does not identify every board’s part.
- **MEASURED** · [V100 overclocking handbook, hardware comparison](sources/memory-clock/INDEX.md#v100-超频研究手册) read firmware vendor codes identifying Samsung on 16 Dell C4140 SXM2-32GB modules (board 0110) and SK hynix on four 32 GB controls (0310). Different boards, timing selection and hosts. A seller’s model name cannot establish the maker or margin. [SK hynix, HBM2 generation](sources/memory-clock/INDEX.md)
- **MAKER** · JESD235D gives separate 1.2 V core and 1.2 V I/O supplies. Samsung specifies 2.4 Gb/s per pin at 1.2 V for Aquabolt. A GPU core voltage reading says nothing about the HBM rail. PLI left voltage alone.
- **MAKER** · PCIe Table 5 gives 80 °C GPU qualification, 83 °C GPU maximum operating, 85 °C HBM maximum operating, 87 °C GPU slowdown and 90 °C GPU shutdown. These are PCIe specifications. **MEASURED** · [PCIe field log](sources/memory-clock/INDEX.md#tesla-v100-sw-thermal-slowdown-active) shows slowdown with GPU 89 °C and HBM 91 °C. Our earlier stops are 80 °C GPU or 83 °C HBM. [PLI procedure](sources/memory-clock/INDEX.md#v100-memory-clock--readme)

### Refresh and error correction

**MAKER** · [JESD235D §§6.3.2.5–6](sources/memory-clock/INDEX.md#high-bandwidth-memory-dram-hbm1-hbm2-preview) distinguishes all-bank refresh, single-bank refresh and self-refresh. The controller owes refresh every `tREFI` on average. Postponing eight all-bank commands can separate consecutive refreshes by 9 × tREFI. The bank is unavailable for the relevant refresh time. [Olgun et al., §2](sources/memory-clock/INDEX.md#read-disturbance-in-high-bandwidth-memory) use 3.9 µs and an example 32 ms refresh window. **ESTIMATE** · 9 × 3.9 = 35.1 µs. No measured GV100 refresh setting follows from that example.

**ESTIMATE** · If a timing remains at the same number of memory cycles, 877.5 / 1,053 = 5/6 of the original time remains. This tightens access timings by 16.7%. An unchanged refresh interval in those same cycles would refresh **more** often. Its clock source and encoding matter. [V100 overclocking handbook, timing readbacks](sources/memory-clock/INDEX.md#v100-超频研究手册) found eight unchanged timing groups. [170tune §7](sources/memory-clock/INDEX.md#understanding-hbm-timing) describes a different chip. Leave refresh alone.

**MAKER** · PCIe ships with ECC on. The interface checks transfers and can retry. Stored data uses single-error correction and double-error detection, eight check bits per eight data bytes. Dedicated sideband storage avoids the GDDR-style capacity and nominal bandwidth deduction. Do not subtract another ECC percentage from HBM bandwidth. [PCIe p. 1](sources/memory-clock/INDEX.md#tesla-v100-pcie-product-brief) · [Volta p. 22](sources/memory-clock/INDEX.md#tesla-v100-gpu-architecture)

**MEASURED** · [Sullivan et al., §§3–4](sources/memory-clock/INDEX.md#characterizing-and-mitigating-soft-errors-in-gpu-dram) found multi-bit faults under irradiation. [Oles et al., Summit](sources/memory-clock/INDEX.md#understanding-gpu-memory-corruption-at-extreme-scale) counted 295 double-bit errors across 27,756 V100s from January 2020 to May 2022. A fault can occur without a clock change. Neither study estimates an overclock failure rate.

**MEASURED on FPGA hardware** · [Kwon et al., conclusions](sources/memory-clock/INDEX.md#temperature-estimation-of-hbm2-channels-with-tail-distribution-of-retention-errors-in-fpga-hbm2-platform) inferred up to 2 °C channel spread at a 70 °C logic die from retention errors. [Nabavi Larimi et al., pp. 1–3](sources/memory-clock/INDEX.md#understanding-power-consumption-and-reliability-of-high-bandwidth-memory-with-voltage-underscaling) saw no flips down to 0.98 V on their VCU128 setup and first flips at 0.97 V. Neither is a V100 operating limit.

### Stock clocks and theoretical bandwidth

**ESTIMATE** · Decimal GB/s = MHz × 2 transfers × 4,096 bits ÷ 8 ÷ 1,000. Use the physical clock once. A tool showing 877 MHz rounds or drops the fraction. The table uses [FBR’s SKU map](sources/memory-clock/INDEX.md#gv100-clock-agent--source-extracts-licence-and-notice), cross-checked against [NVIDIA PCIe Table 2](sources/memory-clock/INDEX.md#tesla-v100-pcie-product-brief) and [V100/V100S data sheet p. 1](sources/memory-clock/INDEX.md#v100-tensor-core-gpu).

| Board | NDIV | HBM MHz | Gb/s per pin | GB/s calculated | Evidence |
|---|---:|---:|---:|---:|---|
| FHHL 16 GB | 60 | 810 | 1.620 | 829.440 | FBR default, no local sample |
| PCIe, SXM2, DGXS 16/32 GB, ordinary SXM3 32 GB, DGX1-V | 65 | 877.5 | 1.755 | 898.560 | MAKER 900 GB/s for PCIe/SXM2, MEASURED on our SXM2. Other variants from FBR |
| Eight raised cards | 78 | 1,053 | 2.106 | 1,078.272 | MEASURED clock, outside specification |
| V100S PCIe 32 GB | 82 | 1,107 | 2.214 | 1,133.568 | MAKER 1,134 GB/s, 250 W |
| DGX-2H V100-SXM3-32GB-H | 82 | 1,107 | 2.214 | 1,133.568 | MAKER 1,702 MHz maximum GPU, 1,134 GB/s, 450 W [GTC slide 20](sources/memory-clock/INDEX.md#high-performance-next-generation-deep-learning-clusters) |

**MAKER** · Ordinary PCIe has a 1,380 MHz maximum boost at a 250 W board rating. SXM2 has 1,530 MHz boost and a 300 W rating. Neither is a sustained clock guarantee. [PCIe Table 1](sources/memory-clock/INDEX.md#tesla-v100-pcie-product-brief) · [Volta Table 1](sources/memory-clock/INDEX.md#tesla-v100-gpu-architecture)

**Conflict** · FBR assigns 65 to PG500-216 and PG503-216. [V100-OC](sources/memory-clock/INDEX.md#v100-oc) and [a PCIe retest](sources/memory-clock/INDEX.md#v100-verification-revisions) identify PG500-216 stock as 1,107 MHz. [PG503-216 operator](sources/memory-clock/INDEX.md#nvdriver-2259--field-report-v100-pg503-216-10de1df2--80-reported-gpu-utilization-and-slower-1m-prefilldecode-at-12901425-mhz-vs-stock-1530-mhz-xid-48) reports 1,107 MHz at stock too. Prefer the board’s untouched reading to the lookup table. An incorrect stock target makes restore unsafe.

**Why V100S differs** · [The V100 overclocking handbook’s ROM comparison](sources/memory-clock/INDEX.md#v100-超频研究手册) found NDIV 65 versus 82 plus differences in the tweak byte and initialization columns. [NVIDIA clock](sources/memory-clock/INDEX.md#memory-clock-table-specifications) and [tweak tables](sources/memory-clock/INDEX.md#memory-tweak-table-specifications) describe separate data. The higher shipping rate is real. An identical timing program, binning rule or vendor across variants is unproved. [FBR’s “just an overclock” explanation](sources/memory-clock/INDEX.md#fbr-ram-downloader) goes beyond that evidence.

## What the driver can set

**MAKER ·** [nvidia-smi options](sources/memory-clock/INDEX.md#nvidia-system-management-interface) · [NVML queries](sources/memory-clock/INDEX.md#nvml-device-queries) · [R550 commands](sources/memory-clock/INDEX.md#device-commands-prior-edition) · [R620 commands](sources/memory-clock/INDEX.md#nvml-device-commands). Names below identify interfaces. Only the first row is read-only.

| Purpose | nvidia-smi | NVML, prefix `nvmlDevice` | Limit |
|---|---|---|---|
| Inspect | `-q -d SUPPORTED_CLOCKS`, `-q -d CLOCK,POWER,TEMPERATURE,ECC,PAGE_RETIREMENT` | `GetSupportedMemoryClocks`, then `GetSupportedGraphicsClocks` for each, `GetClockInfo`, `GetApplicationsClock`, `GetMaxClockInfo` | Supported pairs, current, application and maximum are different readings |
| Application pair | `-ac` memory,graphics in MHz · `-rac` resets | `SetApplicationsClocks`, `ResetApplicationsClocks` | Use a listed pair. Unsupported combinations can return `INVALID_ARGUMENT`. Deprecated, R620 schedules removal in CUDA 14 |
| GPU clock | `-lgc` min,max MHz · `-rgc` | `SetGpuLockedClocks`, `ResetGpuLockedClocks` | Volta onward where supported. Requests a range or a single target. Power and heat can still lower the actual SM rate |
| HBM lock | `-lmc` · `-rmc` | `SetMemoryLockedClocks`, `ResetMemoryLockedClocks` | Both NVML editions specify Ampere or newer. V100 lacks this supported path |
| Power | `-pl` in W | `GetPowerManagementLimitConstraints`, `SetPowerManagementLimit` in mW | Stay inside the device’s returned range. Read back the enforced limit and actual power |

Settings normally require administrator permission. Distinguish `NO_PERMISSION`, `NOT_SUPPORTED` and a rejected value. A successful request still needs measurement.

**MEASURED** · [YuanYin72, SXM2-16GB](sources/memory-clock/INDEX.md#hbm-strap-and-memory-clock) found one memory row at 877 MHz among 328 clock lines. `-lmc` returned unsupported and `SetPstates20` returned −104. Editing the table changed reports without moving the hardware. [Clockwork](sources/memory-clock/INDEX.md#clockwork-environment) gives a Volta pair of 877/1,380 MHz. The CLI’s Volta+ wording for **reset** is broader than the NVML contract. Trust the device query and the failed trial. No stock V100-SXM2 pair offering 1,053 MHz was demonstrated.

## How the live change works

**MEASURED · reverse engineering, outside the NVIDIA interface.** [asm64-hooligan](sources/memory-clock/INDEX.md#cmp-unlocker-hbm-section) mapped the mining-card PLL. [Cachenetics](sources/memory-clock/INDEX.md#170tune) developed live tuning and lock checks. [duggasco](sources/memory-clock/INDEX.md#cmp100-210-memory-results-and-board-table) documented the GV100 mining board. [FBR ROM](sources/memory-clock/INDEX.md#fbr-ram-downloader) combined that work on Tesla V100. [dnv03’s FBR change](sources/memory-clock/INDEX.md#fbr-1--make-the-download-real-live-v100-memory-overclock) introduced FBR’s live V100 path on 24 November 2026. [The V100 overclocking handbook’s separate method](sources/memory-clock/INDEX.md#v100-超频研究手册) was documented by 9 November. FBR’s stop-and-restart sequence crashed the GPU or host in five of seven tries. The single multicast write worked. [FBR credits](sources/memory-clock/INDEX.md#fbr-ram-downloader) establish this lineage, not priority over every independent experiment.

### Register map for reading a result

Offsets are bytes in PCI BAR0. **Never read the multicast window.** FBR reports that a read can hang the register bus. [Agent source, regs.rs, pll.rs, meter.rs](sources/memory-clock/INDEX.md#gv100-clock-agent--source-extracts-licence-and-notice) · [PLI audit](sources/memory-clock/INDEX.md#v100-memory-clock--audit)

| Evidence | Address or field | Interpretation |
|---|---|---|
| GV100 identity | `PMC_BOOT_0` at 0 | Expect `0x140000A1`. All ones or `0xBADxxxxx` on a partition is a bus fault |
| 16 partition instances, i = 0…15 | `0x903C90 + i × 0x4000`, coefficient at +8 | Configuration bit 5 means lock. Read each coefficient here |
| Shared coefficient | `0x98BC98` in `[0x988000, 0x98C000)` | Write-only multicast to all 16. No reads even for verification |
| Eight 36-bit counters, j = 0…7 | `0x130000 + j × 0x100`, low +0x34, high +0x38 | Two instances per PLL. Sample high, low, high. If the high word changed, read low again |

**ESTIMATE** · Bits 21–16 PLDIV, 15–8 NDIV, 7–0 MDIV. MHz = 27 × NDIV / MDIV / PLDIV. With MDIV 2 and PLDIV 1 each step is 13.5 MHz. Stock `0x00014102` gives 65 × 13.5 = 877.5. `0x00014E02` gives 78 × 13.5 = 1,053.

[Agent 3cf45c25de](sources/memory-clock/INDEX.md#gv100-clock-agent--source-extracts-licence-and-notice) surveys all cards before writing. It changes only NDIV, fences via partition 0, checks lock on all 16 within 500 ms and compares all coefficients. No self-refresh, timing rewrite, voltage or firmware change. It samples once more over 500 ms. Each PLL must be within 1 MHz of target. **ESTIMATE** · MHz = (cycle difference modulo 2³⁶) / elapsed seconds / 10⁶. Check every counter, then bandwidth, then data.

**Reporting conflict** · [PLI](sources/memory-clock/INDEX.md#v100-memory-clock--readme) saw 877 MHz in the driver after the write. [YuanYin72](sources/memory-clock/INDEX.md#hbm-strap-and-memory-clock) saw current 1,107 with maximum 877. [nvdriver #573](sources/memory-clock/INDEX.md#nvdriver-573--gv100-1107-mhz-hbm2-with-working-nvidia-smi--pl-on-four-tesla-v100-sxm2-gpus) measured 1,106.969–1,107.027 and saw NVML agree. Never use the driver display alone as a clock witness.

### Which tool did what

| Tool | Mechanism and limitation |
|---|---|
| [FBR v100-unlock](sources/memory-clock/INDEX.md#fbr-ram-downloader) | Linux BAR0 agent. Daily NDIV 78, sprint 80, custom up to 82, floors by SKU. Without selection it takes every matching card. Its lock excludes another writer, not CUDA clients |
| [PLI v100-memory-clock](sources/memory-clock/INDEX.md#v100-memory-clock--readme) | Same agent. Driver 580, PCI ID 1db5 only, NDIV 65–78. Checks inventory, binary hash, idle state, ECC, journal, page history, heat, recovery action and power. Boot apply and check are separate. The published wrapper and full climb were CPU-tested only. Hardware evidence covers the agent and earlier procedures |
| [DmNep](sources/memory-clock/INDEX.md#v100-hbm2-overclock) · [Volta Doctor](sources/memory-clock/INDEX.md#volta-doctor-safety-model) | DmNep steps individual cards with pattern tests. Volta Doctor probes the first failure, backs off three or four steps and watches ECC and heat. Margin is a heuristic. Finding the failure can cost a page |
| [V100 overclocking handbook](sources/memory-clock/INDEX.md#v100-超频研究手册) · [super001363](sources/memory-clock/INDEX.md#v100-hbm-oc-verification) | The handbook’s program enters self-refresh, programs PLL groups, recalibrates DDLL, verifies counters, CPU copies and peers. Repeated changes in one initialization produced Xid 62 and deadlock. The PCIe verification package uses a duggasco-derived switch and boot checks |
| [nvdriver](sources/memory-clock/INDEX.md#v100-notes) · [fork](sources/memory-clock/INDEX.md#nvdriver-v100-overclock) | Replacement kernel driver with per-card tuning and ECC backoff. Behavior depends on revision. [Deferred changes](sources/memory-clock/INDEX.md#nvdriver-1503--opening-report--gv100hbm-defer-live-hbm2-pll-reclocking-and-coalesce-ecc-backoffs-until-gpu-is-idle) could starve under continuous load [#1538](sources/memory-clock/INDEX.md#nvdriver-1538--gv100hbm-under-sustained-load-ecc-backoff-never-fires-after-1503--3-uncorrectable-ecc-errors-at-v100_hbm_ndiv82-with-no-xid-no-step-down-no-retirement). [#2086](sources/memory-clock/INDEX.md#nvdriver-2086--opening-report--gv100-fix-hbm-active-quiesce-pfifo-mask-fb-idle-bit-keep-ecc-backoff-on-live-ndiv-write-raise-1425-mhz-rail) reports a revised idle check and response |
| [Windows HBM OC](sources/memory-clock/INDEX.md#v100-hbm-oc-for-windows) · [GV100 Tuner Studio](sources/memory-clock/INDEX.md#gv100-tuner-studio) | The first uses a time-limited driver connection, with longer trials on a private build. Studio combines a driver-controlled HBM table with optional in-memory firmware and core changes |

### Firmware and persistence

[FBR](sources/memory-clock/INDEX.md#fbr-ram-downloader) reports signed firmware. Treat physical VBIOS images as signed. The precise coverage on each Tesla revision is unknown. [xmm2333](sources/memory-clock/INDEX.md#tesla-v100-vbios-research), [scvxzf1](sources/memory-clock/INDEX.md#v100-vbios-research) and [V100-OC](sources/memory-clock/INDEX.md#v100-oc) describe overrides in RAM. An accepted override or corrected table checksum does not establish that the card will boot a modified flash. [YuanYin72](sources/memory-clock/INDEX.md#flashing-lessons) recorded a blank chip after a failed write and failed POST after a Titan V segment swap. Do neither.

| Event | What can be relied on |
|---|---|
| Process exits | A successful FBR change can remain active. Agent exit 3 returns to the **starting** setting, possibly raised even after a failed restore. Exit 4 means unknown. [Audit](sources/memory-clock/INDEX.md#v100-memory-clock--audit) |
| GPU deinitialization or driver reload | Application clocks, software power limits and volatile counts have limited lifetimes. Driver locks reset on reload. FBR PLL survival on our cards is unverified. [NVIDIA persistence](sources/memory-clock/INDEX.md#data-persistence) · [NVML](sources/memory-clock/INDEX.md#nvml-device-commands) |
| GPU reset | Reattachment blacklists marked pages. No verified FBR frequency guarantee. Recheck every peer before service. [NVIDIA recovery](sources/memory-clock/INDEX.md#blacklisting-and-ecc-error-recovery) |
| Restart or power cycle | The volatile change is lost. A boot service can reapply it. Lifetime counts and retired addresses persist on the NVIDIA stack. [FBR](sources/memory-clock/INDEX.md#fbr-ram-downloader) · [PLI](sources/memory-clock/INDEX.md#v100-memory-clock--readme) · [NVIDIA](sources/memory-clock/INDEX.md#page-retirement-implementation) |

## What gets faster

**MEASURED · PLI, 19 December 2026, one SXM2-32GB, ECC on, 190 W, SM 1,530 MHz.** [Paired trials](sources/memory-clock/INDEX.md#paired-trials-on-one-v100), stock first, three warm-ups then median of 15 at each clock. Power and GPU temperature are nearby samples, not HBM rail energy or die temperature.

| Work | 877.5 MHz | 1,053 MHz | Change | W before → after | GPU °C |
|---|---:|---:|---:|---:|---:|
| Read 2 GiB | 868.39 GB/s | 1,039.22 GB/s | +19.67% | 114.0 → 117.3 | 41 → 41 |
| Copy 2 GiB, count both ways | 818.56 GB/s | 976.56 GB/s | +19.30% | 132.3 → 141.9 | 41 → 42 |
| QKV, four layers | 86.400 µs | 80.736 µs | −6.56% | 73.5 → 72.0 | 41 → 42 |
| Q_B, four layers | 72.192 µs | 66.656 µs | −7.67% | 74.0 → 74.9 | 41 → 42 |
| WO_B, four layers | 65.024 µs | 59.072 µs | −9.15% | 72.0 → 74.0 | 41 → 42 |

One raised WO_B trial overlapped the stock range. Under sustained FP16 at 1,053 MHz the same 190 W cap gave **900 MHz median busy SM**, 188.194 W median draw and 73 °C peak in 15 minutes. This is a different workload. It cannot isolate an SM penalty from HBM.

**MEASURED ·** [v100-skinny, August 2026](sources/memory-clock/INDEX.md#v100-skinny--kernel-benchmarks-and-hardware), SXM2-16GB. A separate harness measured 879 GB/s read, 822 GB/s copy and 679.5 GB/s on its one-row NVFP4 trunk. Use a read benchmark for projections with tiny outputs. A kernel’s best result to date is not a hardware ceiling.

### Estimate a kernel first

- **ESTIMATE** · Read time for 1 GB at the two measured rates is 1,000 / 868.39 = 1.152 ms versus 1,000 / 1,039.22 = 0.962 ms. A copy moves 2 GB for each 1 GB copied. Count scale factors, indices and output writes too.
- **ESTIMATE** · [SXM2 tensor peak](sources/memory-clock/INDEX.md#v100-tensor-core-gpu) / HBM peak = 125,000 / 898.56 ≈ 139 FLOP/byte at stock, ≈116 at 1,053 MHz if compute stays fixed. A projection using M rows gets roughly 2M / bytes per weight. One row at FP16 gives 1 FLOP/byte, packed 4-bit gives 4 before overhead. A 256-row FP16 tile reusing weights could reach 256. Look for gains in streaming decode, long KV scans and copies. Check instruction throughput and reuse before expecting gains in prefill GEMM. L2 hits, launch gaps and link waits do not transfer more HBM bytes.
- **ESTIMATE** · If half a round scales like reads, speedup = 1 / (0.5 + 0.5 × 868.39 / 1,039.22) ≈ 1.090×. For a synchronized stage the slowest rank governs. A faster board outside the critical path can save zero time.

### Whole models, SM speed and power limits

**MEASURED · PLI**, twelve SXM2-32GB. [DeepSeek measurements](sources/memory-clock/INDEX.md#twelve-card-deepseek-comparisons).

| Change | Prompt read | Decode, tokens/s | What it shows |
|---|---|---|---|
| 17 Nov 2026, 150 → 200 W each, same 1,477 MHz ceiling, one run each | 62,263 tokens, 3,284 → 3,733 tok/s | Fresh 128.1 → 129.7, repeated 176.6 → 179.2. Four fresh 306.6 → 312.1, four repeated 453.4 → 447.5 | +13.7% reading, writing within 2% |
| 19 Dec, stock all → four cards raised, 190 → 185 W, new boot | ~60,700 tokens, 7,155 → 7,117 tok/s | Fresh passes 167.8 / 167.1 → 172.5 / 172.2. Repeated 204.3 / 204.7 → 210.7 / 210.7 | Memory, power and boot changed together |

Between 24 and 27 December the software and the power limits both changed, so these runs cannot isolate the effect of memory clocks.

**MEASURED · other systems.** Missing power limits or run counts were not established. Rates are tokens/s unless marked.

| Operator and conditions | Observed change |
|---|---|
| [DmNep, Habr](sources/memory-clock/INDEX.md#tesla-v100-overclock), 21 Dec 2026, six water-cooled SXM2-16GB at 958.5 MHz, one-card model trials | From 877.5, Qwen2.5-14B Q6_K 54.52 → 58.06 over 10 pairs. Qwen4-35B-A3B 102.1 → 104.3 over 20 pairs |
| [FBR](sources/memory-clock/INDEX.md#fbr-ram-downloader), four SXM2-16GB, 877.5 → 1,053 | Plain decode +10.1%, speculative +8–9%, byte-identical |
| [V100 overclocking handbook, model comparison](sources/memory-clock/INDEX.md#v100-超频研究手册), Oct–Nov 2026, four 32 GB, 300 W each, 1,530 MHz target, Qwen3.8-27B NVFP4 + DFlash2, TP4 | 877.5 → 1,107. Reads 861.052 → 1,084.225 GB/s. Twelve code requests, server decode 427.247 → 492.561 (+15.29%), client 370.622 → 397.213 (+7.17%). Identical tokens, same failed functional case |
| Same study, 1,107 MHz, 300 → 350 W | Single-stream 492.831 → 492.780. Four streams 702.112 → 716.531 aggregate, unequal windows. Extra power alone gave little here |
| [Windows, 29 Nov](sources/memory-clock/INDEX.md#windows-v100-comparison), PCIe 32 GB at 250 W, three runs per clock, Qwen3.8-27B | 877.5 → 1,053. Read 839.74 → 984.87 GB/s, copy 760.40 → 908.68. Prompt 512 +2.78%, generation 33.71 → 36.95 (+9.61%). See longer failures below |
| [The-Geek-Freaks](sources/memory-clock/INDEX.md#eight-v100-benchmark), 3–8 Dec, eight SXM2-32GB, DeepSeek 3-bit, six chats/run | Stock driver 1,530/877.5 gave 59.3 (3 runs). Fork at same clocks 59.7 (6), 1,530/1,053 gave 61.9 (1), 1,740/1,107 gave 67.1 (19). [Fork lacked board power enforcement](sources/memory-clock/INDEX.md#nvdriver-v100-overclock) |
| [nvdriver #367](sources/memory-clock/INDEX.md#nvdriver-367--field-report-v100-sxm2-llm-serving--at-the-volt-less-1290-mhz-cap-prefill-is-9-below-stock-while-26-hbm-gives-no-decode-gain), three SXM2-16GB raised, PCIe 32 GB stock, MoE | At 1,290 MHz core, HBM 877 → 1,107 raised 4K prefill 742 → 768. Stock driver at 1,530 gave 839. Stock versus final 512-token decode 57.5 → 57.5 |
| [peterbx9, #160](sources/memory-clock/INDEX.md#nvdriver-160--v100-sxm2-x8-first-cuda-job-triggers-hbm-back-off-1107-1053-mhz-on-all-gpus-rm_alloc-class0x40-status0x65-device-busy-or-unavailable), GPT-OSS-20B on one SXM2-32GB, one run each | Same 1,290 MHz core, 877 → 1,107 gave 111.7 → 119.5 single and 162.4 → 202.1 at eight streams. Stock driver at 1,530/877 gave 122.1 and 193.4 |
| [dollarwong](sources/memory-clock/INDEX.md#stratav100), Strata Qwen4-35B-A3B, SXM2-32GB | nvdriver rows give 151.9 → 180.9 at 877 → 1,107. Use the rates. ESTIMATE 180.9 / 151.9 − 1 = 19.1%, inconsistent with the printed 12.4% |
| [gilby](sources/memory-clock/INDEX.md#volta-nvfp4-power-measurements), Aug 2026, PCIe 32 GB TP2, Qwen3.6-35B, 200 → 250 W | One stream 95.8 → 96.3, two 161.3 → 174.6, three 40.6 → 39.8, eight 106.5 → 103.8. Samples peaked at 83 W and 1,380 MHz. No sustained power constraint shown |

**What a fixed cap can hide.** [Windows continuous Inkling test](sources/memory-clock/INDEX.md#continuous-stability-and-practical-value), 30 Nov 2026, one PCIe 32 GB at 250 W. Each row is one run. Peaks are sampled. Compare the last two rows cautiously because their durations differ.

| HBM / SM MHz | GPU / HBM peak °C | Peak W | Weighted decode tok/s | Result |
|---|---:|---:|---:|---|
| 877.5 / 1,380 | 59 / 62 | 237.5 | 146.21 | 1,802 s clean |
| 1,053 / 1,380 | 58 / 60 and 59 / 62 | 242.6 and 244.3 | second 150.96, completed requests only | Corrected ECC after 323 and 504 s |
| 877.5 / 1,110 | 46 / 50 | 148.3 | 121.32 | 62 s clean |
| 1,053 / 1,110 | 48 / 54 | 154.4 | 123.50 | 1,801 s clean, slower than stock with normal core |

Higher HBM activity can consume power the SMs need. Log both clocks, GPU and memory temperatures, enforced watts and throttle reasons together. None of these pairs gives a universal watts-per-MHz rule.

## What other owners measured

**MEASURED by the linked operators, except explicitly identified targets.** Each row is a report on that hardware. Missing caps, run counts and durations are unknown. The full tables and failed runs are in the links. A configured target alone has no measured stability claim.

| Hardware | HBM MHz, outcome and source |
|---|---|
| Six SXM2-16GB | [DmNep](sources/memory-clock/INDEX.md#v100-hbm2-overclock) reached 958.5 in 13.5 MHz steps, three minutes per step. [Habr](sources/memory-clock/INDEX.md#tesla-v100-overclock) reports 45 °C, zero ECC |
| Four SXM2-16GB | [FBR](sources/memory-clock/INDEX.md#fbr-ram-downloader) passed four at 1,053 and saw immediate errors at 1,107 |
| SXM2-16GB, Windows | [Tuner Studio](sources/memory-clock/INDEX.md#gv100-tuner-studio) 1,026 passed 1,500 rounds, 56.7 TiB. 1,053 gave a double-bit error, retired page and 0x116 stop. Core and power also changed |
| Four SXM2-16GB | [V100 overclocking handbook](sources/memory-clock/INDEX.md#v100-超频研究手册) three held 1,080 for an hour, reads 886.7 → 1,089.5–1,089.6 GB/s. Fourth corrected errors at 1,107 and 1,080, the latter after 15 min 22 s at 75 °C HBM. Left at stock |
| Sixteen SXM2-32GB Samsung, 350 W | [V100 overclocking handbook, C4140](sources/memory-clock/INDEX.md#v100-超频研究手册) 1,053 passed 31,000 MiB per card for one hour, CPU and peer checks. Reads 1,003.05–1,034.30 GB/s. HBM peaks 82–86 °C, SM as low as 1,042 MHz. Only one 15-minute 1,080 result. Several failed 1,107 at the first 64 MiB even at 38–39 °C HBM |
| Four 32 GB SK hynix | [V100 overclocking handbook](sources/memory-clock/INDEX.md#v100-超频研究手册) 1,107 passed ~60 s per card and eight host patterns at 350 W, separate model run ~1,806 s. 1,134 gave uncorrectables. **1,188 at 300 W produced 64 wrong values in 1.546 s with zero ECC increase** |
| Other SXM2 | [FBR #4](sources/memory-clock/INDEX.md#fbr-4--feature-request-core-voltage-capoffset-from-userspace-same-safety-design-as-the-hbm-unlock) two 32 GB, 1,053, no Xid in 30 days. [#573](sources/memory-clock/INDEX.md#nvdriver-573--gv100-1107-mhz-hbm2-with-working-nvidia-smi--pl-on-four-tesla-v100-sxm2-gpus) two each 16/32 GB at 1,107, two pattern passes and 180 s compute. [#3095](sources/memory-clock/INDEX.md#nvdriver-3095--gv100--sd-189-native-pmgr-policy-startup-and-hbm-trials-on-four-tesla-v100-sxm2-boards) four reached 1,107 briefly, longer SDXL runs on a different build saw corrections above 999 on 16 GB |
| Eight SXM2-32GB | [#2086](sources/memory-clock/INDEX.md#nvdriver-2086--opening-report--gv100-fix-hbm-active-quiesce-pfifo-mask-fb-idle-bit-keep-ecc-backoff-on-live-ndiv-write-raise-1425-mhz-rail) at 1,107 two GPUs logged 3,907/1,702 and 156/61 corrected/uncorrectable, zero after stock rollback. [Another eight](sources/memory-clock/INDEX.md#nvdriver-v100-overclock) ran 1,107 for hours but one counted ~30,000 uncorrectables after ~25 min at 1,120.5 |
| SXM2-16GB, Windows | [YuanYin72](sources/memory-clock/INDEX.md#hbm-strap-and-memory-clock) ~804.7 → 1,016.3 GB/s at 1,107, two exact rounds. 1,147.5 reached 1,040 GB/s with bad data. 1,161 did not start |
| PCIe 16 GB and adapter SXM2 32 GB | [#500](sources/memory-clock/INDEX.md#nvdriver-500--silicon-report-gv100-on-master-a52af77--pcie-v100-16gb-and-sxm2-v100-32gb-on-a-pcie-adapter-cuda-works-26-hbm2-at-ndiv-82-with-0-errors-adapter-card-still-needs-nvlink0) 877.5 → 1,107, D2D 821.0 → 1,036.0 and 817.4 → 1,019.2 GB/s, six short raised passes per card |
| PCIe 32 GB | [#76](sources/memory-clock/INDEX.md#nvdriver-76--v100-pcie-32gb-v100_hbm_ndiv8278-11071053-mhz-is-unstable---nan-logits-then-gpu-hang-67-905-mhz-is-stable) clean 15 requests at 904.5. At 1,053 the 13th gave NaNs then hung, 1,107 failed immediately. Later driver backed off to 999 and finished a short panel. [#1538](sources/memory-clock/INDEX.md#nvdriver-1538--gv100hbm-under-sustained-load-ecc-backoff-never-fires-after-1503--3-uncorrectable-ecc-errors-at-v100_hbm_ndiv82-with-no-xid-no-step-down-no-retirement) one of two failed at 1,107 after two 30 GiB passes, 165 corrected and three uncorrectable under inference without an Xid |
| Different PCIe 32 GB | [super001363](sources/memory-clock/INDEX.md#v100-hbm-oc-verification) 877.5 → 1,012.5, copy 802 → 926.5 GB/s. At 1,107 reported GPU 82 °C, 238 W. [Correction](sources/memory-clock/INDEX.md#v100-verification-revisions) first rejected 1,120.5 then reported it running after boot-time retest |
| PCIe 32 GB and PG500-216 | [Warabii1248](sources/memory-clock/INDEX.md#v100-oc) reports a **configured** 1,309.5 with firmware overrides and altered PCIe timings. No equivalent controlled trial in that README. This exceeds FBR’s unmodified ceiling |

### Related chips are not interchangeable

| Device | Method and evidence |
|---|---|
| P100 PCIe 16 GB, GP100 | [NVIDIA Table 2](sources/memory-clock/INDEX.md#tesla-p100-pcie-product-brief) 715 MHz. [gloom1984](sources/memory-clock/INDEX.md#fbr-gp100-extension) measures stock as 715.5, uses four unicast sites and lock/readback only. [837 passed 14 tests](sources/memory-clock/INDEX.md#fbr-3--gp100-tesla-p100-support-for-v100-unlock--stability-data-from-our-p100-pcie-sample) but failed a 100,411-token prefill with two uncorrectables. 796.5 passed 141,571 tokens. ≥864 produced text differences. [A4ax](sources/memory-clock/INDEX.md#tesla-p100-overclocking) reports 810 with RAM override, 1,556 core and 300 W |
| Titan V, GV100 | [GamersNexus, Dec 2017](sources/memory-clock/INDEX.md#titan-v-gaming-benchmarks) used core and memory offsets. HBM 999 and 1,026 passed the graphics test, 1,039 showed artifacts at 81 °C with core also raised. [Separate tests](sources/memory-clock/INDEX.md#titan-v-gpu-core-vs-hbm2-overclocking) favored core in some games. No bitwise inference proof |
| CMP 100-210, GV100 | [duggasco](sources/memory-clock/INDEX.md#cmp100-210-memory-results-and-board-table) changed 810 → 877.5 via self-refresh, PLL stop/relock and recalibration, read 820.8 → 889.4 GB/s. [#399](sources/memory-clock/INDEX.md#nvdriver-399--cmp-100-210-10de1df4-12-gb-3-hbm2-stacks-hbm2-unlock-fails-silently-survey-needs-all-16-fbpas-fbpa-0-3-fused-off-pll-then-does-not-lock-at-ndiv-82-plus-0x1df4-id-and-a-12-vs-16-gb-question) three-stack 12 GB sample required handling missing partitions. 1,107 reached 781 from 618 GB/s copy but gave ECC errors. 1,053 corrected one after ~6 min. 999 passed two hours, embedding/reranking +2.6% |
| CMP 170HX, GA100 | [cmpunlocker](sources/memory-clock/INDEX.md#cmp-unlocker-hbm-section) compiles the multiplier into a driver, [170tune](sources/memory-clock/INDEX.md#170tune) changes it live in 27 MHz steps. [Reference grid](sources/memory-clock/INDEX.md#170tune-reference-matrices-memory-section) 1,728 → 2,052 gave 1,687 → 2,006 GB/s, 65 → 80 W board draw, 60 → 71 °C HBM, 12 hot sweeps at 2,052. Marginal at 2,079, rejected at 2,106. Do not transfer its registers or refresh settings to GV100 |

## When to stop

**MEASURED · PLI, one SXM2-32GB, 185 W, ECC on.** Same partition 3, subpartition 0 every time, three different pages permanently retired. The [timed record](sources/memory-clock/INDEX.md#error-record) gives the exact elapsed time where [RESULTS](sources/memory-clock/INDEX.md#v100-memory-clock--results) rounds it.

| UTC | MHz | GPU °C | Before failure |
|---|---:|---:|---|
| 19 Dec 2026 04:02:46 | 1,053 | 44 | 10 min 30 s, three exact passes |
| 24 Dec 07:51:59 | 1,039.5 | 53 | 12 s after 60 s each at 931.5, 972 and 1,012.5. No observed correction first |
| 24 Dec 08:21:12 | 1,012.5 | 50 just after | 7 min 44 s including 300 s exact, then ~40 s into heavy server work |

**The three cards linked to it did not complete the qualification.** The first fault left aggregate readings of 1,199 corrected and 3,025 uncorrected when later queried. Those are lifetime totals, not one trial’s cost. Another card had 7,030 lifetime corrections and an old retirement. [PLI results](sources/memory-clock/INDEX.md#v100-memory-clock--results)

**Time at load matters.** [PLI](sources/memory-clock/INDEX.md#v100-memory-clock--results) reports zero memory ECC counts at twelve hours into one boot, with four cards raised throughout and four raised for the last seven hours. This is a counter observation. It cannot establish bitwise agreement.

**Heat is a separate failure.** In a test of its own one card reached 80 °C in 231 s, and 56 °C at most with better air. The hottest cards of two boards reached 72 and 70 °C in 600.8 s at 185 W, 1,053 MHz. Some neighbors warmed 8–11 °C. Use the per-card [heat record](sources/memory-clock/INDEX.md#eight-card-load-after-the-airflow-change) over the [earlier hardware summary](sources/memory-clock/INDEX.md#v100-hardware-notes--power-and-heat) which calls 56 °C the board peak.

**MAKER ·** [Volta Xid guide](sources/memory-clock/INDEX.md#common-xid-errors-volta-and-older) · [triage](sources/memory-clock/INDEX.md#gpu-node-triage) · [page retirement](sources/memory-clock/INDEX.md#page-retirement-implementation) · [reset rules](sources/memory-clock/INDEX.md#nvidia-system-management-interface). On **any new Xid**, stop the test, quarantine results since the last good check, make no further writes, preserve the log and notify the owner.

- **48** means uncorrectable ECC. **63** records retirement, **64** means recording failed. PLI also saw **171** with DRAM ECC and **154** with the recovery action. [December event](sources/memory-clock/INDEX.md#reported-kernel-events-from-december-19) · [current catalog](sources/memory-clock/INDEX.md#analyzing-xid-errors-with-the-xid-catalog). Use the actual R580 log for these companions. The newer catalog targets Ampere onward.
- **31** means MMU fault, **43** a channel error. They occurred during PLI development. Neither alone proves bad HBM. A **79** means the GPU fell off the bus. A hang, NaN or wrong word without any Xid still fails the run.
- One double-bit event or two single-bit events at the same address can mark a page in InfoROM. Exclusion takes effect at reattachment. Disabling ECC cannot undo it. [Implementation](sources/memory-clock/INDEX.md#page-retirement-implementation) · [recovery](sources/memory-clock/INDEX.md#blacklisting-and-ecc-error-recovery)
- For 48 plus 63/64, NVIDIA directs a reset after draining work. For 48 alone follow [node triage](sources/memory-clock/INDEX.md#gpu-node-triage). Pre-Ampere NVLink peers must reset together with all users out. Reset may fail. Verify health before reuse, power-cycle if unhealthy. PLI restarted after each event.

## How to catch a wrong bit

Comparing saved logs and running the arithmetic offline touches no card. Before any work on a card its operator reserves and drains the whole linked group. **Never** disable ECC to avoid retirement, change a busy card, trust a locked PLL as a data test or flash another SKU. Those choices remove warning, expose active data or can leave a board unbootable.

1. **Baseline.** At verified stock record the board, driver, firmware, ECC current/pending, volatile and aggregate corrected and uncorrected counts by location, retired and pending pages, Xids, recovery action, temperatures, actual clocks and power. Compare to that card’s history. Missing telemetry is inconclusive.
2. **Prove the comparator.** On a host copy deliberately flip one known bit. Require the checker to report the exact offset and mismatch before accepting an intact copy. Save a stock reference for deterministic products and the model. [V100 overclocking handbook, acceptance procedure](sources/memory-clock/INDEX.md#v100-超频研究手册)
3. **Exercise addresses and patterns.** [PLI climb](sources/memory-clock/INDEX.md#v100-memory-clock--readme) proves workers before changes. One card first, then the rest. Its 32 GB protocol covers 30 GiB with keyed chunks, sequential and random reads, inversion and rechecks. Independently regenerate zeros, alternating bits, pseudorandom words and complements on CPU. Compare every returned word. Record uncovered bytes. Test peer traffic separately.
4. **Time the heat and load.** [PLI’s proposed ladder](sources/memory-clock/INDEX.md#memory-test--timing-and-host-comparisons) uses 60 s each at 931.5, 972, 1,012.5 and 1,039.5, then 120 s at 1,053. Host patterns bracket 10–15 minutes of simultaneous exact products to thermal plateau (peak rise ≤1 °C between 120 s windows) and 15 minutes of hot sweeps. PLI quotes 37–42 minutes for sweeps and load with two groups. Keep unqualified cards at stock.
5. **Test the real server.** Accept after at least one continuous hour at temperature with the full group, then a separate hour of the intended workload, based on the [one-hour trials](sources/memory-clock/INDEX.md#v100-超频研究手册) and [delayed failures](sources/memory-clock/INDEX.md#nvdriver-v100-overclock). Include cold fills, long reads, concurrent decode and idle/load transitions. Compare deterministic tokens, intermediate values and finite logits to stock. Continue monitoring through normal service. No duration proves safety.
6. **Fail on the first delta.** One wrong bit, corrected or uncorrectable increment, new retirement, pending page, new Xid, timeout, hang or thermal stop ends qualification. A dead worker without a cause is inconclusive. Never automatically resume after an unknown state.

**Counter trap** · On R580 a total alone has read zero on a card with errors. Collect device memory and total together for both lifetimes. Do not add overlapping views. [PLI](sources/memory-clock/INDEX.md#v100-memory-clock--results) observed the discrepancy, the [V100 overclocking handbook](sources/memory-clock/INDEX.md#v100-超频研究手册) tested the query behavior. The following query reads aggregate counters.

```text
nvidia-smi --query-gpu=index,ecc.errors.corrected.aggregate.device_memory,ecc.errors.uncorrected.aggregate.device_memory,ecc.errors.corrected.aggregate.total,ecc.errors.uncorrected.aggregate.total --format=csv
```

## Not known, and how to find out

- **Exact die revisions, rails, refresh intervals and thermal limits on each SXM module.** Obtain board-specific parts lists, vendor timing sheets and validated sensor maps. Read the untouched clock table and firmware identity before inferring a bin.
- **What a reset or driver reload does to FBR.** On the machine in question isolate boot reapplication and compare all counters before and after each event separately.
- **PLI whole-server gain and HBM heat cost.** On qualified cards only, alternate stock and raised runs in both orders with identical cooling, placement, prompts, weights, core target and power limit. Report actual SM, HBM temperature, board joules/token, output agreement and spread. Keep unqualified cards at stock.
- **Quadro GV100 and a universal safe ceiling.** No controlled Quadro trial was found. Obtain a board-specific report. The V100 failures already rule out treating any raised frequency as safe for every card.
