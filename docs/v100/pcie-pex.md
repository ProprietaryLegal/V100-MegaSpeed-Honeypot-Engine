# PCIe and PEX switches · V100

**Keep direct transfers on verified paths.** Split affected transfers into separate **64 KiB copy commands**. One completion event after a large copy has let bad words through.

[Fault](#copy-fault) · [Rates](#rates) · [Asking the host](#a-program-that-asks-the-host) · [Overlap](#overlap) · [Routing](#routing) · [Flags](#ordering) · [Parts](#switches) · [Cables](#boards) · [Diagnostics](#diagnostics) · [NICs](#rdma) · [Sources and hashes](sources/pcie/INDEX.md)

## Copy fault

**MEASURED** · [Directed copy tests](sources/pcie/INDEX.md#directed-copy-fault-test-notes), December 2026, twelve V100-SXM2-32GB on three boards of four. Test again after recabling.

| Way of a copy | Result |
|---|---|
| One direction across a host bridge | Direct writes spanning windows lost about 1% of words without reporting a fault |
| The other direction | Passed |
| Between boards under one switch | Both ways passed |

- **MEASURED** · Some words landed exactly one window, 65,536 bytes, too far. We attribute this to the BAR0 window-selection write overtaking BAR1 data between two root ports of one host bridge. NVIDIA confirms the ordering dependency [R575 p. 4](sources/pcie/INDEX.md#data-center-gpu-driver-release-notes). The attribution to a specific forwarding component has no packet trace here.
- **MEASURED** · One command per 64 KiB, including a short last piece, passed **31 billion words** at **5.1–5.6 GB/s** against 6.5 GB/s unsplit. This is the tested copy-engine path. A kernel loop touching 64 KiB at a time has no such evidence. Host staging worked. `NCCL_P2P_LEVEL=PXB` limits NCCL to switch paths or closer, including [NVLink](nvlink.md). It cannot constrain the engine's own CUDA copies [NCCL controls](sources/pcie/INDEX.md#nccl-peer-environment-variables).
- **MEASURED** · Disabling relaxed ordering, No Snoop or the AMD IOMMU and changing memory clocks did not cure this fault. Separate host bridges are untested.
- **Acceptance after a change** · Confirm the current mapping. Test both whole transfers and 64 KiB pieces. Require all directed pairs, nonzero complete counts, no bad words and rejection of the deliberately stale round. Check raw results for missing pairs even if the aggregate says success. The checker generates fresh words, places an event after the copy, then counts on the receiving GPU. Its event alone missed the fault.

## Rates

**MAKER** · V100 supports PCIe Gen3 x16 [DGX-1 §3.1](sources/nvlink/INDEX.md#dgx-1-with-tesla-v100-system-architecture). The installed width can be narrower. **ESTIMATE** · One direction after encoding = 8 GT/s × 128/130 ÷ 8 × lanes. The last two columns use a 256 B data TLP and **26 B** overhead per the 64-bit write diagram in [Xilinx WP350 pp. 3–4](sources/pcie/INDEX.md#understanding-performance-of-pci-express-systems). Decimal GB/s, no flow-control traffic or stalls included.

| Width | After encoding, each way | × 256/282 useful | × 2 if equal simultaneous traffic |
|---|---:|---:|---:|
| x16 | 15.75 | 14.30 | 28.60 |
| x8 | 7.88 | 7.15 | 14.30 |
| x4 | 3.94 | 3.58 | 7.15 |

**ESTIMATE** · WP350 fig. 2 budgets start 4 + sequence 2 + header 16 + link CRC 4. A three-DWORD header saves 4 B, optional end-to-end CRC adds 4 B. With the same 26 B model, 128 B gives 128/154 = 83.1%, 4 B gives 4/30 = 13.3%. Reads consume a request, outstanding tags and completion packets. Expect further losses to acknowledgements, credits, alignment and gaps.

**MEASURED** · [Muse endpoint capture](sources/pcie/INDEX.md#muse-pci-endpoint-capture-selected-fields) shows four devices at 8 GT/s x8, maximum payload size (MPS) 256 B, maximum read request size (MRRS) 512 B and Region 1 of 32 GiB. MPS limits data per packet. MRRS limits the requested amount. **ESTIMATE** · Even a 512 B read needs at least 512/256 = 2 data completions here. Boundaries may split more [WP350, Maximum Read Request Size](sources/pcie/INDEX.md#understanding-performance-of-pci-express-systems).

### Pinned host memory

**MEASURED** · [PLI Labs host transfers](sources/pcie/INDEX.md#pinned-host-copies-results-excerpts), 2026-12-23, twelve V100s, x8 endpoints. The host test used 84 × 2²⁰ bytes per card **per direction**, one warm-up and median of five, separate streams. The report calls this 84 MB. Power limit 185 W per V100. The last column sums useful bytes during a shared interval.

| Concurrent cards | Host → GPU, GB/s | GPU → host, GB/s | Both at once, GB/s |
|---|---:|---:|---:|
| One | 6.6 | 6.6 | 11.3 |
| Four on one board | 26.5 | 6.2 | 13.2 |
| Eight on two boards | 26.7 | 6.1 | 12.7 |

Changing NUMA node or registered versus framework-pinned memory did not explain the asymmetry. The follow-up at 185 W saw 5.6 GB/s write-combined and 5.5 plain on one board, 8.4 across a different pair of boards in either mode. Keep the two directions separate when budgeting simultaneous stages.

**MEASURED elsewhere** · [Suqiao slide 10](sources/nvlink/INDEX.md#sq8796-4sxm2-nv-四路v100-sxm2算力底板) reports 13.1 GB/s host → device and 13.5 back, Gen3 x16, EPYC 7K62. Pinning and concurrent load unspecified. [pfranck, Sept 2020](sources/pcie/INDEX.md#low-performance-on-v100-tofrom-rdma-device) reports 12–13 GB/s with 4 MB pinned buffers on a Supermicro X11 and V100. **MAKER** · [CUDA Best Practices, Pinned Memory](sources/pcie/INDEX.md#cuda-c-best-practices-guide) gives about 12 GB/s for x16. Preallocate, pin and place the buffers at startup.

### Small accesses

**MEASURED** · Lutz et al. [fig. 3 and §7.1](sources/nvlink/INDEX.md#pump-up-the-volume-processing-large-data-on-gpus-with-fast-interconnects) measured **790 ns** for a 4 B V100-PCIe read from Xeon Gold 6126 host memory over Gen3, 1 GiB dataset. The V100-SXM2 → POWER9 NVLink result was 434 ns. The host and link both changed.

**MEASURED** · Li et al. [fig. 15B,D,F](sources/nvlink/INDEX.md#evaluating-modern-gpu-interconnect-pcie-nvlink-nv-sli-nvswitch-and-gpudirect) show roughly 13 µs for a tiny V100 DGX-1 PCIe peer transfer and roughly 10–13 GB/s one way at large sizes. Their bidirectional plot puts some farther peers above switch neighbours. Do not infer application rate from hop count. Neither study isolates flag visibility or CPU doorbell latency.

**MEASURED here** · [PLI Labs, round trip between boards](sources/pcie/INDEX.md#round-trip-between-boards-results-excerpt), 2026-12-23, twelve V100s at 185 W. A direct hand-off between boards took 119 µs there and back versus 255 µs for NCCL. A different pair through host memory took 243 versus 355 µs. Both paths passed 10,000 hand-offs per direction. These times include payload and synchronization.

### A program that asks the host

**MEASURED** here on 30 December 2026 on one V100-SXM2-32GB at 185 W and 877 MHz memory, x8 under a switch, driver branch 580.

- **One word for many blocks** · with [meters/same_word.cu](meters/same_word.cu). Loads of the same word of host memory are answered one after the other: of 20 blocks the first had it after 1.3 µs and the last after 26. With 20 copies of the word, 32 bytes or more apart, every block had its own after about 1.3 µs. An answer from the processor to many blocks is written once for each of them.
- **Many small values for a round** · with [meters/letter.cu](meters/letter.cu). One program that fetches them takes about 6 µs and 0.16 µs a KB. Copies by the driver take about 9 µs, 2.4 for each copy and 0.07 a KB, and hold the calling thread for most of it. Twenty words and two tables of 13 KB: 11 µs against 73. A single block of 64 KB costs the same either way.
- **Behind copies** · A program's loads from the host wait behind the pieces that the copy engine has in line. With three pieces of 256 KiB in line, about 40 µs each, such a program went from 27 to 99 µs. Keep pieces short, and hold them back shortly before a program has to ask.
- **Where a recorded round begins** · with [meters/begins.cu](meters/begins.cu). The first program is seen 5 to 8 µs after the launch, whether the recording has 1 program or 501. The call holds its thread for 2 µs with one program and 113 µs with 501. A round cut in two begins no earlier.
- **What the host's memory costs a card** · Registered memory is laid out for every card of the process, whatever the flags say: 8 bytes for each 4 KiB, 565 MB on each card for 289 GB. Memory from `cuMemCreate` with a host location costs only the cards that are given access to it. On a machine with two memory nodes the driver made it on the first node only and answered INVALID_VALUE for the second one.

## Overlap

**MEASURED** · [Our kernel-building note, item 4](sources/pcie/INDEX.md#kernel-building-method-overlapping-transfers), December 2026, same PCIe switch. An 84 MB transfer took 12.9 ms by copy engine versus 14 ms by NCCL. **The receiving card lost under 1 ms of work versus 10–13 ms.** The note does not record repeat count or power. Measure the next kernel with and without traffic. A peer-writing kernel can fuse computation and movement but occupies execution resources. See [our four-card scatter test](nvlink.md#collectives).

**MEASURED** · A checker on another board under the switch slowed neighbouring transfers by 2–8× (PLI Labs transfer tests). Record the other tenants before attributing a slow link to hardware.

## Routing

**MAKER** · [CUDA §3.2.9](sources/nvlink/INDEX.md#cuda-c-programming-guide-multi-device-fences-and-atomics), [Linux P2PDMA](sources/pcie/INDEX.md#pci-peer-to-peer-dma-support), [NCCL GPU troubleshooting](sources/pcie/INDEX.md#nccl-gpu-troubleshooting), [GPUDirect §11.4](sources/pcie/INDEX.md#gpudirect-rdma).

| Path seen in `topo -mp` | Where bytes may go | Builder action |
|---|---|---|
| PIX | One PCIe switch can route a peer-addressed transaction downstream to its sibling | Check bridge windows and ACS. Local traffic need not consume the host uplink |
| PXB | Through multiple switches without crossing the host bridge | Count each shared trunk once. Test simultaneous rails |
| PHB | Up to a PCIe host bridge | Verify forwarding and both read and write directions |
| NODE / SYS | Between host bridges within a NUMA node / across NUMA nodes | Place workers and pinned buffers near the device and measure contention |

- **CUDA eligibility** · Query both directions and each capability [NVLink flags](nvlink.md#flags). CUDA's non-NVSwitch limit is eight peer connections per device [§3.2.9.4]. Enable only required edges. An accepted mapping proves neither integrity nor the actual bandwidth. A missing required edge is a startup fault.
- **BAR1** · An address aperture exposes GPU memory to peers. BAR1 capacity bounds simultaneous mappings. Available space can be smaller than physical VRAM. A large BAR needs adequate firmware address space. Inspect Region 1 and `nvidia-smi -q` BAR1 used/free [GPUDirect §11.5](sources/pcie/INDEX.md#gpudirect-rdma). A large BAR did not prevent the separate window problem on the affected path.
- **IOMMU** · CUDA 12.8 §3.2.9.4.1 excludes IOMMU-enabled bare-metal Linux PCIe peer copies and documents VFIO passthrough for VMs. GPUDirect RDMA §11.4 requires identity addressing for its path. These are separate support checks.
- **ACS** · Read `ACSCap` and `ACSCtl` on every bridge. Request or completion redirect can force traffic upstream. `SrcValid+` alone does not tell you both redirect bits. In a twelve-card test the system hung with redirect enabled. Preserve isolation settings. A platform requiring ACS may need a different qualified route.
- **NUMA** · AMD EPYC 9004 NPS4 assigns an I/O device to the domain containing its I/O quadrant [AMD §2.12](sources/pcie/INDEX.md#epyc-9004-data-plane-development-kit-tuning-guide). Intel's DGX-1V places two GPU pairs under each Xeon with QPI between sockets [DGX-1 fig. 4](sources/nvlink/INDEX.md#dgx-1-with-tesla-v100-system-architecture). Inspect each host. One socket can expose multiple NUMA nodes, and a host bridge crossing does not imply a copy into host DRAM.

## Ordering

**MAKER** · A posted PCIe write can return before the target observes it. On the same ordered path, after the producer has issued the data, a later ordinary posted flag must stay behind the earlier posted writes. [PCI-SIG slides 10–12](sources/pcie/INDEX.md#unordered-io-for-improving-performance-and-efficiency-of-pcie-fabrics-for-aiml-applications) show rule A1a, the relaxed exception and a split-path counterexample. Never count on unrelated requesters, relaxed writes or different routes to deliver data before a flag. R575 says even the RO bit cannot settle the peer ordering question on Ada and older GPUs [release notes p. 4](sources/pcie/INDEX.md#data-center-gpu-driver-release-notes).

- **GPU to GPU** · Use [system-scope release/acquire with supported peer atomics](nvlink.md#flags) or an explicitly ordered copy and event. Give each slot a generation and acknowledgement. Reject stale payloads. No software fence repairs bytes routed into the wrong window.
- **CPU to device** · A doorbell is an MMIO notification. Publish the descriptor under the driver's DMA ordering rules before the doorbell. Linux documents a same-device read when a posted write must drain [device I/O](sources/pcie/INDEX.md#bus-independent-device-accesses). Use the driver API for CUDA submissions.
- **NIC to GPU** · With the documented CUDA 12.8 protocol, wait for transport completion at the CPU, then use CPU-initiated CUDA work submission or synchronization before consumption. Register mappings with the required synchronization semantics, including `CU_POINTER_ATTRIBUTE_SYNC_MEMOPS` where required. A polling kernel can see stale or partial RDMA data [GPUDirect §11.7](sources/pcie/INDEX.md#gpudirect-rdma).

## Switches

**MAKER** · Gen3, first-page product briefs linked below. Latency is the quoted maximum x16→x16 cut-through value. Typical watts cover the chip. NT means configurable non-transparent ports. **ESTIMATE** · Last column is a lane budget, floor((lanes − 16)/16), before legal port partitioning or board wiring.

| PLX part | Lanes / max ports | ns | Typical W | NT | x16 endpoints left after x16 host |
|---|---:|---:|---:|---:|---:|
| [8747](sources/pcie/INDEX.md#pex-8747-product-brief) | 48 / 5 | 100 | 8.0 | — | 2 |
| [8749](sources/pcie/INDEX.md#pex-8749-product-brief) | 48 / 18 | 126 | 7.3 | 2 | 2 |
| [8764](sources/pcie/INDEX.md#pex-8764-product-brief) | 64 / 16 | 150 | 12.4 | 2 | 3 |
| [8780](sources/pcie/INDEX.md#pex-8780-product-brief) | 80 / 20 | 150 | 16.6 | 2 | 4 |
| [8796](sources/pcie/INDEX.md#pex-8796-product-brief) | 96 / 24 | 150 | 18.6 | 2 | 5 |

**Conflicting MAKER figures** · [Broadcom 2023 selection guide pp. 2–3](sources/pcie/INDEX.md#pci-express-switches-for-data-center-and-cloud-platforms) lists 150 ns for both 8747 and 8749, and 7.3 W for 8747. The part briefs specify transfer width. Carry the larger timings and thermal figure until the exact revision is known. A dash means no NT count in the guide.

| Gen4 PEX88000 · MAKER, selection guide p. 2 | Lanes / ports as listed | ns | Typical W | NT |
|---|---:|---:|---:|---:|
| 88024 | 26 / 26 | 110 | 11.44 | 12 |
| 88032 | 34 / 34 | 105 | 13.18 | 16 |
| 88048 | 50 / 50 | 105 | 18.81 | 24 |
| 88064 | 66 / 66 | 105 | 26.12 | 32 |
| 88080 | 82 / 82 | 105 | 30.98 | 40 |
| 88096 | 98 / 98 | 105 | 35.78 | 48 |

[2019 family brief p. 2](sources/pcie/INDEX.md#pex88000-series-managed-pci-express-40-switches) quotes under 100 ns x16→x16. Budget the later per-part value. Check the board's actual fan-out. The Gen4 upstream can aggregate Gen3 endpoints. Each V100 remains Gen3.

**MAKER** · [Microchip Switchtec PFX/PFX-I pp. 1–3](sources/pcie/INDEX.md#switchtec-pfx-and-pfx-i-gen3-fanout-switch-families) lists PM8536/8576 with 96 Gen3 lanes, 48 ports/NTBs, 24 partitions and up to 174 GB/s switching capacity for the family. PM8535, 8534 and 8533 offer 80/40, 64/32 and 48/24 lanes/ports. Use the TLP latency counters, port mirroring and eye capture. No comparable cut-through or wattage rating in that sheet.

### Simultaneous peers, programming and faults

- **MAKER** · PLX advertises full line rate on all ports for nonblocking traffic. **ESTIMATE** · With four x16 GPUs on 8796, A↔B and C↔D could concurrently carry 4 × 15.75 ≈ 63 GB/s in aggregate after encoding. Four cards writing one x16 host link share 15.75 GB/s, ≈3.94 each if equal. These are bounds before headers. A saturated egress, credit shortage or ACS detour invalidates the disjoint-path assumption.
- **MAKER** · [8749 pp. 2–3](sources/pcie/INDEX.md#pex-8749-product-brief) describes straps, optional serial EEPROM, I²C and host software. Check port partition, upstream selection, clock mode and lane/polarity routing against the board schematic and vendor image. Use the PLX SDK and visionPAK for supported diagnostics. A non-transparent bridge separates address domains and uses translations and doorbells. Two upstream hosts do not become CUDA peers automatically.
- **MAKER** · [PEX87xx errata §§1.6, 1.9, 1.26](sources/pcie/INDEX.md#pex-87xx-errata) cover receiver reports with certain asynchronous retimers or width changes, and AA/AB Gen3 x16 aggregation of short and long packets under backpressure causing LCRC errors and possible link loss. Match silicon revision and symptoms. No evidence ties that erratum to the silent copy fault. The [8608 data book](sources/pcie/INDEX.md#pex-8608-ba-data-book) and [85xx application note](sources/pcie/INDEX.md#pex-85xx-performance-optimization) explain earlier parts. Never transfer their offsets to 87xx.
- **Cooling** · Include the switch and regulators in airflow planning. Compare cold and sustained rates, link status, temperature and errors. The chip's typical power excludes the carrier, optics, cables and GPU load.

## Boards

| Hardware | Wiring and constraint |
|---|---|
| **MEASURED** · [eight-card YMZX-4GPU-Q1 example](sources/pcie/INDEX.md#pex8796-board-research-comparison-and-translations) | YMZX-4GPU-Q1 with four x8 links. Two host PEX8749 cards per board with two GPUs each. **ESTIMATE** · A single x16-to-four-x8 adapter would oversubscribe host traffic 32/16 = 2× |
| **MAKER** · [SQ8796-4SXM2-NV slides 3–7](sources/nvlink/INDEX.md#sq8796-4sxm2-nv-四路v100-sxm2算力底板) | One x16 host, four x16 GPUs and two x8 slots. **ESTIMATE** · 16 + 64 + 16 = 96 lanes. Eight GPU 8-pin inputs, auxiliary ATX 24-pin option. We have not tested this carrier |

**UPSTREAM** · [Published hardware list](https://proprietarylegal.github.io/volta-v100-research/hardware.html) specifies SFF-8654 8i to 8i, 74 pins, one run per GPU. **MAKER** · [Broadcom cable guide](sources/pcie/INDEX.md#cable-guide-for-raid-controller-cards-and-hbas) shows SlimSAS x8, dual x4 Mini SAS HD SFF-8643 breakouts and 1 m assemblies for specified controllers. A shell that mates proves neither PCIe wiring nor reach. Verify lane order, sidebands, clock and reset on both ends. Use the carrier's power drawing separately. Suqiao slide 5's SFF-8654 power label conflicts with its topology and dedicated supply connectors. Do not use it as a pinout.

**MAKER** · [TI SNLA401 p. 1](sources/pcie/INDEX.md#implementing-the-pcie-design-with-signal-conditioning-devices) describes redrivers equalizing loss, up to 16 dB in its example, and retimers recovering clock and data, up to 28 dB for its Gen4 example. Neither specifies a Gen3 GPU cable length. Budget traces, connectors and cable together. Verify both directions under load.

## Diagnostics

Read-only inspection on an authorized host. Use the GPU **and every upstream bridge** as separate `BDF` values.

```sh
nvidia-smi topo -m
nvidia-smi topo -mp
nvidia-smi topo -p2p r
nvidia-smi topo -p2p w
nvidia-smi -q
nvidia-smi --query-gpu=index,pcie.link.gen.current,pcie.link.width.current --format=csv
lspci -Dtv
lspci -Dvv -s "$BDF"
cat "/sys/bus/pci/devices/$BDF/numa_node"
journalctl -k -b | grep -Ei 'AER|PCIe Bus Error|NVRM: Xid'
```

1. Compare `LnkCap` with `LnkSta` during traffic. Compare `DevCap` with `DevCtl` MPS/MRRS. An x16-capable GPU wired x8 can legitimately say downgraded. Idle rates can fall [SMI, PCI](sources/nvlink/INDEX.md#nvidia-system-management-interface).
2. Inspect `CESta` for receiver, BadTLP, BadDLLP, rollover and timeout, `UESta` for completion timeout, unsupported request and surprise down. Record masks and severity. Compare before/after counts and the reporting port [bridge extract](sources/pcie/INDEX.md#muse-pci-endpoint-capture-selected-fields), [Linux AER](sources/pcie/INDEX.md#pci-express-advanced-error-reporting-driver-guide). Unreadable registers or absent OS reporting leave the check inconclusive.
3. In `nvidia-smi -q` compare Replays Since Reset and Replay Number Rollovers before/after. The [manual](sources/nvlink/INDEX.md#nvidia-system-management-interface) describes retraining after four consecutive replays. TX/RX MB/s are GPU-centric over 20 ms. **`nvidia-smi -q -d PCIE` is version-dependent**. The saved `--display` list omits PCIE. Consult installed help and use the full query.
4. Test both ways independently and simultaneously, then repeat under the expected concurrent load. Check data as well as rates [DCGM PCIe tests](sources/pcie/INDEX.md#dcgm-pcie-gpu-bandwidth-plugin). A clean AER log cannot certify the words.

## RDMA

**MAKER** · Prefer a supported NIC and GPU under one switch with peer forwarding, matching driver and peer-memory support. Check the actual topology seen by the process, BAR space and registration lifetime [GPUDirect §§11.1–11.7](sources/pcie/INDEX.md#gpudirect-rdma), [NCCL GPU-to-NIC](sources/pcie/INDEX.md#nccl-gpu-troubleshooting). For multiple hosts verify GPUDirect on each endpoint. A network path through two NICs requires explicit transport support and synchronization.

**ESTIMATE** · Suqiao's slide 6 mentions 400 Gbit/s networking. That is 400/8 = 50 GB/s. One Gen3 x8 slot can supply only 7.88 GB/s before packets. A local NIC may bypass the host uplink, but cannot deliver its advertised network rate from that slot.

## Not known, and how to find out

- **x4 and simultaneous x16 pinned results** · On actual negotiated widths measure H2D, D2H and both with independent buffers, report useful bytes per common interval, NUMA placement, command size, power and repeats.
- **Flag and doorbell** · Measure generation/ack round trips separately from dependent loads and queue submission. A host timer around an MMIO store gives issue cost only. Use a protocol analyzer for one-way observation.
- **Switch saturation and board limits** · Obtain revision-specific programming guides, strap values, loss curves and rated cooling limits. Sweep disjoint pairs versus many-to-one traffic, measuring rate, errors and temperatures per port. No generic EEPROM recipe or verified cable maximum is available here.
- **Slot placement** · Retest every direction after a slot change. Retain the 64 KiB rule until then.
