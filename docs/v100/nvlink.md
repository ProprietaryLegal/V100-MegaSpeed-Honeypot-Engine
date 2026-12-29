# V100 NVLink 2 · place ranks by the actual links

Keep tensor sums on the same NVLink board. Cross a PCIe boundary at a pipeline hand-off.
In a twelve-card test, [one direction silently lost data](pcie-pex.md#copy-fault). Check the route before issuing a copy.

[Pairs](#pairs) · [Payload](#payload) · [Latency](#latency) · [Flags](#flags) · [Collectives](#collectives) · [Carrier](#carrier) · [Counters](#counters) · [Source files and hashes](sources/nvlink/INDEX.md)

## Pairs

**MAKER** · Read each pair both ways. Numbers below belong to the cited diagram. Match by PCI device and endpoint before mapping ranks.
`NV1` and `NV2` in `nvidia-smi topo -m` count bonded links. A PCIe path between two peers on the same tray is possible. [SMI, Topology](sources/nvlink/INDEX.md#nvidia-system-management-interface)

| Machine | Double links | Single links | Evidence |
|---|---|---|---|
| DGX-1V, eight V100s | Every edge of 0–3–2–1–5–6–7–4–0 | 0–1, 0–2, 1–3, 2–6, 3–7, 4–5, 4–6, 5–7 | [NVIDIA fig. 4](sources/nvlink/INDEX.md#dgx-1-with-tesla-v100-system-architecture), [Li fig. 1B](sources/nvlink/INDEX.md#evaluating-modern-gpu-interconnect-pcie-nvlink-nv-sli-nvswitch-and-gpudirect) |
| DGX Station V100, four cards | **Slots** 1–7 and 3–5 | 1–3, 1–5, 3–7, 5–7 | [Station §2.1 and fig. 6](sources/nvlink/INDEX.md#dgx-station-ai-workstation-for-data-science-and-research-teams). Four links per GPU, 200 GB/s duplex |
| Supermicro 1029GQ-TVRT, AOM-SXMV | All six pairs, 2 × 25 GB/s each way | None | [MNL-2009 p. 16](sources/nvlink/INDEX.md#superserver-1029gq-series-user-manual), also [1028GQ-TVR(T) p. 13](sources/nvlink/INDEX.md#superserver-1028gq-series-user-manual) |
| 1029GQ-TXRT, AOM-SXM2 | 1–4 and 2–3 | Remaining four pairs | [MNL-2009 p. 15](sources/nvlink/INDEX.md#superserver-1029gq-series-user-manual) specifies **P100** here. Check the suffix before buying |

**ESTIMATE** · DGX-1V has 8 double edges and 8 single edges, or 24 physical links = 8 × 6 / 2. The other 12 pairs out of 28 lack a direct link. For example, 0→5 needs a different path. Li's benchmark explicitly relays through 1 or 4 [§3.1.1](sources/nvlink/INDEX.md#evaluating-modern-gpu-interconnect-pcie-nvlink-nv-sli-nvswitch-and-gpudirect). A peer pointer does not request that relay.

**MAKER** · Supermicro's eight-GPU X10DGO-SXMV manual calls direct connections single while drawing separate Volta lines. Use [fig. 1-2](sources/nvlink/INDEX.md#superserver-4028gr-tvrt-user-manual) and verify the matrix on that revision. Six links cannot reach seven peers directly. [Big Basin §4.3](sources/nvlink/INDEX.md#big-basin-jbog-specifications) also distinguishes Pascal and Volta wiring.

**MAKER** · DGX-2 has six NVSwitches per eight-GPU baseboard. Each GPU sends one link to each switch. Each switch uses eight local and eight cross-board ports of eighteen. One switch traversal locally, two across boards. Any one pair can use all six links. The nonblocking crossbar cannot multiply one destination's input. [NVSwitch pp. 3–4](sources/nvlink/INDEX.md#nvidia-nvswitch-the-worlds-highest-bandwidth-on-node-switch)

**MEASURED** · NVIDIA reports 1.98 TB/s total with 16 GPUs reading distinct peers [Sohigian fig. 7](sources/nvlink/INDEX.md#nvswitch-accelerates-nvidia-dgx-2). The paper rates each port at 50 GB/s duplex and the switch at 900 GB/s. The blog quotes 51.5 and 928. Use the paper's nominal GPU rates for placement. [Big Basin §4.3](sources/nvlink/INDEX.md#big-basin-jbog-specifications) gives the higher physical SERDES rate of 25.7812 Gbit/s per lane.

### Aftermarket adapters

- **MEASURED** · [Jiangrun0213](sources/nvlink/INDEX.md#双-v100-hardware-excerpt) reports NV6 on two V100-SXM2-16GB modules. [Items](sources/nvlink/INDEX.md#dual-water-cooled-32-gb-v100-sxm2-review) needed host x8/x8 bifurcation for a water-cooled dual 32 GB card. Treat these as separate builds. Check both host functions and all expected links.
- **MEASURED** · The [YMZX-4GPU-Q1](sources/pcie/INDEX.md#pex8796-board-research-comparison-and-translations) example has four mutually connected modules and x8 PCIe per module. Two such boards can communicate over PCIe. Do not assume the DGX-1V ring.
- **MAKER** · [Suqiao slides 3–5](sources/nvlink/INDEX.md#sq8796-4sxm2-nv-四路v100-sxm2算力底板) specify four fully connected V100s plus a PCIe switch. Full connectivity alone does not specify multiplicity. **ESTIMATE** · A symmetric six-link allocation gives 6 / 3 = 2 per peer. [Proposed four-card wiring](sources/nvlink/INDEX.md#four-gpu-connection-plan) uses exactly that allocation. Confirm six NV2 pairs before budgeting it.

## Payload

**MAKER** · Each link has eight differential lanes in each direction. One direction carries 25 GB/s. Up to six links give 150 GB/s out and 150 GB/s in at the same time. The **300 GB/s** rating adds both directions across all six. [DGX-1 §§3–3.1](sources/nvlink/INDEX.md#dgx-1-with-tesla-v100-system-architecture)

**MEASURED** · Zhang et al. varied `cudaMemcpyPeer` size on GCP V100s with three links between the test pair. Payload rose in **32 B** steps, two 16 B flits at a time, up to **256 B** per packet. Their counter omits metadata. Li's 16–256 B description concerns V1. Use the V2 counter result for sizing. [Zhang §4.1, figs. 3–4](sources/nvlink/INDEX.md#nvbleed-covert-and-side-channel-attacks-on-nvidia-multi-gpu-interconnect) · [Li §2.2](sources/nvlink/INDEX.md#evaluating-modern-gpu-interconnect-pcie-nvlink-nv-sli-nvswitch-and-gpudirect)

**ESTIMATE** · One 16 B header plus the observed payload granularity gives the following *model*. NVIDIA documents the header, optional address extension and byte enables for **V1** [Hot Chips slide 17](sources/nvlink/INDEX.md#pascal-gpu-with-nvlink). V2 overhead by opcode remains open. This calculation omits replies, extra fields, idle traffic and retries.

| Useful bytes | Payload bytes | Useful / (payload + assumed header) |
|---:|---:|---:|
| 4 | 32 | 4 / 48 = 8.3% |
| 32 | 32 | 32 / 48 = 66.7% |
| 128 | 128 | 128 / 144 = 88.9% |
| 256 | 256 | 256 / 272 = 94.1% |

Combine contiguous transfers. Publish a single completed tile when possible. The table cannot predict the wire cost of an atomic or an individual flag store.

| MEASURED · large peer transfers | One way | Both ways together |
|---|---:|---:|
| Dell C4130 K, V100 SXM2, CUDA P2P, 2017 [table 3](sources/pcie/INDEX.md#hpc-applications-performance-on-v100) | 47.88–47.96 GB/s per pair | No simultaneous matrix printed |
| Suqiao SQ8796, EPYC 7K62, June 2026 [slides 8–10](sources/nvlink/INDEX.md#sq8796-4sxm2-nv-四路v100-sxm2算力底板) | 48.48 GB/s | 96.9 GB/s |
| Li, DGX-1V, one link / two links [fig. 15D,F](sources/nvlink/INDEX.md#evaluating-modern-gpu-interconnect-pcie-nvlink-nv-sli-nvswitch-and-gpudirect) | ≈20 / 40 GB/s | ≈40 / 80 GB/s |

Dell's 143.71 GB/s is the sum of three separate cells. Suqiao's pair exceeds 94.1% of nominal 50 GB/s. Neither validates the header model. Compare raw and data counters over the same workload. External results here and below have no assumed power limit or repeat count.

## Latency

| MEASURED · operation | Result | What was timed |
|---|---:|---|
| GPU read of another V100, DGX-2 | ≈560–640 and ≈740–820 **cycles** | Dutta et al., [§3.1 and fig. 8](sources/nvlink/INDEX.md#spy-in-the-gpu-box-covert-and-side-channel-attacks-on-multi-gpu-system), device clock, cold and repeated access. The legend labels the faster remote cluster DRAM and the slower L2. Keep both ranges without assigning hits or converting to ns |
| Shortest direct P2P message, DGX-1V | ≈9 µs, ≈3× that with manual relay | Li et al. [§3.1.1](sources/nvlink/INDEX.md#evaluating-modern-gpu-interconnect-pcie-nvlink-nv-sli-nvswitch-and-gpudirect), CUDA events. Little change through 64 KB, bandwidth approaches its plateau around 4 MB [§3.1.4](sources/nvlink/INDEX.md#evaluating-modern-gpu-interconnect-pcie-nvlink-nv-sli-nvswitch-and-gpudirect) |
| Summit V100 device-to-device | 24.97 ± 0.16 µs direct, 27.44 ± 0.14 µs otherwise | Siefert et al. [table 6](sources/nvlink/INDEX.md#latency-and-bandwidth-microbenchmarks-of-us-department-of-energy-systems-in-the-june-2023-top500-list), mean and standard deviation over 100 runs |

A transfer timer includes work outside a single load. No isolated Volta remote store-completion or returning atomic latency was established by these measurements.

## Flags

**MAKER** · [CUDA §§3.2.9.3–5, 7.5, 7.14](sources/nvlink/INDEX.md#cuda-c-programming-guide-multi-device-fences-and-atomics), [CUDA memory model §§5.8.2–4](sources/nvlink/INDEX.md#cuda-c-memory-model), [PTX §§8, 9.7.9.1](sources/nvlink/INDEX.md#ptx-isa-memory-consistency-and-cache-operators).

1. At startup query `cudaDeviceCanAccessPeer(src,dst)` for every accessing device. Enable each required direction from that device with `cudaDeviceEnablePeerAccess`. A kernel may then load or store the peer allocation. Peer copies can use the direct path. An asynchronous copy moves bytes, a kernel can also transform or reduce them.
2. For concurrent GPU access to an atomic in device memory check `cudaDevP2PAttrNativeAtomicSupported` with `cudaDeviceGetP2PAttribute` on every accessing pair. A plain `atomicAdd` is device-scope and relaxed. Check the operation, type and system scope before choosing a peer atomic.
3. Finish **all** producing threads' writes. Use a block barrier for one block, or a real dependency joining every producer. One lane's fence cannot collect unfinished blocks. Publish a new generation with a system-scope release store. Consumers acquire that generation at system scope before reading. Acknowledge consumption before slot reuse. Keep the wait under the engine watchdog.
4. For copies, queue an event after the copy on the producing stream and wait for that event on the receiving stream before consuming. CUDA permits cross-device `cudaStreamWaitEvent`. Compare the generation and content separately. A fence orders accesses, `volatile` alone supplies no handshake.

**MEASURED** · Dutta et al. observed remote data cached in the **owner's L2**, with the requester's L2 bypassed [figs. 3–5, 8](sources/nvlink/INDEX.md#spy-in-the-gpu-box-covert-and-side-channel-attacks-on-multi-gpu-system). Their load path bypasses L1. Do not generalize to every instruction. **MAKER** · PTX cache operators are hints. Texture and `ld.global.nc` lie outside that memory model. Keep mutable flags off those paths. [Volta p. 24](sources/nvlink/INDEX.md#tesla-v100-gpu-architecture) describes CPU caching with CPU mastering. That provides no guarantee of coherence between private GPU caches.

## Collectives

**MEASURED** · Li et al., DGX-1V, 16 GB V100s, CUDA 9, NCCL v2 rings. Approximate plot readings for all-reduce [table 1, figs. 18–21](sources/nvlink/INDEX.md#evaluating-modern-gpu-interconnect-pcie-nvlink-nv-sli-nvswitch-and-gpudirect). Bandwidth is the paper's reported collective metric at 1 GB. Startup is a separate tiny-message test.

| Ranks | Startup | Reported bandwidth | Placement |
|---:|---:|---:|---|
| 2 | ≈13 µs | ≈22 GB/s | Check the actual edge |
| 4 | ≈28 µs | ≈80 GB/s | Keep a connected quartet |
| 8 | ≈58 µs | ≈130 GB/s | Use the double-link backbone and parallel rings [DGX-1 fig. 13](sources/nvlink/INDEX.md#dgx-1-with-tesla-v100-system-architecture) |

Five ranks dropped close to the graph floor. Test the exact subset. Wang et al. packed spanning trees on AWS p3.16xlarge. Broadcast at 500 MB gained 2× geometrically across placements, up to 6×. At eight ranks both all-reduce bars are near 65 GB/s [Blink §5.2, figs. 14, 16](sources/nvlink/INDEX.md#blink-fast-and-generic-collectives-for-distributed-ml). Keep each paper's units and denominator.

**MEASURED** · [Suqiao slide 9](sources/nvlink/INDEX.md#sq8796-4sxm2-nv-四路v100-sxm2算力底板), four GPUs, `all_reduce_perf -b 1m -e 8g -f 2 -g 4`, reports 97.2754 GB/s mean and 123.4 peak bus bandwidth. **ESTIMATE** · [NCCL tests](sources/nvlink/INDEX.md#performance-reported-by-nccl-tests) use `algbw = bytes / time` and `busbw = algbw × 2(N−1)/N` for all-reduce. Divide the four-rank figures by 1.5 for ≈64.85 and 82.27 GB/s algorithm bandwidth.

**MEASURED here** · [PLI Labs, four linked cards](sources/nvlink/INDEX.md#exchange-kernel-on-four-linked-cards-result-excerpts), 2026-12-23, four V100-SXM2-32GB, 185 W each, 1,053 MHz memory. At 4,092 rows each rank needed only a quarter of a roughly 40 MiB sum.

| Method | Median time |
|---|---:|
| Peer scatter, fence per thread | 1.65 ms |
| Rebuilt with one fence per block | 0.47 ms |
| Separate sending and receiving blocks | 0.36 ms vs 0.64 ms for NCCL's full sum |
| Gather after that change | 0.36–0.39 ms vs 0.36–0.37 ms NCCL |

Test every row count and a late peer. The final test caught six deliberately damaged builds. Choose scatter only where consumers need their own slice. For pure movement, measure receiving work beside the copy [PCIe overlap](pcie-pex.md#overlap). These results do not isolate NVLink copy-engine speed.

## Carrier

**MAKER** · [V100 data sheet](sources/nvlink/INDEX.md#v100-tensor-core-gpu-data-sheet) rates SXM2 at 300 W and PCIe at 250 W. [Big Basin §10.1](sources/nvlink/INDEX.md#big-basin-jbog-specifications) takes 12.5 V nominal at light load. [Benchoff's continuity map](sources/nvlink/INDEX.md#reverse-engineering-the-nvidia-sxm2-socket) identifies **12 V** on the module. [L4rz's 48 V discussion](sources/nvlink/INDEX.md#running-sxm2-sxm3-and-sxm4-gpus-in-consumer-pcs) concerns later hardware. No 48 V SXM2 input is established. **ESTIMATE** · 4 × 300 W = 1,200 W for the modules alone, equivalent to 100 A at 12 V before losses and carrier loads.

| Community evidence · [Pigeon Labs](sources/nvlink/INDEX.md#reference-status-and-next-steps) | Check against the exact PCB |
|---|---|
| [Connector A](sources/nvlink/INDEX.md#connector-a-contact-table-first-nine-fields) | PCIe TX/RX, 12 V e.g. A22, ground, PERST# E18, PCIe reference E7/F7 at 100 MHz |
| [Connector B](sources/nvlink/INDEX.md#connector-b-contact-table-first-nine-fields) | NVHS TX/RX, reference E20/F20 at 156.25 MHz. [Two-card plan](sources/nvlink/INDEX.md#two-gpu-connection-plan) pairs groups 0↔3, 1↔2, 4↔5 |
| [Pad convention](sources/nvlink/INDEX.md#v100-sxm2-pad-conventions) | Verify mating orientation and polarity. Only 128 of 192 NVHS data contacts compared with the partial dual carrier. Software link IDs remain unmapped |

The pad assignments are community observations and design proposals. **ESTIMATE** · The comparison covers 128 / 192 = two thirds of data contacts. [OpenPOWER electrical reference](sources/nvlink/INDEX.md#advanced-accelerator-adapter-electro-mechanical-specification) has its own power sequence. Neither reference qualifies a new PCB.

Connector A pads B7 and A39 have disputed presence versus ground assignments. The working dual carrier even uses the opposite reference polarity to the B/E20 convention [contact notes](sources/nvlink/INDEX.md#connector-b-contact-table-first-nine-fields). Check the board drawing before using either table.

A working carrier needs both clocks, routed differential pairs, reset and power sequencing, host PCIe paths, cooling and correct mechanical support. Check connector seating and standoff depth [Krizis2003's build](sources/nvlink/INDEX.md#локальный-ии-сервер-на-v100-собирание-шишек). A PCIe-only adapter can enumerate while leaving the NVLink connector empty. Check both endpoints before blaming training. [Board designers](sources/nvlink/INDEX.md#designing-an-open-source-4-v100-sxm2-nvlink-backplane-page-2) identify differential impedance, pair matching and via discontinuities as routing concerns.

**MAKER** · On DGX-2 and HGX-2 the kernel driver enables links and Fabric Manager configures the fabric after boot. Early or failed initialization can return `cudaErrorSystemNotReady` [Fabric Manager, Initializing NVSwitch and NVLink](sources/nvlink/INDEX.md#fabric-manager-initialization-and-link-failures). This requirement concerns switched systems. DCGM observes link state and cannot bring a link up.

## Counters

Read only. Check the installed help first [SMI, Nvlink](sources/nvlink/INDEX.md#nvidia-system-management-interface).

```sh
nvidia-smi topo -m
nvidia-smi topo -p2p a
nvidia-smi nvlink -h
nvidia-smi nvlink -s
nvidia-smi nvlink -p
nvidia-smi nvlink -c
nvidia-smi nvlink -e
nvidia-smi nvlink -gt d
nvidia-smi nvlink -gt r
```

- **MAKER** · Match state, remote PCI endpoint and capabilities to the board drawing. An intentionally unused port can be disabled. An expected link down, new CRC flit/data errors, replay or recovery increments require investigation at both ends [DCGM](sources/nvlink/INDEX.md#topology-and-nvlink). [Xid 74](sources/nvlink/INDEX.md#xid-errors) may originate at the far GPU.
- **ESTIMATE** · Compare before/after TX and RX separately. Data `d` and raw `r` include different bytes. For supported totals use `ΔKiB × 1024 / elapsed seconds / 10⁹` GB/s. Compare sender TX to receiver RX without adding the same bytes twice.
- **MAKER** · [NVML NvLink methods](sources/nvlink/INDEX.md#nvml-api-nvlink-methods) include `nvmlDeviceGetNvLinkState`, `nvmlDeviceGetNvLinkRemotePciInfo_v2`, `nvmlDeviceGetNvLinkCapability` and `nvmlDeviceGetNvLinkErrorCounter`. For the legacy `nvmlDeviceGetNvLinkUtilizationCounter` record control units and filters first. Check return codes and driver support. Unsupported or reset counters give an inconclusive interval.

## Not known, and how to find out

- **Write, atomic and flag latency** · On a reserved pair time dependent reads, acknowledged stores and returning system-scope atomics separately with the device clock. Record empty-loop cost, clocks, contention, topology and percentiles. Acknowledgement includes a return trip.
- **Protocol and training** · Compare data/raw deltas across packet boundaries and directions. Obtain the revision's clock, loss and reset limits and training log from the board maker before attributing a failure.
- **Two- and eight-rank curves** · Sweep the same payloads with copy engine, peer push, ring and tree. Report useful bytes, receiver slowdown, power, repeats and correctness per pair. Between boards, record PCIe traffic too.
