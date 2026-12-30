# CUDA 12.8 for V100 • sm_70

[Instruction support](#instruction-support) · [Tensor tile](#tensor-tile) · [Occupancy](#occupancy-and-placement) · [Memory](#loads-and-stores) · [Flags](#barriers-and-flags) · [Streams](#streams-and-events) · [Graphs](#graphs) · [Costs](#launch-and-layer-times) · [Math](#numerics) · [Build](#compiler-and-tools) · [SASS](#volta-instruction-list)

[Manuals and evidence keys](sources/kernels/INDEX.md) · [Papers](sources/architecture/INDEX.md) · [Hardware, clocks and latency tables](architecture.md) · [Engine rules](../DESIGN.md#rules-of-the-machine)

## Instruction support

**MAKER** [PTX 8.7 §§9.7.3–9, 9.7.13–16](sources/kernels/INDEX.md#ptx), especially the target notes on pp. 445–446. **MEASURED** [ASM](sources/kernels/INDEX.md#asm) gives selected successes, errors and disassembly from NVIDIA ptxas 12.8.93. Version numbers below are SM targets. An unavailable PTX instruction fails assembly. A library can still provide a software implementation of an operation.

| Need | What compiles on 70 | Boundary or cost |
|---|---|---|
| Half matrix multiply | WMMA M×N×K = 16×16×16, 8×32×16 or 32×8×16. Direct `mma.sync.aligned.m8n8k4` with half inputs. | FP16 16×8×8 requires 75, 16×8×16 requires 80. Use Volta's four products per warp. |
| Integer dot product | `__dp4a` and `__dp2a_lo/hi`, scalar integer path. Unpack low bits with shifts, `lop3` and byte permutes. | INT8 WMMA starts at 72. INT8 MMA 8×8×16, INT4 8×8×32 and XOR-popcount 8×8×128 start at 75. `cvt.pack` needs 72. |
| Wide accumulators | FP32 accumulation of half products. Scalar DFMA for FP64. | FP64 tensor 8×8×4, BF16, TF32 and structured sparse `mma.sp` require 80 or later. |
| Packed half | `__half2`, `__hfma2`, scalar half conversions. | `cvt.rn.f16x2.f32` requires 80. ASM observed two F2F and one PRMT on 70 for two separate conversions and a pack. |
| BF16 | Store bits, widen by placing the word in the high half of an FP32 word with zeros below. Round explicitly when narrowing. | BF16 pair convert and FMA require 80, packed add requires 90. A first assembler error naming 75 proved insufficient [ASM]. |
| FP8 / FP6 / FP4 | Decode packed data in registers. Test scaling, saturation and special values against the format. | E4M3/E5M2 conversion and MMA require 89. PTX 8.7 ordinary MMA with E2M1, E2M3 or E3M2 specifies 120a. |
| Matrix movement | `ld.shared`, registers, `shfl.sync`, `st.shared` | `ldmatrix` and `movmatrix` need 75, `stmatrix` needs 90. No automatic transpose of arbitrary shared data. |
| Warp operations | `__ballot_sync`, `__match_any_sync`, `__match_all_sync`, `__shfl_*_sync` and `__nanosleep` | `redux.sync` and integer `__reduce_*_sync` start at 80. **ESTIMATE** full warp tree log₂(32) = 5 shuffle-plus-combine stages [PG §§10.19–23]. |
| Copy and wait | `cuda::memcpy_async` can stage through registers. `cuda::barrier` uses software [PG §§10.26–27]. | Count a load and store per staged vector. Hardware `cp.async` and `mbarrier` require 80. Bulk copies and tensor memory accelerator require 90. |
| Block and grid | `bar.sync`, `bar.warp.sync`, cooperative grid sync | Clusters, distributed shared memory and programmatic dependent launch require 90 [PG §§5.2, 6.2.8.6]. DPX intrinsics use software below 90 [PG §10.25]. |
| Later tensor engines | Explicit register fragments on 70 | Warpgroup `wgmma` and `tcgen05` are architecture-specific, starting with 90a and 100a respectively [PTX §§9.7.15–16]. |
| Uniform values | Ordinary R and P registers, `LDC` or direct `c[bank][offset]` operands | No Turing uniform UR/UP register file or ULDC in the Volta table [BU §§6.2–3, JT §3.5]. `LDCF` has no entry there or portable PTX spelling. |

Do not use a generic “Volta” opcode list to admit an instruction. BU combines 70 and 72 and includes IMMA. Build the exact form against 70 with live inputs and outputs. Check the cubin even for successful assembly. An unused vector lane vanished in [ASM].

## Tensor tile

**MAKER** [PG §10.24](sources/kernels/INDEX.md#pg), [VT §1.4.2](sources/kernels/INDEX.md#vt). For WMMA give a warp a whole output tile. Initialize C once, advance A and B by a K tile, load both fragments and call `mma_sync` before advancing again. Store once after the loop.

- All 32 lanes execute each warp matrix operation with matching parameters. Zero-fill tails and predicate the ordinary final stores through a complete temporary tile. Never return early from a participating lane.
- WMMA load/store base alignment is 256 bits (32 bytes). Leading dimension in **elements** must be a multiple of eight halves or four floats. Keep each offset aligned too.
- WMMA fragment layout is opaque and can differ between 70 and 75. Pass a stored matrix across that compilation boundary. Use explicit PTX for a lane-dependent epilogue.

### Where each lane goes

**MAKER** [PTX §9.7.14.5.1, figs. 45–50]. For `mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32`, let `l` be the linear lane ID, `q = (l >> 2) & 3` and `r = (l & 3) + 4*(l >> 4)`. Coordinates are local to product `q`. Lanes 0–3 with 16–19 own product 0. Add four to every lane for the next product.

| Fragment per lane | Registers | Coordinates |
|---|---|---|
| A, row major | 2 packed 32-bit words | Row `r`, K indices 0, 1, 2, 3 in order |
| B, column major | 2 packed words | Column `r`, K indices 0, 1, 2, 3 in order |
| C or D, float | 8 floats, index `i` from 0 to 7 | Row `4*(l>>4) + (l&1) + (i&2)`, column `(i&4) + (l&2) + (i&1)` |
| C or D, half variant | 4 packed words, half index `i` from 0 to 7 | Row `r`, column `i` |

**ESTIMATE** Place the four 8×8 results in one 16×16 tile by adding `8*(q>>1)` to A/output rows and `8*(q&1)` to B/output columns. Duplicate A across the two column groups and B across the two row groups. That covers 32 × 8 = 256 outputs. Advance K by four. [ASM](sources/kernels/INDEX.md#asm) shows four HMMA steps for float sums and two for half. [Rounding matters](architecture.md#tensor-cores).

Stage coalesced strips into shared memory if the block reuses them. Load the next strip into registers while computing the current one. Synchronize after filling shared memory and before reusing it. Double buffering trades capacity for overlap. Check register spills and active blocks for both versions [VT §§1.4.1, 1.4.3, BP §12.2.3].

## Occupancy and placement

**MAKER** [PG table 24, §§17.5.10.3, 19.6, VT §1.4.1.3]. Limits for 7.0, per device unless specified.

| Resource | Limit |
|---|---|
| Grid dimensions x, y, z | 2³¹−1, 65,535, 65,535 blocks |
| Block dimensions x, y, z | 1,024, 1,024, 64 with at most 1,024 threads total |
| Per SM | 32 blocks, 2,048 threads, 64 warps of 32 lanes |
| 32-bit registers | 65,536 per SM and per block, 255 per thread |
| Shared memory | 96 KiB per SM and per block, static allocation up to 48 KiB |
| Local memory | 512 KiB per thread, device memory backing |
| Constant memory | 64 KiB, listed working set 8 KiB per SM |
| Kernel arguments | 32,764 bytes including padding via constant memory on this toolchain |
| Concurrent grids | Up to 128. No guarantee of overlap. |

**MAKER** [PG §19.6.4, DA §§6.22, 6.25]. For more than 48 KiB use `extern __shared__` and set `cudaFuncAttributeMaxDynamicSharedMemorySize` in bytes at startup. Include static storage when checking the total. Supply actual dynamic bytes in each launch. Set `cudaFuncAttributePreferredSharedMemoryCarveout` separately. A 50% hint requests 48 KiB and rounds up to 64 from 0/8/16/32/64/96. It is a preference. Use [one split](../DESIGN.md#rules-of-the-machine) and verify it in the profiler.

**MAKER** [BP §13.1]. Registers allocate in groups of 256 per warp. At 37 per thread the guide gives 12 blocks of 128 threads (75%) or four of 320 (rounded to 63%). **ESTIMATE** 4 × 320 / 2,048 = 62.5% and ceil(37 × 32 / 256) × 256 = 1,280 registers per warp. Partition limits further constrain packing. Query `cuOccupancyMaxActiveBlocksPerMultiprocessor` with the loaded function, actual threads and shared bytes. Compare elapsed time and spills before trading registers for more warps.

**MAKER** [PG §§5.2, 11.7–8]. Blocks can run in any order. **MEASURED** [Bristol p. 50](sources/architecture/INDEX.md#bristol) observed even SMs first, then odd SMs in one V100 experiment. Neither SM number nor arrival order can assign work to a particular chip region.

- For `grid.sync()` check cooperative launch support and use `cuLaunchCooperativeKernel`. Cap the grid at active blocks per SM × available SM count, then loop over the remaining work. Every member must reach the barrier.
- For a pair of ordinary grids, independent streams allow overlap. A waiting consumer can occupy the last slot needed by its producer. Use an event edge for a dependency or one cooperative grid for a true rendezvous. Priorities cannot guarantee progress.
- Multi-device cooperative launch was deprecated in CUDA 11.3. It requires matching devices and grids with identical function code and launch dimensions. Prefer explicit transfers and events [PG §11.8].

**MAKER** [Args, compatibility](sources/kernels/INDEX.md#args). Crossing 4,096 argument bytes requires CUDA 12.1 or later and driver R530 or later. Rebuild and link all device objects together with a compatible toolkit.

## Loads and stores

**MAKER** [PG §§10.10–12, PTX §§9.7.9.1–2, tables 30–32]. Use naturally aligned 1, 2, 4, 8 or 16 byte words. Count distinct 32 B sectors per warp instruction. **ESTIMATE** 32 contiguous aligned floats take 128 / 32 = 4 sectors. Starting one float later reaches five [BP §12.2.1]. Verify vector widths in SASS.

| CUDA C++ | PTX | Use |
|---|---|---|
| `__ldca` | `ld.global.ca` | Normal allocation at all levels for reuse |
| `__ldcg` | `ld.global.cg` | Cache at L2, bypass L1 |
| `__ldcs` | `ld.global.cs` | Streaming, evict first |
| `__ldlu` | `ld.lu` | Last use of local data. Same policy as .cs for global data. |
| `__ldcv` | `ld.global.cv` | Discard and refetch a matching system memory line |
| `__ldg` | `ld.global.nc` | Read-only path. Keep data immutable during the grid. |
| `__stwb` | `st.global.wb` | Normal write-back at coherent levels |
| `__stcg` | `st.global.cg` | Global levels only |
| `__stcs` | `st.global.cs` | Streaming output, evict first |
| `__stwt` | `st.global.wt` | Write through L2 for system memory |

**MAKER** [PTX §§8.1, 9.7.9, PG §6.2.3]. Global L2 is coherent across SMs. Separate L1s can hold stale data. The driver invalidates global L1 lines between dependent grids. Texture, surface and `.nc` accesses lie outside the ordinary PTX memory model. Cache hints provide no ordering. Keep flags off the read-only path.

**MAKER** [PG §10.11] lists no CUDA `__ldnt`. **MEASURED** [ASM, load/store cases]. PTX `.nt` was rejected. For single-use loads test `.cs` against `.L1::no_allocate`. Other L1 hints include `evict_first` and `evict_last`. `prefetch.global.L2` produced CCTL. **MAKER** [PTX ld target notes]. L2 prefetch-size hints 64/128 B need 75, 256 B and L2 policy handles need 80. L2 persistence windows start at 8.0.

## Barriers and flags

**MAKER** [VT §1.4.1.2, PG §§8.4.3, 10.5–6, 10.19–22, PTX §9.7.13]. Volta schedules threads independently. A lane can advance past a neighbor's shared write.

- Compute the participating mask with a ballot before divergence. Every named live lane must execute the matching collective with that mask. Read only participating source lanes. Votes and shuffles do not order memory. Use `__syncwarp(mask)` between shared writes and reads, and again before overwrite.
- Use `__syncthreads()` across warps, only under a block-uniform condition. The count, and, or variants also reduce a predicate. Throughput is 16 participating threads/SM/clock. This gives no fixed wait time.
- PTX provides 16 named block barriers, IDs 0–15. An explicit participant count is in threads, a multiple of 32. `bar.arrive` signals without waiting for other warps. Keep barrier ownership distinct from compiler-generated barriers.
- `__threadfence_block()`, `__threadfence()` and `__threadfence_system()` order a calling thread's accesses at block, device and system scope. None waits for the other writers. `volatile` forces memory accesses. It supplies neither a data-race exemption nor acquire/release [PG §17.5.3.3, PTX §8].

### Publish one round

**MAKER** [PG §10.14, PTX §8, MM](sources/kernels/INDEX.md#mm). For complete kernels, enqueue in the same stream or record an event after the producer and wait before the consumer. For concurrent participants that can make progress, use one aligned atomic epoch per slot.

1. Write the payload first. Within one producer block, synchronize all writers. Then one lane release-stores the new epoch. A single block barrier cannot gather multiple blocks. Use a kernel boundary or a cooperative grid barrier for that.
2. Acquire-load the same flag at a scope covering **both** ends. Read only after observing the expected epoch. If one consumer lane checks for its block, synchronize that block before the others read.
3. Acknowledge completion before reuse. Carry the round number with the result to detect stale slots [DESIGN rules 5–7](../DESIGN.md#rules-of-the-machine).

For an unsigned 32-bit device word, the two sides in different device functions use these CUDA 12.8 operations [Programming Guide, chapter 10, sections 14.3.2 and 14.3.4]. Scope and order must be compile-time literals.

```cpp
// Producer leader after every payload writer has finished
__nv_atomic_store_n(flag, epoch, __NV_ATOMIC_RELEASE, __NV_THREAD_SCOPE_DEVICE);

// Consumer checks before reading the payload
unsigned seen = __nv_atomic_load_n(flag, __NV_ATOMIC_ACQUIRE, __NV_THREAD_SCOPE_DEVICE);
```

Legacy `atomicAdd` is relaxed. A separate counter increment alone cannot publish preceding writes. The new API permits 16-byte load/store on 70, while 128-bit compare-and-swap needs 90 [PG §10.14]. **MEASURED** [ASM] shows the same LDG for relaxed and acquire on this target, with an extra CCTL invalidation for acquire. That distinction disappears if one checks only the load mnemonic.

### Across devices and the host

**MAKER** [MM, Atomicity](sources/kernels/INDEX.md#mm), [PG §§6.2.6.3, 6.2.9, DA §§6.14, 6.17, 6.31](sources/kernels/INDEX.md#da).

- **GPU to GPU.** For legacy allocations, check the result of `cuDeviceCanAccessPeer(&can, reader, owner)` and enable `cuCtxEnablePeerAccess` in the reader's current context toward the owner. Reverse access is a separate grant. The kernel dereferences a remote pointer through the available interconnect. Unified addressing alone grants no permission.
- For a GPU-resident flag accessed concurrently from different GPUs, use system scope and check `CU_DEVICE_P2P_ATTRIBUTE_NATIVE_ATOMIC_SUPPORTED` in each accessing direction to the owner. Copy capability alone says nothing about atomicity. For an ordered copy use producer event → peer copy → completion event → consumer. Apply the engine's 64 KB chunk rule on the affected path [DESIGN rule 8].
- **CPU to GPU.** Prefer a pinned transfer and completion event before host reuse. For mapped host memory obtain the device pointer, use system scope on GPU and matching atomics on CPU. MM distinguishes naturally aligned 1/2/4/8-byte atomic loads and stores from read-modify-write. Require `hostNativeAtomicSupported` for mapped host RMW. For managed memory check `concurrentManagedAccess`. PG's warning about host-visible atomics rules out assuming that every mapping supports every operation.
- **Virtual memory.** Query granularity, reserve virtual space with `cuMemAddressReserve`, obtain physical backing with `cuMemCreate`, then `cuMemMap`. Grant permissions explicitly to each device including the owner with `cuMemSetAccess`. Keep addresses stable for graph replay. After all users finish, unmap, release outstanding handles and free the reservation. A physical handle, mapping and reservation each have their own lifetime.

## Streams and events

**MAKER** [DA chapters 2–3 and §§6.18–19, PG §§6.2.8.5, 6.2.8.8, 6.2.9.3]. A stream orders its commands. Separate streams can overlap. The legacy null stream synchronizes with blocking streams in the context. Use explicit `CU_STREAM_NON_BLOCKING` queues. Per-thread default streams have different semantics. Avoid implicit synchronization from allocations and initialization in a round.

- Query the priority range. Lower numbers give pending compute work higher priority. This is a hint, with no guarantee of preemption or copy priority.
- `cuEventRecord` captures work already submitted to its stream. `cuStreamWaitEvent` orders subsequent work after the recording visible when the wait was issued. Re-recording leaves earlier waits unchanged. An unrecorded event represents empty work. Record before submitting the wait.
- Record an event in its own context. A stream can wait across devices. Use events with timing disabled for ordering. For duration, bracket work with timed events on one device, wait for completion and call `cuEventElapsedTime`. Other traffic can stretch the interval. Measure CPU enqueue time separately.
- Check submission and completion. Earlier asynchronous failures can surface at a later API. Distinguish `CUDA_ERROR_NOT_READY` from a fault [DA §§6.18–19].

### cuStreamWaitValue and cuStreamWriteValue

**MAKER** [DA pp. 78–79 and §6.21]. Use the 32-bit or 64-bit function suffix with an aligned device pointer. For registered host memory use `cuMemHostGetDevicePointer`. Managed allocations are excluded. Query device attributes before preparing a queue.

| Operation | Meaning |
|---|---|
| Default GEQ | Signed same-width difference `word − target >= 0`. Keep outstanding epochs within half the counter range. |
| EQ / AND / NOR | Exact equality / any common set bit / any common zero bit. EQ can miss a skipped epoch. |
| Wait FLUSH | Makes ordered, already arrived remote writes visible downstream on supporting hardware. It cannot fix a writer that publishes early. |
| Write default | Stream-scoped system fence before the write. v2 disallows NO_MEMORY_BARRIER. |

Check `CAN_USE_64_BIT_STREAM_MEM_OPS`, `CAN_USE_STREAM_WAIT_VALUE_NOR_V2` and `CAN_FLUSH_REMOTE_WRITES` under `CU_DEVICE_ATTRIBUTE_`. CUDA cannot see ordering inferred solely from these values. Express dependencies between CUDA tasks with events too. A scheduler can otherwise serialize a waiting task ahead of its producer.

### A program that waits holds back one that needs the whole card

**MEASURED** in this engine, 2026-12-29, V100-SXM2-32GB, 185 W, 877 MHz HBM, driver 580. Programs of different queues share the card only while the registers, the shared memory and the block places of its 80 processors
have room for both. A program whose blocks all wait for each other has to stand on the card whole before any of it can go on.

- Such a program of 160 blocks of 256 threads with about 108 live registers a thread, two blocks on each processor, was started beside a program of one thread that waited for a word. It did not begin until the waiting
  program had ended. The same program with few registers went through beside it.
- Beside a queue that waited for the same word with `cuStreamWaitValue32` it went through in 35 us, as long as it takes alone. That queue went on 6 to 8 us after the word, 17 at the longest of 200.
- In a server of twelve cards it had kept rounds of different chats from running at the same time: one round every 12.99 ms while the last board's answer was waited for by a program, one every 4.84 ms since a queue waits.

So let a queue or the processor wait for another card, never a program, whenever anything else may run on that card in the meantime.

## Graphs

**MAKER** [PG §6.2.8.7, DA §6.24]. Capture a repeated round after allocation and warm-up. Instantiate and upload once. Replay on a stream. One executable serializes its own launches even across streams. Concurrent instances need separate executable graphs where allowed, separate mutable state and safe scratch ownership.

- Begin capture on a non-legacy stream. Fork with recorded events and waits, rejoin every participating stream and end on the origin. Captured operations become nodes. They do not run during capture.
- Encode kernels, copies, sets and dependencies. Avoid synchronous APIs, querying captured work and implicit legacy-stream interactions. On invalidation end capture and report the failure. Discard the invalid graph.
- Kernel argument values, including pointer values, are captured. Update the contents of a stable buffer before its node. Changing a host variable later does not change a captured value. Use a permitted node parameter update or check the result of a topology-compatible graph update.
- Device-side launch has separate restrictions [PG §6.2.8.7.7]. It needs explicit device-launch instantiation, one device, upload and restricted kernel, copy, set or child nodes. Host replay of a recorded round needs none of the device-side launch machinery.

## Launch and layer times

**MEASURED** unless stated. Different rows measure different intervals. Power and repeat count are unspecified unless listed. See [PLI conditions](sources/kernels/INDEX.md#pli).

| Source and test | Time | Decision |
|---|---|---|
| [Bristol fig. 4.2](sources/architecture/INDEX.md#bristol), 16 GiB V100, CUDA 9, empty async | ≈2.65 µs | Separate submission from a round trip. |
| [Gray](sources/kernels/INDEX.md#gray), CUDA 10.1 V100, 500,000 values, 512 threads, 1,000 rounds × 20 kernels | 2.9 µs GPU. Wall time per kernel 9.6 µs waiting each time, 3.8 waiting once per round, 3.4 graph | Capture and instantiation ≈400 µs, first launch ≈33% slower. Amortize both. |
| PLI, December 2026, SXM2 32 GB, CUDA 12 | Empty launch 1.95 µs warm, 4.7–5.3 inserted in a layer | Measure at the intended call site. |
| PLI, same series | Chain gaps 0.3–0.6 µs, fork and join gaps 3.5 and 3.3 µs | A fork needs enough independent work to pay for both gaps. |
| PLI, six-row layer | 326 µs alone, 327–328 with one polling block, 1,665 with 18 on one host line | Prefer one polling block or a device-side flag. |

**MAKER** [Hoffman and Oh](sources/kernels/INDEX.md#ho). Repeat launch on pre-Ampere still takes O(nodes) CPU work. Do not budget the later constant-time result for V100.

**MEASURED** [PLI, Other hardware]. The observed wait-ring stall at eight connections and the scratch collision were on RTX 3090. They explain the engine rules. No V100 timing is inferred. Prepare at least as many connections as queues before CUDA initialization (that test had twelve cards' queues on one card), warm every kernel before waits and keep private scratch on one queue [DESIGN rules 1–6].

## Numerics

**MAKER** [PG §§16.1–2](sources/kernels/INDEX.md#pg), [MA, single-precision intrinsics](sources/kernels/INDEX.md#ma), PTX §§9.7.3.16, 9.7.3.21. The standard library table reports errors from extensive tests. It does not promise exhaustive bounds.

| Float operation | Published accuracy or semantics |
|---|---|
| `rsqrtf(x)`, `expf(x)` | 2 ULP each across full range in PG table 15 |
| `__frsqrt_rn(x)` | IEEE reciprocal square root, round to nearest even |
| `__expf(x)` | 2 + floor(abs(1.173 × x)) ULP |
| `rsqrt.approx.f32` | Maximum relative error 2^(−22.9) on positive finite inputs |
| `ex2.approx.f32` | Base two, within 2 ULP of correctly rounded |

- **MAKER** [PTX §§9.7.4, 9.7.9.21, MA half conversion]. `__float2half_rn` rounds to nearest, ties even. The rd, ru and rz variants round down, up or toward zero. Half FMA rounds once. Explicit `.rn` half operations support subnormals by default. `.ftz` flushes subnormal inputs and outputs to signed zero where specified. Half `.sat` clamps to [0,1] and maps NaN to positive zero.
- **MAKER** [PTX §9.7.13.5]. Global FP32 atomic add flushes subnormals. Shared FP32 atomic add preserves them. Half atomic add uses `.noftz`. A change in the reduction path can change tiny results.
- **MEASURED** [ASM]. Without FTZ the approximate single-precision RSQ and EX2 bodies included a comparison and predicated multiplies around MUFU. With FTZ the math reduced to MUFU. Check both accuracy and time before selecting it.
- **MEASURED** [F and Li](architecture.md#tensor-cores). A float tensor accumulator still has grouped additions with internal truncation. Keep one reduction tree across row counts. Test cancellation, subnormals, exponent extremes and tail rows against the model's approved output. Include altered summation order as a negative control [DESIGN rule 7, PLI 21:38].

## Compiler and tools

**MAKER** [NV §§5.2.7, 5.2.9](sources/kernels/INDEX.md#nv), [BU chapters 4–5](sources/kernels/INDEX.md#bu). With CUDA 12.8 and the real translation unit as `tile.cu`, produce a native cubin for inspection.

```bash
nvcc -std=c++17 -O3 -lineinfo -gencode arch=compute_70,code=sm_70 \
  -Xptxas=-v,-warn-spills -cubin tile.cu -o tile.cubin
cuobjdump --dump-resource-usage --dump-sass tile.cubin
nvdisasm -g -c tile.cubin
```

- `compute_70` selects source features and `sm_70` native code. For an embedded image check `cuobjdump --list-elf` and `--dump-sass` on the final library. PTX-only `code=compute_70` requires driver compilation [VC chapters 2–4]. Bring all functions into use at startup.
- `-lineinfo` maps optimized code to lines. `-G` changes code generation. Compare registers, spill stores/loads, static shared and stack frame with the same launch shape. Local traffic can also come from indexed arrays. Test `__launch_bounds__` or `-maxrregcount` against the unconstrained build [BP §13.1].
- Defaults include `--ftz=false --prec-div=true --prec-sqrt=true --fmad=true`. `--use_fast_math` selects FTZ, approximate float division and square root, permits FMA and substitutes fast library intrinsics. Pin math flags across comparisons. Use explicit round-mode operations where fusion would change the required sequence [NV §5.2.7, PG §16.2].

**MEASURED** [ASM, real translation unit](sources/kernels/INDEX.md#asm). Two PLI Labs WMMA kernels compiled to 143 and 168 registers per thread, both with zero spills. The C++ front end was 12.4.131. Separate assembly of its PTX with 12.8.93 gave the same resource figures.

### Last compatible versions

**MAKER** [RN table 1, RN12, RN13 §2.6.2, Matrix, Life and Archive §4.1](sources/kernels/INDEX.md#rn13). CUDA 9.0 through **12.x** target Volta. Keep 12.8 for this build. 12.9 Update 1 is in the last toolkit series. CUDA 13.0 removed offline compilation and library support. A recent Volta tuning PDF does not extend compiler support.

| Component | Selection and boundary |
|---|---|
| Linux driver | [R580](sources/kernels/INDEX.md#matrix) is the last branch. [June 2028](sources/kernels/INDEX.md#life) is scheduled end of support. Installed binaries have no stated expiry. Volta needs proprietary kernel modules. |
| Nsight Compute | 12.8 Update 1 includes 2025.1.1.2. [2025.2.1](sources/kernels/INDEX.md#nc2) lists GV100 as deprecated. [2025.3](sources/kernels/INDEX.md#nc3) excludes it. |
| Nsight Systems | Bundled 2024.6.2.225. Stay before [2025.4](sources/kernels/INDEX.md#ns). |
| Compute Sanitizer | 12.8 Update 1 lists API 12.8.93. [2025.2.1 precedes removal in 2025.3](sources/kernels/INDEX.md#cs). |
| NVBit | [v1.8.2 requirements](sources/kernels/INDEX.md#bit) include SM 3.5–12.1 on Linux with CUDA ≥12 and GCC ≥8.5. [v1.7.5](sources/kernels/INDEX.md#bit17) lists driver ≤555.xx. Validate the actual tool and driver combination. |

Use Systems for CPU gaps, copies and synchronization. Use Compute for achieved occupancy, sector traffic and stalls [Prof]. Run `compute-sanitizer --tool` separately with `memcheck` for bounds and alignment, `initcheck` for uninitialized global reads, `racecheck` for shared hazards and `synccheck` for barrier use [Tools](sources/kernels/INDEX.md#tools). These checks cannot certify a cross-device flag protocol.

## Volta instruction list

**MAKER** [BU §6.2, pp. 31–36](sources/kernels/INDEX.md#bu). Base mnemonics in NVIDIA's combined 7.0 and 7.2 table. Gate IMMA separately as above. Read predicates such as `@!P0` first, then opcode and modifiers, destination and sources. R is a general register, SR special, P predicate and `c[X][Y]` constant storage.

| Group | Mnemonics |
|---|---|
| Float and special | FADD FADD32I FCHK FFMA32I FFMA FMNMX FMUL FMUL32I FSEL FSET FSETP FSWZADD MUFU |
| Half and tensor | HADD2 HFMA2 HMMA HMUL2 HSET2 HSETP2 |
| Double | DADD DFMA DMUL DSETP |
| Integer and address | BMSK BREV FLO IABS IADD IADD3 IADD32I IDP IDP4A IMAD IMMA IMNMX IMUL IMUL32I ISCADD ISCADD32I ISETP LEA |
| Logic and video | LOP LOP3 LOP32I POPC SHF SHL SHR VABSDIFF VABSDIFF4 |
| Convert | F2F F2I I2F I2I I2IP FRND |
| Move and predicate | MOV MOV32I PRMT SEL SGXT SHFL PLOP3 PSETP P2R R2P |
| Memory | LD LDC LDG LDL LDS ST STG STL STS MATCH QSPC ATOM ATOMS ATOMG RED CCTL CCTLL ERRBAR MEMBAR CCTLT |
| Texture and surface | TEX TLD TLD4 TMML TXD TXQ SUATOM SULD SURED SUST |
| Control | BMOV BPT BRA BREAK BRX BSSY BSYNC CALL EXIT JMP JMX KILL NANOSLEEP RET RPCMOV RTT WARPSYNC YIELD |
| Other | B2R BAR CS2R DEPBAR GETLMEMBASE LEPC NOP PMTRIG R2B S2R SETCTAID SETLMEMBASE VOTE |

**MEASURED** [J §2.1](sources/architecture/INDEX.md#j). Each 16-byte instruction contains its own control bits. Four reuse bits, six wait bits, three bits each for read and write barrier indices, a yield bit and four stall bits. Six dependency barriers track variable latencies. Check producer distances, `.reuse`, local accesses and HMMA step groups together. [Instruction times](architecture.md#dependent-instructions).

## Changes that paid and changes that lost

**MEASURED** [BP §§12.2.3.2–3](sources/kernels/INDEX.md#bp), NVIDIA V100, board, power and iterations unspecified. Effective GB/s within each test.

| Product | Initial | Shared staging | Next change |
|---|---:|---:|---|
| A × B | 119.9 | 144.4, coalesce A | 195.5, reuse B |
| A × Aᵀ | 12.8 | 140.2, coalesce loads | 199.4, pad shared stride from 32 to 33 floats |

**MEASURED** [Vertzyas, matched NVFP4 trunk](sources/architecture/INDEX.md#skinny), 2026-08-19, SXM2 16 GB, power and repetitions unspecified. For a short batch put all four products along N, reusing one 8 × 4 activation tile. Prepack B in lane order so decoding feeds MMA without a shuffle. At one row QPN2 sustained 679.5 GB/s against 145.6 for the Marlin backport on the same weights. This compares complete implementations. It cannot isolate the gain from packing alone.

**MEASURED** [PLI whole-layer checks](sources/kernels/INDEX.md#pli), 2026-12-23, V100-SXM2-32GB. Compare producer through consumer, then the full serving round.

- **19:29 UTC.** Dense weight prefetch, 185 W and 877.5 MHz HBM. At best ≈1 µs gained on a 14–18 µs kernel. Other cases lost.
- **21:38.** The six-row exchange after the experts, 1,053 MHz HBM. 22.0 → 16.7 µs. All 48 captures and 192 generated cases matched. The checker rejected five corrupted builds.
- **21:52.** Twelve cards, 185 W, mixed clocks. The six-row attention joined with that exchange lost in isolation, 24.6 versus 21.4 µs. Server rounds off/on/on/off took 18.550 / 18.044 / 17.916 / 18.436 ms with matching digests.
- **22:25.** Four dense launches took 51 µs alone, 72.7 in the layer. A preparatory launch recovered 19.6 but cost 74 µs. **ESTIMATE** 74 − 19.6 = 54.4 µs net loss.

**MEASURED** PLI trial of NVFP4 in fewer bits, 2026-12-29 20:26 to 20:47 UTC, one V100-SXM2-32GB, 185 W, memory at 877 MHz, the four matrices of a Muse layer in one walk, 9 to 15 laps of six launches, all ways by turns. For up to eight rows a card waits for the matrix: the time follows the bytes, not the instructions. Codes and scales as published, 4.5 bits a weight and 492 instructions a window of eight groups, took 371 µs at one row and 402 at eight.

- **The scale is told from the codes, only they are read:** 4.0 bits, 507 to 554 instructions, six ways of telling it. All alike, 10 to 11 % faster at one row, 11.5 to 13 % at eight, in every lap. Taken was one mix for four neighbouring groups, because it costs the rounding least: 331 and 355 µs. [Bases](../formats.md#layouts).
- **Some of the scale's four bits are told, the others read:** 4.06 bits 8 to 9 % faster, 4.13 bits 7 to 8 %. All four read, 4.25 bits, 3 to 5 %. A second small stream costs more than its bytes.
- **The same bytes in whole lines,** four scales to a load: no gain. Nor from asking for the whole window at once instead of half by half.

In the engine (22:44 to 22:57 UTC, same card and clocks, scales → bases): a layer in a walk 391 → 348 µs at one row, 451 → 404 at eight. One card's share of four 208 → 187 and 223 → 201, sixteen rows 273 → 258. The drafter's layer 269 → 248.

**More than 16 rows** (**MEASURED** · PLI, 2026-12-30 01:33 and 01:53 UTC, one V100-SXM2-32GB, 185 W, memory at 877 MHz, seven paired laps per trial, identical output bits). From about 24 rows on the card stands at its power limit: the time follows the instructions and the bytes, and a run warms the card, so only pairs of one lap compare.

- **One card, 24 rows:** with bases, four groups asked for and done in one turn of the loop, a layer is 6 % faster than by reading the scales, in every lap. Head 7, gate and up 6, O 6, down 4.
- **One card, 32 rows, lost:** that loop has 904 instructions and does not fit the first cache for them (768). O, down and the head 5 to 8 % slower. Cut into two groups a turn, 439 instructions, it does as many for the same work as with scales and is still 1 to 4 % slower.
- **Several cards, 24 and 32 rows, lost:** the exchange with bases 0 to 1.6 % slower, `multiply/gather.cuh` no faster. They read the scales.
- **For every quant, too few blocks:** `gather.cuh` puts all four parts of eight panels into one block, so one card's Q, gate, K and V are 34 blocks for 80 processors. `multiply/crew.cuh`, 80 blocks whose parts meet in the card's memory, takes 128 → 78 µs at 24 rows, 129 → 90 at 32, 126 → 110 at 40, and 2 to 4 % longer from 48 on. A layer 8, 7 and 3 % faster. On two and four cards, where gather has blocks enough, the crew takes 9 to 98 % longer. A count of blocks and tiles alone had foretold a gain there too.

**MEASURED** · PLI, 2026-12-30 03:44 UTC. Two laps of whole Muse rounds on one V100-SXM2-32GB at 185 W with memory at 877 MHz, with 1,000 words of history and bases for all 52 layers and the head. One chat took 23.65 ms for one row and 26.25 ms for eight. Two chats of eight rows took 32.18 ms, three of seven took 39.35 ms and four of eight took 49.26 ms. With bases in the drafter too (test pack, two laps at 02:26 UTC), one chat took 23.89 ms for one row and 26.47 ms for eight.

**Rows shared by the warps of a block** (**MEASURED** · PLI, 2026-12-30 16:37 UTC, one V100-SXM2-32GB, 200 W, memory at 1,053 MHz, three laps, identical output bits, one rank of two of a Muse kept in 12 and 8 bits). Such weights come from the card's memory, which should be all that a product waits for. Whatever else a strip of eight outputs asks for decides.

- **Each strip brings its own rows:** at six rows (12 bits) or four (8 bits) that is as many bytes from the second cache as of weights. From three rows on the time grew with the rows. Attention took 49, 101 and 180 µs at one, eight and sixteen rows, gate and up 143, 374 and 703.
- **A block takes eight strips,** its warps at the same place in the width, and the rows come once, through a ring of three pieces in shared memory: 50, 50 and 53 µs, and 144, 147 and 164. The memory gives 820 to 940 GB/s at every count. The four products of a layer at eight rows 826 → 314 µs.
- **Ahead of the work:** two units a warp in registers. Where few blocks run, ask the second cache for two more: without that attention and down lose up to 20 %. Never fewer than eight strips a block, never more than 160 blocks.
- **24 to 80 rows** by separate launches: 2 to 5 times faster in the same way.
- **In the engine,** 16:53 UTC, one chat with guesses, 8-bit cache: two cards 57 → 126 words a second, four cards 107 → 216.

## Not known, and how to find out

- **Software costs.** No general V100 cycle penalty established for BF16 emulation, DPX, async library copies or software barriers. Compile the actual call with live operands. Compare dependency chains and independent throughput against native alternatives at the same occupancy. Record code, clocks, power and repetitions.
- **Placement and queues.** No stable stream-to-channel or block-to-SM mapping established. Trace SM IDs, stream waits and concurrent progress under the production grid sizes. Exercise reversed submission and delayed producers.
- **Timing on this build.** Benchmark cold, warmed and inserted calls, graph chains and joins with device events and CPU wall time. Compare full-round digests and deliberately alter one flag epoch and one reduction order. Include the real host and peer paths.
- **Tool compatibility.** Run a known-bad shared-memory race and a known-good kernel separately on the selected driver before trusting diagnostics. Verify NVBit instrumented counts against disassembly. The archived assembler checks required no GPU and supply no runtime measurements.
