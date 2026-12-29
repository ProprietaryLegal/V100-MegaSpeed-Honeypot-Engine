# Kernels sources

[Open the guide](../../kernels.md) · Saved 2026-12-28 UTC. SHA-256 covers each file separately. Text comes from `pdftotext -layout`.

## VT

[Volta Tuning Guide](https://docs.nvidia.com/cuda/pdf/Volta_Tuning_Guide.pdf) · NVIDIA, 13.5, 2026-12-03  
Latest guide retrieved for warp scheduling, thread independence, SM resources and L1 carveouts.

- PDF · `113edaf0505a818ad9afd66fb5cee4e9c92c7d7a8d4cfcdddb1a0cb061741157`
- Text · `8f5d118f91115d682a536e7c7c3a2277be9682d3594e8cb170476cde9e80fc5c`

## VT12

[Volta Tuning Guide](https://docs.nvidia.com/cuda/archive/12.8.1/pdf/Volta_Tuning_Guide.pdf) · NVIDIA, 12.8, 2025-02-27  
Check the advice shipped with the compiler used here.

- PDF · `f4bf6b1bc4c136511f4e3249a715a999382bc244882f712459776547e4151b7a`
- Text · `438691856d229d9b662c1d675aeff15ea4f28181641da64ab6b0e3b81349f569`

## PG

[CUDA C++ Programming Guide](https://docs.nvidia.com/cuda/archive/12.8.1/pdf/CUDA_C_Programming_Guide.pdf) · NVIDIA, 12.8, 2025-02-28  
Defines execution, synchronization, numerical accuracy, CUDA graphs and device limits.

- PDF · `db5bcb7c1af527c1b05ad06028f7b2c501e009523c396d844906b0baca7f632e`
- Text · `c281fa1676f32f86cf0399b17bc45a9007b999a04384d569e0159cc3a10b4de4`

## BP

[CUDA C++ Best Practices Guide](https://docs.nvidia.com/cuda/archive/12.8.1/pdf/CUDA_C_Best_Practices_Guide.pdf) · NVIDIA, 12.8, 2025-02-27  
Explains coalescing, bank conflicts, bandwidth accounting and occupancy on V100.

- PDF · `cbb7b02785f609628b4d5f0868b59fd65dfd56129dc63c5d87d38e22f6b99469`
- Text · `a963d58113a842d0ccda6a825ed060ee497a30dba78f617e6cbc1f9a6bfb9e91`

## PTX

[Parallel Thread Execution ISA](https://docs.nvidia.com/cuda/archive/12.8.1/pdf/ptx_isa_8.7.pdf) · NVIDIA, 8.7, 2025-02-27  
Use Target ISA Notes for each instruction, fragment maps for MMA and the memory model for flags.

- PDF · `c25468e787030c27b5c2a938ca36efc698faaad7262e2f4efdae64b4ca1ad1dc`
- Text · `1aee11bd92f7dac7aa3e1531d7c2327406f642f440044b8556276116c4a9032d`

## DA

[CUDA Driver API](https://docs.nvidia.com/cuda/archive/12.8.1/pdf/CUDA_Driver_API.pdf) · NVIDIA, TRM-06703-001 v12.8, January 2025  
Full reference covering memory, peers, streams, events, graphs, launches and stream memory operations.

- PDF · `521e67b094850d2a486bb3e504700d3f3d6b878169d808a38594c86223dc5b1f`
- Text · `c071de8b02464db4e1fe72792348e85789e345fb4986a22e523ccac4dcb0a367`

## MA

[CUDA Math API Reference Manual](https://docs.nvidia.com/cuda/archive/12.8.1/pdf/CUDA_Math_API.pdf) · NVIDIA, 12.8, 2025-02-27  
Lists conversion, half and bfloat16 intrinsics and their rounding modes.

- PDF · `13aa67d782367d10c2bf2651c12b65fe5afb5a27443d4d87e1a1748b6b2eeed0`
- Text · `b8fbc2a60cab1617bcb83420b2f2f3ad3a2cf28c7c449263371eb88e19f24950`

## BU

[CUDA Binary Utilities](https://docs.nvidia.com/cuda/archive/12.8.1/pdf/CUDA_Binary_Utilities.pdf) · NVIDIA, 12.8, 2025-02-27  
Describes cuobjdump, nvdisasm and the shared Volta instruction table in §6.2.

- PDF · `cd6e3fa94e61ee2e59f4151621cec8788c13d80274c3728ce541b314a0b03d70`
- Text · `2ec79459f61dc604addaebd834be39f469eb25e30de609ad47dc0539851ebafa`

## NV

[CUDA Compiler Driver NVCC](https://docs.nvidia.com/cuda/archive/12.8.1/pdf/CUDA_Compiler_Driver_NVCC.pdf) · NVIDIA, 12.8, 2025-02-27  
Defines compilation phases, code targets, ptxas options and optimization switches.

- PDF · `c72ff86499a7658f1562321dae86bb3d98d53fd30430239e5c4b81cf60c7b92d`
- Text · `190477fceab95afd67606078af0c551c541aff3be7f3fdb9e31eb7997a08caf9`

## RN12

[CUDA Toolkit Release Notes](https://docs.nvidia.com/cuda/archive/12.9.1/pdf/CUDA_Toolkit_Release_Notes.pdf) · NVIDIA, 12.9 Update 1, 2025-07-15  
Lists the last toolkit family with Volta compilation and its component versions.

- PDF · `356c0f3ccb37a06099c82e2fc33168769e8fd600f2dfe03b6e20257870a70630`
- Text · `a4749dd29e037fa34942235c6c248696f62768d7364e7f4ce0b6a942cdb004d2`

## RN13

[CUDA Toolkit Release Notes](https://docs.nvidia.com/cuda/archive/13.0.0/pdf/CUDA_Toolkit_Release_Notes.pdf) · NVIDIA, 13.0, 2025-08-07  
Documents removal of pre-Turing offline compilation and library support.

- PDF · `6559d02fa73cb014e66641fe888034c091ae921eb8f609a803b3d0a63fd223fa`
- Text · `18be0b0e6d1b906a14757cb75a1b84047e5983994fe486623b3329f297cc02ed`

## Archive

[CUDA Features Archive](https://docs.nvidia.com/cuda/archive/13.0.0/pdf/CUDA_Features_Archive.pdf) · NVIDIA, 13.0, 2025-08-01  
Covers the transition to pre-Turing tool and library versions.

- PDF · `cb11eb946c2304ef5e0e6308c25f7edfdb9e5b15880ec426020290208002b5ae`
- Text · `400e057c9bd0ace3ca24c1a45b750cabc63b53ca6765329ed56a97a4a350b72e`

## NC2

[Nsight Compute release notes, GPU support](https://docs.nvidia.com/nsight-compute/2025.2/ReleaseNotes/index.html) · NVIDIA, 2025.2.1  
GV100 is still present in the deprecated list.

- Markdown · `c004adbdf67fcbf5c9c424e446d93805e3d5ea56fe163cc523ff595ec0949b01`

## NC3

[Nsight Compute release notes, GPU support](https://docs.nvidia.com/nsight-compute/2025.3/ReleaseNotes/index.html) · NVIDIA, 2025.3  
The next version marks Volta unsupported.

- Markdown · `16923591d6fccec704bff7446c590c3b628d5258c9f374f682724cf1469537dc`

## NS

[Nsight Systems release notes, deprecated features](https://docs.nvidia.com/nsight-systems/ReleaseNotes/index.html) · NVIDIA, 2026.6.1  
Names the first release without support for Volta.

- Markdown · `064600cd5d9f020dadbaa45a602b2404c746b1473ae841112c1a4a91e8994ddf`

## CS

[Compute Sanitizer release notes, 2025.2 to 2025.3](https://docs.nvidia.com/compute-sanitizer/ReleaseNotes/index.html) · NVIDIA, 2026.4 edition  
Locates the change to supported GPU generations.

- Markdown · `79e0167daf92f99945f358459da4b5cb5db723f1f7165162a0f31b0e7055abb1`

## Bit

[NVBit README, tool requirements](https://raw.githubusercontent.com/NVlabs/NVBit/v1.8.2/README.md) · NVIDIA Research, v1.8.2, 2026-11-18  
Check the published Linux, compiler and SM requirements for instrumentation.

- Markdown · `d14fa00b877221258ad8d21e22a4680fe7f98bfe437f97e63f5667f6d2166218`

## Bit17

[NVBit README, tool requirements](https://raw.githubusercontent.com/NVlabs/NVBit/v1.7.5/README.md) · NVIDIA Research, v1.7.5, 2025-06-02  
Identifies the older driver constraint relevant to R580 hosts.

- Markdown · `b7160de99bf5df994ea819388d94d0aefd6263e4accb8d1a563b9be7bc52adb6`

## Matrix

[CUDA Toolkit, Driver, and Architecture Matrix](https://docs.nvidia.com/datacenter/tesla/drivers/cuda-toolkit-driver-and-architecture-matrix.html) · NVIDIA, 2026-11-04  
Table 3 names the last driver and toolkit for compute capability 7.0.

- Markdown · `e7f08648503a16b68b06be9c990d81c363384a32825037e2774d10f1733d7d70`

## Life

[Supported Drivers and CUDA Toolkit Versions](https://docs.nvidia.com/datacenter/tesla/drivers/supported-drivers-and-cuda-toolkit-versions.html) · NVIDIA, 2026-11-04  
Table 2 gives branch lifetimes for data center drivers.

- Markdown · `3941226eb38c6e26b8021c1012010fe8673e8605d334dd9033d0602a714e98c3`

## Prof

[Nsight Compute Profiling Guide, hardware model and metrics decoder](https://docs.nvidia.com/nsight-compute/2025.2/ProfilingGuide/index.html) · NVIDIA, 2025.2  
Defines cache lines, sectors, memory units and SM partitions used in the counter displays.

- Markdown · `19d9b0edf5edd93ac2553512c295b7b63b1cb171d8768c5c598f1eb2800bba16`

## Gray

[Getting Started with CUDA Graphs, article text](https://developer.nvidia.com/blog/cuda-graphs/) · Alan Gray, NVIDIA, 2019-09-05  
Compares timed V100 launches with and without capture, including setup costs.

- Markdown · `1714cc826daad1faf6cd860d74ed07f045fd1501906ef5ab3ff4df98ff2ba5e9`

## HO

[Constant Time Launch for Straight-Line CUDA Graphs and Other Performance Enhancements, article text](https://developer.nvidia.com/blog/constant-time-launch-for-straight-line-cuda-graphs-and-other-performance-enhancements/) · Houston Hoffman and Fred Oh, NVIDIA, 2024-09-11  
Identifies hardware generations to which constant time graph submission applies.

- Markdown · `976bd891b3020459abe5df62afae28ca21dbfb435e4e79edb091d4398622d905`

## VC

[Volta Compatibility Guide](https://docs.nvidia.com/cuda/archive/12.8.1/pdf/Volta_Compatibility_Guide.pdf) · NVIDIA, 12.8  
Explains which cubins and PTX can run on Volta.

- PDF · `72e7207b042548886f78a0afc2177b36660069bb473962583d3524dae7dc2082`
- Text · `174bdc65f6e9b8c1f85442ce49b4d688e31363f999b66099b825fe6eb49767e5`

## RN

[CUDA Toolkit Release Notes](https://docs.nvidia.com/cuda/archive/12.8.1/pdf/CUDA_Toolkit_Release_Notes.pdf) · NVIDIA, 12.8 Update 1, 2025-05-05  
Pins the toolkit component, profiler and sanitizer versions.

- PDF · `3059bc82c014f3576f7aa8ebd4a3bb5f0cb305f5366fd4a649655c791d0af6ca`
- Text · `41a5bf616d8691a9736b9ac56661bd01f9fea48b6c7408986b423e7daccf90a5`

## PLI

PLI Labs measurement records · PLI Labs, December 2026
The measurements distinguish wait costs, clocks, model tests and other hardware.

- Markdown · `b0cc543294abfeb15dfadf9b6ebd6ad082e72ea0078a7adca8af3155846a453a`

## ASM

sm_70 assembly and rejection tests · PLI Labs, 2026-12-28, ptxas 12.8.93
Offline instruction checks separate target errors, optimizer effects and SASS generated for two accumulation types.

- Markdown · `f5b38717de30d3d2fc66a0a4c0e1f4a5c04db98d4e8d81fe306da4a83e7e7389`

## MM

[CUDA C++ memory model](https://nvidia.github.io/cccl/unstable/libcudacxx/extended_api/memory_model.html) · NVIDIA, CCCL unstable reference, undated  
Check system-scope atomicity by allocation, width and peer path.

- Markdown · `94885974f6afac5a2d146c5a37073a92859d8828337f12c3da7e163e04effe26`

## Tools

[Compute Sanitizer introduction](https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/index.html) · NVIDIA, online manual, undated  
Distinguish the four diagnostics, with compatible releases listed separately in CS.

- Markdown · `b9d1d9e7993c6f55538d1ebf017f4793dd75f103b7e435a789e989233f7ef8e1`

## Args

[CUDA 12.1 Supports Large Kernel Parameters](https://developer.nvidia.com/blog/cuda-12-1-supports-large-kernel-parameters/) · Deepak Unnikrishnan and Fred Oh, NVIDIA, 2023-06-05  
Defines the driver and device link requirements for by-value arguments above 4,096 bytes.

- Markdown · `0c06a168bd2bcf4ffea4cb98c60f542562d5f9bf240b8231a738eb1966e94c8d`
