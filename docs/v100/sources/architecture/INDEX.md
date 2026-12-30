# Architecture sources

[Open the guide](../../architecture.md) · Saved 2026-12-28 UTC. SHA-256 covers each file separately. Text comes from `pdftotext -layout`.

## WP

[NVIDIA Tesla V100 GPU Architecture](https://images.nvidia.com/content/volta-architecture/pdf/volta-architecture-whitepaper.pdf) · NVIDIA, WP-08608-001 v1.1, August 2017  
Distinguishes full GV100 from the enabled V100 and details the SM, tensor core, HBM2 and ECC.

- PDF · `86ab6ff6b0d8633fc196f709810f20e185769af0698ec9274034119bf3feec8d`
- Text · `448a03d9048e28acede247d8f76612de2b37bfc5cd7f70b83c940f812766683d`

## DS18

[Tesla V100 GPU Accelerator](https://images.nvidia.com/content/technologies/volta/pdf/tesla-volta-v100-datasheet-letter-fnl-web.pdf) · NVIDIA, March 2018  
Compares the 16 and 32 GB PCIe and SXM2 options.

- PDF · `a677b36f66fc9f5931918e6f4a74c623011d9718b47b80e43e33317b1d3730d4`
- Text · `9da1606512d2de119ed88392d4123e9d3eb8f11408c579e88a8574de10f32f02`

## DS

[V100 Tensor Core GPU](https://images.nvidia.com/content/technologies/volta/pdf/volta-v100-datasheet.pdf) · NVIDIA, December 2019  
Compares the three production columns including V100S power and memory rates.

- PDF · `ca694a4789eae7feb9ce909fe0f2207cbe82f5da1448922d4855e346680c59d3`
- Text · `c3fe35b4395c26975f33c836c54198e9bd581731449dd5c252042e5f5c4cf2f8`

## P16

[Tesla V100 PCIe GPU Accelerator](https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/tesla-product-literature/Tesla-V100-PCIe-Product-Brief.pdf) · NVIDIA, PB-08744-001 v03, October 2017  
Specifies the original 16 GB board and operating temperatures.

- PDF · `7e2a80764520d744ae146ec276655a6359ecd2bcd83feaba802cb29efcedadee`
- Text · `c9a4813f49d3e031136bcc5da86cf566f8119c5107221c2a89eb22b6798258ce`

## P

[Tesla V100 PCIe GPU Accelerator](https://images.nvidia.com/content/tesla/pdf/Tesla-V100-PCIe-Product-Brief.pdf) · NVIDIA, PB-08744-001 v05, March 2018  
Adds the 32 GB board with its distinct base clock and the thermal limits.

- PDF · `a1d65c594f8a6697d8ad43ee285b7b4cfa6445b01a546e38a2db3d7d54c29901`
- Text · `bbe69b4e0b711864be913abae2feee3dd869cc892445c83e666376555e5c8d5c`

## PS

Tesla V100S PCIe GPU Accelerator · NVIDIA, PB-09804-001 v01, January 2020. For the published power and memory rates see [NVIDIA’s datasheet](#ds). The original mirror failed its certificate check on December 30, 2026 (`https://www.trungtammaychu.vn/content_trungtammaychu/upload/files/NVIDIA%20V100s%20Product%20Brief.pdf`).
Specifies 1107 MHz HBM2, allowed board power and ambient limits.

- PDF · `2bc55d72b200670ec52a4838ff1307d65fc57be4d97382cff7b2484565460ab4`
- Text · `d7bd8a871fa9d96981e99b0ec55de4533758f7dda1dd9545e56e63a0fb4b0e3a`

## DG

[DGX Station User Guide](https://docs.nvidia.com/dgx/archives/pdf/DGX-Station-User-Guide.pdf) · NVIDIA, DU-08255-001 v5.0, September 2021  
Identifies both V100-DGXS models and their host in §1.3.

- PDF · `850c3286aa08c0990b88926bc88f70ff588a30214cb7fd59fbc7e84171faefcc`
- Text · `8587184f829a61d9d46c2f09f00fbd604647ce5bd0facce782c6f3272cb0d078`

## DW

[DGX Station, AI Workstation for Data Science and Research Teams](https://www.nvidia.com/content/g/pdfs/DGX-Station-WP.pdf) · NVIDIA, 2018  
Distinguishes the Station GPU link count from SXM2 server configurations.

- PDF · `8d39717e5c066a076fcbf7e4d5d9e34738ebe5093cdc43f7693a559dab8eabd9`
- Text · `a38a6e4d748248f43a4e028c958407d9168def5dde8b8aa78cf12d3c4b5a56dc`

## Perf

[Tesla V100 Performance Guide](https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/tesla-product-literature/v100-application-performance-guide.pdf) · NVIDIA, December 2018  
Gives weights, software and board details for specific application benchmarks.

- PDF · `5d7da281f29e2be1ef9105f34260c1fef5bb4d6aae521ea17d779925e29f7046`
- Text · `7a7080a93bb5e23c159b17020a07d0ab3168993cb6d464f6664516cc1691efc4`

## J

[Dissecting the NVIDIA Volta GPU Architecture via Microbenchmarking](https://arxiv.org/pdf/1804.06826) · Zhe Jia, Marco Maggioni, Benjamin Staiger and Daniele P. Scarpazza, 2018-04-18, v1  
Chapters 1–4 measure V100 PCIe and chapter 5 compares SXM2.

- PDF · `9d731e35c13ffc579e309015b3703e28a898fc72b14d1dacc388d3d4c0d97088`
- Text · `1e24908a652c14773575f363e8bf3682bca50c7dc165e25bb4c4a1a0ddeb70cc`

## JT

[Dissecting the NVidia Turing T4 GPU via Microbenchmarking](https://arxiv.org/pdf/1903.07486) · Jia, Maggioni, Smith and Scarpazza, 2019-03-18, v1  
The V100 comparison columns check the earlier latency tables.

- PDF · `40e964d0287b00ea5ae42a2c5419d896b417b974d96d2214006c4654eb220d8b`
- Text · `f13d62ba8217b96d759042b67396558ad435379c9c841294f4e0c08b4817a929`

## Jin

[Uncovering Real GPU NoC Characteristics, Implications on Interconnect Architecture](https://people.ece.ubc.ca/aamodt/publications/papers/realgpu-noc.micro2024.pdf) · Zhixian Jin et al., MICRO 2024  
Measures V100 latency from different SMs to individual L2 slices.

- PDF · `b934b461be8baeff39f4b12eedca5e1e783e584442badd9566ed756e1a9c3874`
- Text · `ddf1a1f93027f0efdf581085cbf2cd852b3c39506cc3a0d497383cbe7ff73208`

## E

[Performance Engineering for Real and Complex Tall & Skinny Matrix Multiplication Kernels on GPUs](https://arxiv.org/pdf/1905.03136) · Ernst, Hager, Thies and Wellein, 2020-02-18, v2  
Separates read-only and scale throughput and tests instruction parallelism on V100 PCIe.

- PDF · `4d8b32011b1c4796339000a3dfc5c6fa18dfe7b7a1a3573eb4ae970fa6698ccf`
- Text · `fa9aabce6b975587745643cd813f92051eaef54f25ef3345ee5a85ed6329e68c`

## F

[Numerical Behavior of NVIDIA Tensor Cores](https://eprints.maths.manchester.ac.uk/2774/1/fhmp20.pdf) · Fasi, Higham, Mikaitis and Pranesh, MIMS 2020.10  
Probes subnormals, carry bits and addition order on V100.

- PDF · `b1f8c524b788025dd8d454f278dc9007c91ef0ce8f4aa3b35a6454309e25c988`
- Text · `35cb18c0ab120d29883eb2550db230f081896c50c3601dd395542dbd42831151`

## Sun

[Dissecting Tensor Cores via Microbenchmarks, Latency, Throughput and Numeric Behaviors](https://arxiv.org/pdf/2206.02874) · Sun et al., 2022-11-24, v3  
Distinguishes MMA generations and the newer hardware used in the latency tests.

- PDF · `77c798313c3c884111f0bd0661cafc084ae607c8f80b78b9806e320d7b294710`
- Text · `b5fa691e1c21f6dfede3ab6023e8d401e07a8cac57aab330c26d6ba4d13654e2`

## Yan

[Demystifying Tensor Cores to Optimize Half-Precision Matrix Multiply](https://home.cse.ust.hk/~weiwa/papers/yan-ipdps20.pdf) · Yan, Wang and Chu, IPDPS 2020  
Shows why the Turing HMMA.1688 measurements cannot be assigned to Volta HMMA.884.

- PDF · `9dca221517d195bde866dbfda1c2addcda32b0e0c3f3cdbcecc86e6cb07fe8fb`
- Text · `7bf6c838ad9456be4948721fe6e0c6c7eeb9650bdf454d09fe541f6426ad42e5`

## UGA

[GPU Hardware, Tesla V100 deviceQuery fields](https://wiki.gacrc.uga.edu/wiki/GPU_Hardware) · University of Georgia GACRC, 2025-10-29  
The CUDA 12.8 driver reports clocks, SM count and copy engines on three PCIe models.

- Markdown · `89b925e3021b9c64bd61db98f477f7914fee9936e6853125a8f2153f18766902`

## ESC

[SXM2 deviceQuery, hardware fields](https://infn-esc.github.io/esc24/gpu/cuda.html) · INFN Efficient Scientific Computing, 2024 course  
The CUDA 11.4 device query reports engine count, registers and clocks on SXM2 32 GB.

- Markdown · `af5aad42d511f85a869d750fb5a92e1fa7c171f26c18e6f283d34dfe1465a076`

## Thermal

[SXM2 PCIe Fan Controller, observed GPU limits](https://raw.githubusercontent.com/quenthal/sxm2-pcie-fan-controller/main/README.md) · quenthal, README v0.11.0, undated  
One adapter installation reports four SXM2 32 GB firmware temperature thresholds.

- Markdown · `ad4fa5206d5773d7caf35f866339ce67174547b5f9d1e4b7c73efb4c51f01b7c`

## FHHL lead

[NVIDIA Tesla V100 FHHL, 规格参数](https://www.chipdb.cc/zh-hans/gpu/nvidia-tesla-v100-fhhl) · ChipDB, Undated, secondary listing  
The secondary listing gives search terms for this board, without an NVIDIA specification or test record.

- Markdown · `504b5028864de8190902009f0c97f4fb8066b7cb8c24870760906646cd867413`

## SMI

[NVIDIA System Management Interface, telemetry definitions](https://docs.nvidia.com/deploy/nvidia-smi/index.html) · NVIDIA, Online manual, undated  
Explains performance states, throttling, temperature and limits reported by the driver.

- Markdown · `86933efe4723702b4fcbf83d433a0dd4447e7306fbcb7a4c38da4b31c5d519a3`

## L1

[L1 Cache Effective Bandwidth](https://forums.developer.nvidia.com/t/l1-cache-effective-bandwidth/245272) · fdgdfhs, Robert_Crovella and Greg, NVIDIA Developer Forums, 2023-03-07 to 2023-03-09  
Greg describes sector transfers and the typical L1 and texture return paths in the March 9 reply.

- Markdown · `52406f7a7191d2552d2fe2c2707fc939e486b9bcd83e3f8cf55910446edbe42c`

## FBP

[The difference between FBP and FBPA](https://forums.developer.nvidia.com/t/the-difference-between-fbp-and-fbpa/367237) · asystemsxyz, Sanjiv.Satoor and Greg, NVIDIA Developer Forums, 2026-04-20 to 2026-05-08  
Distinguishes memory partitions and profiler counters from DRAM channels.

- Markdown · `4b219a92a3fd527b289364928ee02916f53277967a0ac0f9c571c3e40a6027ce`

## UVM

[Maximizing Unified Memory Performance in CUDA, article text](https://developer.nvidia.com/blog/maximizing-unified-memory-performance-cuda/) · Nikolay Sakharnykh, NVIDIA, 2017-11-20  
Separates migration sizes and fault groups from page table entries.

- Markdown · `ba20d6649db01655dc252e52f5ed31757fe7ece778c04de8d07822d55232490e`

## UM2

[Improving GPU Memory Oversubscription Performance, article text](https://developer.nvidia.com/blog/improving-gpu-memory-oversubscription-performance/) · Chirayu Garg and Nikolay Sakharnykh, NVIDIA, 2021-10-05  
Tests oversubscribed memory access patterns including V100 on x86 and POWER9.

- Markdown · `8ec4d22ec51ea781fbf5bd9bbd498da01a7286e25d6836701dc5c619e384d57b`

## HBM

[NVIDIA Tesla P100](https://images.nvidia.com/content/pdf/tesla/whitepaper/pascal-architecture-whitepaper.pdf) · NVIDIA, 2016  
Background on the stacked memory design cited by WP, separate from V100 measurements.

- PDF · `f5750474fc950156db7f9494343f3daa4eb070c308a3a6f47f653168de5e6513`
- Text · `1aa6a061459dc0dc0e235f86fc92b8fd0d8a032b909fdd0a4c406d118a0b45fe`

## SK

[Expanding the Boundaries of the AI Revolution](https://developer.download.nvidia.com/video/gputechconf/gtc/2019/presentation/s9978-an-in-depth-study-of-hbm-presented-by-sk-hynix.pdf) · Changyong Ahn and Nayoung Lee, SK hynix, March 2019, GTC S9978  
Explains HBM2 channel and pseudochannel organization.

- PDF · `93a60bfc4d29dcbed5b6da83891872684df516a55589fd179f0523d6c13a497c`
- Text · `4a18baa356b6e08eba96534125e03498bddb1f64f945205db2ea9b6d9b8328cd`

## DRAM

[Fine-Grained DRAM, Energy-Efficient DRAM for Extreme Bandwidth Systems](https://research.nvidia.com/sites/default/files/pubs/2017-10_Fine-Grained-DRAM%3A-Energy-Efficient/oconnor_and_chatterjee.micro2017.pdf) · O’Connor et al., NVIDIA and collaborators, MICRO 2017  
Describes the baseline HBM2 row buffer, banks and channel assumptions in §§1–2.

- PDF · `b2c8b93b879fe85c44ec5f890331478cc64ffda79a4fa21130bf78fca21b247c`
- Text · `c59fa844b6facb4cf2ca335e6509679d9b8169428946c52dfb0678b02bcaa156`

## Lutz

[Triton Join, Efficiently Scaling to a Large Join State on GPUs with Fast Interconnects](https://hpi.de/oldsite/fileadmin/user_upload/fachgebiete/rabl/publications/2022/triton2022lutz.pdf) · Lutz, Breß, Zeuch, Rabl and Markl, 2022  
Figure 7 separates cached and missed translations for V100 device and host pages.

- PDF · `8324b4e6526aad325a248f145f1cfb118f7e311049842be1115f3db7ceb6dcf9`
- Text · `8602cebe729844381c0a700f4095658f94b4873285aa439255c8e8e5ab934926`

## M

[NVIDIA Tensor Core Programmability, Performance & Precision](https://arxiv.org/pdf/1803.04014) · Markidis, Chien, Laure, Peng and Vetter, arXiv 1803.04014  
Compares WMMA, CUTLASS and cuBLAS on V100 and the cost of accuracy.

- PDF · `1e8e2b40587d539ee775b0a784f3da13b6df20af5ad0dfec038716effbfd068c`
- Text · `df7fa0a999f3f61f2260d0a9afb9deb8dd01a3810b760fe11f1a5f793c38812f`

## Li

[FTTN, Feature-Targeted Testing for Numerical Properties of NVIDIA & AMD Matrix Accelerators](https://arxiv.org/pdf/2403.00232) · Xinyi Li et al., 2024-03-01, v1  
Table III distinguishes accumulation and final conversion on V100.

- PDF · `bcc23b21e1e0bff3ffec8f85ee5262e49ddc26737db19e188ae766c8f5ff48dc`
- Text · `7cdf326fb4ee6871ef75f4fef972bc155b92f6d4797fd441b9717293bd93539f`

## Bristol

[On the Porting and Optimisation of Physics Simulations for Heterogeneous Parallel Processors](https://research-information.bris.ac.uk/ws/portalfiles/portal/238461898/Final_Copy_2019_06_25_Martineau_M_PhD.pdf) · Matt J. Martineau, University of Bristol, 2019-06-03  
Figures 4.2–4.4 distinguish empty launch, pure write and pointer latency. Appendices A–B report instruction and cache tests.

- PDF · `b5138ed124ce7845bf5f6cddd7ed293d462262a2e87e0dae9c1176bb0a6d3781`
- Text · `e27a3896582b0dcb7e1d6a912848c910f5df3dedb52a47b0fe152062c42a97d4`

## Skinny

[v100-skinny matched kernel bandwidth](https://github.com/dnv2003/v100-skinny/blob/main/results/kernel_matched_20260819.csv) · Dennis Vertzyas, v1.1, 2026-08-19  
Reports a measured read ceiling and copy baseline in the same process as the low-bit multiplies.

- Markdown · `e8a1af16a95a364d3bb1af23dd8ed004765e7bf826269230fa33ba95aa7f01ba`

## R

[Modeling Deep Learning Accelerator Enabled GPUs](https://arxiv.org/pdf/1811.08309) · Md Aamir Raihan, Negar Goli and Tor M. Aamodt, arXiv 1811.08309v2, 2019-02-21  
Gives cumulative HMMA timings on Titan V and a proposed execution model for Volta.

- PDF · `91da858e4d5f85edb90f4f4f0bae029d376b51dd2963e067e101e48234dc6624`
- Text · `8968a69a578871d4aa2d2f4fa7f8839e5980a25510054d7c0da191f4151f0540`

## Lenovo

[What’s New – July 2018](https://lenovopress.lenovo.com/lp0915.pdf) · Lenovo, LP0915, 2018-07-17  
Confirms the 16 GB PCIe FHHL option in the ThinkSystem product line.

- PDF · `5df593b02a035a392bc55ba8633ed5213a4c0198f0004d4936ec0317e5c887bc`
- Text · `0a91a9b8e4e534e3a8f34457e1cf95aa974a3620864c0e81e5e6bf4ca5f8003c`

## Wang

[4028 GV100 異構伺服器性能實測](https://www.pure-perspective.org/local_ai/4028-gv100.html) · Peir-Ru Wang, Pure Perspective, 2026-08-23  
Reports NVML application clocks, power settings and local-copy measurements on PCIe V100, V100S and FHHL in one server.

- Markdown · `4486f030fcae1921b08923a1a587873637ce02766583520e172bf76c2d651675`

## DGP

[DGX Station benchmark, device data](https://gist.github.com/fo40225/2a7b474f1b37c3cf262efbe4c18fe35e) · fo40225, 2019-09-10  
Shows the 300 W power limit on all four 32 GB Station modules in an actual driver readout.

- Markdown · `d6b7bf4760853beb77d3c98e21a183743fd7180a41a9e7c67baabb796d27e96b`

## Documents still missing

Checked 2026-12-28 UTC. These entries have no local file or checksum.

| Requested NVIDIA board document | Where checked | What is available |
|---|---|---|
| SXM2 16 and 32 GB electrical and thermal product brief | NVIDIA product literature (its V100 page is gone) and [Internet Archive lookup for the candidate filename](https://archive.org/wayback/available?url=images.nvidia.com/content/tesla/pdf/Tesla-V100-SXM2-Product-Brief.pdf) | No standalone brief confirmed. DS18, DS, WP and the two tuning guides cover these cards. |
| Tesla V100 FHHL product brief or data sheet | NVIDIA literature (page gone) and [archive lookup](https://archive.org/wayback/available?url=images.nvidia.com/content/tesla/pdf/Tesla-V100-FHHL-Product-Brief.pdf) | No original found in English, Chinese or Russian. The archive query returned 503. Lenovo confirms the option. Wang supplies operating measurements. ChipDB is a lead only. |
| V100-DGXS 16 and 32 GB standalone board briefs | [DGX Station documentation](https://docs.nvidia.com/dgx/archives/dgx-station-user-guide/index.html) and [archive lookup](https://archive.org/wayback/available?url=images.nvidia.com/content/tesla/pdf/Tesla-V100-DGXS-Product-Brief.pdf) | DG and DW document the installed GPUs. No separate module brief confirmed. |

The archive queries test plausible names only. They cannot establish that a brief never existed. PS was retrieved through a mirror with an untrusted certificate. Its document ID and clocks match the independently indexed pages 3–4 and UGA device clocks. For PLI measurements see [the measurement index](../kernels/INDEX.md#pli).
