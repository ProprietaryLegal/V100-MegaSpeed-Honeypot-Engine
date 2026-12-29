# V100 memory clock sources

Saved 2026-12-28 UTC. SHA-256 values identify the copies used for this guide. PDF text comes from `pdftotext -layout`. Web copies retain the source language. Follow the source link for figures and attachments. Commands in these records belong to their authors.

## Specifications and measured papers

### Tesla V100 PCIe product brief

NVIDIA · 2018-03 v05 · [Source](https://images.nvidia.com/content/tesla/pdf/Tesla-V100-PCIe-Product-Brief.pdf) · Saved 2026-12-28

Tables 2 and 5 give the memory clock and thermal limits.

- PDF · `a1d65c594f8a6697d8ad43ee285b7b4cfa6445b01a546e38a2db3d7d54c29901`
- Text · `bbe69b4e0b711864be913abae2feee3dd869cc892445c83e666376555e5c8d5c`

### V100 Tensor Core GPU

NVIDIA · r5 · [Source](https://images.nvidia.com/content/technologies/volta/pdf/volta-v100-datasheet-update-us-1165301-r5.pdf) · Saved 2026-12-28

Compares V100, SXM2 and V100S bandwidth and power.

- PDF · `e8603e060a804598e6519478973457bceeaf64a602c47c642914d9cf6d650c1a`
- Text · `c149fef2eab4764912130255120a8e6e7f2320bce4383d7f746afa4b826147f3`

### Tesla V100 GPU architecture

NVIDIA · v1.1 August 2017 · [Source](https://images.nvidia.com/content/volta-architecture/pdf/volta-architecture-whitepaper.pdf) · Saved 2026-12-28

GV100 controllers, four stacks and dedicated ECC appear on pp. 8 and 21–22.

- PDF · `86ab6ff6b0d8633fc196f709810f20e185769af0698ec9274034119bf3feec8d`
- Text · `448a03d9048e28acede247d8f76612de2b37bfc5cd7f70b83c940f812766683d`

### Tesla P100 PCIe product brief

NVIDIA · 2016-10 v01 · [Source](https://images.nvidia.com/content/pdf/tesla/NV-tesla-p100-pcie-PB-08248-001-v01.pdf) · Saved 2026-12-28

Gives the GP100 baseline for the P100 experiments.

- PDF · `bda27f98b088ab9ff54e374048e18093374c510c781efcad1e9325b301df4662`
- Text · `42cb917098a9f5a5fa975c57594bbe6530b96a83b00dc2c3792c796482147ab8`

### NVML API Reference Guide

NVIDIA · R620 · [Source](https://docs.nvidia.com/deploy/nvml-api/latest/pdf/NVML_API_Reference_Guide.pdf) · Saved 2026-12-28

Device commands and queries separate SM locks from memory locks.

- PDF · `e193597d82aabd4c41fdef138cd63959dd41f7c8018dade0de852028553e0ef2`
- Text · `0165ccca04c987928fc1fb4837fc8ca4e3c2a6f6f59913be7e71b5ef14794beb`

### High Bandwidth Memory DRAM (HBM1, HBM2), preview

JEDEC · 2021-02 JESD235D · [Source](https://avadocuments2026.com/preview/jedec-jesd235d-2021.pdf) · Saved 2026-12-28

Includes supply rails, stack examples, command semantics and refresh scheduling.

- PDF · `35326a14c1d6e34b025f8756a2d764c19647fd768a10c0f71584e37776a5a80c`
- Text · `5a7b5e62edd4aa5f0b05fa95890d9866ad727f6536cf1c9b7efab207f6096851`

### Characterizing and Mitigating Soft Errors in GPU DRAM

Sullivan et al., NVIDIA · MICRO 2021 · [Source](https://d1qx31qr3h6wln.cloudfront.net/publications/MICRO_2021_HBM2_Soft_Errors_0.pdf) · Saved 2026-12-28

Shows ECC coverage and failure modes under irradiation.

- PDF · `41a95ac6cc78f3a6c12679e578d1bb5c7ed563fb5b50b071aa4b02b082fe0338`
- Text · `1f2480578cf43f38b032d89d95ece4e6705872f2dc345cf0b03ba54c9fcad147`

### Understanding GPU Memory Corruption at Extreme Scale

Oles et al. · ICS 2024 · [Source](https://par.nsf.gov/servlets/purl/10565289) · Saved 2026-12-28

Measures V100 double-bit errors and retirements on Summit.

- PDF · `0a56bf863747c7675893de0881586ba55771aa7d3b2fc06b94f6aa3b02fa4462`
- Text · `0740c33465082cf2976cac2113d281283a5779c217ca299a6a886936bac76fb8`

### Understanding Power Consumption and Reliability of High-Bandwidth Memory with Voltage Underscaling

Nabavi Larimi et al. · DATE 2021 · [Source](https://people.inf.ethz.ch/omutlu/pub/HBM-undervolting_date21.pdf) · Saved 2026-12-28

Separates HBM voltage margin and power from system power on FPGAs.

- PDF · `3dc9eeb4c22f4deb30b35397fa3823d3d97cb04407251798645e661820b76d8c`
- Text · `e12d9f3437843f8815c06fd62b92fb85618471b8db5a39eca9c408bea9f21f5d`

### Temperature Estimation of HBM2 Channels with Tail Distribution of Retention Errors in FPGA-HBM2 Platform

Kwon et al. · Electronics 12 (2023), 32 · [Source](https://mdpi-res.com/d_attachment/electronics/electronics-12-00032/article_deploy/electronics-12-00032.pdf) · Saved 2026-12-28

Measures retention against refresh time and die temperature.

- PDF · `1181f5054ecace47baffaf4838963596d1fdcfe7006030e2babdc7c064bb958c`
- Text · `943c00783d7e2e99e9e1b4bd20a915c950ba893c2dd0a8e6960aa2159ba4a42d`

### Read Disturbance in High Bandwidth Memory

Olgun et al. · DSN 2024 · [Source](https://dsn2024uq.github.io/Proceedings/pdfs/DSN2024-6rvE3SSpzFYmysif75Dkid/410500a075/410500a075.pdf) · Saved 2026-12-28

Measures how row activations and temperature affect real HBM2 chips.

- PDF · `597d891fba57e0e9823af1ba71b59753995ef0e941296b278d36ff16ae5cc26d`
- Text · `bfb582d8c330b7fb047babcaf770d513d04cd67f6e960184cb803e618f278129`

### High Performance Next Generation Deep Learning Clusters

Julie Bernauer, NVIDIA · GTC 2020-05-21 S22047 · [Source](https://developer.download.nvidia.com/video/gputechconf/gtc/2020/presentations/s22047-high-performance-next-generation-deep-learning-clusters.pdf) · Saved 2026-12-28

Slide 20 lists the factory high-bandwidth SXM3-H variant separately.

- PDF · `6080481107ba8e928f8f1aa936cb650e00e28c884fcf094ce08ea702da7ee560`
- Text · `bee15dce1b8311c05e719992a59024907f8eb0e2bdab6a70fe3e73976076f570`

## Device documentation and field studies

### High Bandwidth Memory DRAM

JEDEC · JESD235B Nov 2018, archived 2019-12-12 · [Source](https://web.archive.org/web/20191212034111/https://www.jedec.org/standards-documents/docs/jesd235a) · Saved 2026-12-28

The public synopsis describes independent channels and the stacked interface.

- Markdown · `c85949ea2c8fde90e1706464e7ff7a0c28dc3fde53f67742e96e7a54ab247e0a`

### Aquabolt 8 GB HBM2

Samsung Electronics · 2018-01-11, archived copy · [Source](https://web.archive.org/web/20250101id_/https://news.samsung.com/global/samsung-starts-producing-8-gigabyte-high-bandwidth-memory-2-with-highest-data-transmission-speed) · Saved 2026-12-28

The chipmaker describes eight dies, speed grades and voltage.

- Markdown · `f368b1c8f3ae77fe95d96c6848cb538ac122d5e4ccf668dd691c3ee7fd69d948`

### The story of SK hynix HBM development

SK hynix Newsroom · 2022-09-08 · Saved 2026-12-28

Distinguishes HBM2 and HBM2E generations.

- Markdown · `b1dbd91b3de74055e226d19a7a157c4fce5d49a2c0b862b651a0423c48c02a1e`

### NVIDIA System Management Interface

NVIDIA · online manual 2026-12-28 · [Source](https://docs.nvidia.com/deploy/nvidia-smi/index.html) · Saved 2026-12-28

Clock flags, reset scope and recovery rules are searchable by switch.

- Markdown · `19fb318a8938803004ca0d12e2381b8c6291032ec223f81975dfed492f4fc3b8`

### NVML device commands

NVIDIA · R620 · [Source](https://docs.nvidia.com/deploy/nvml-api/latest/api/group__nvmlDeviceCommands.html) · Saved 2026-12-28

Clock and power setters list device support and errors.

- Markdown · `88c5713fca20c992085dfac1b197734051d618f4124c921080ecf9f97dd0d4d4`

### NVML device queries

NVIDIA · R620 · [Source](https://docs.nvidia.com/deploy/nvml-api/latest/api/group__nvmlDeviceQueries.html) · Saved 2026-12-28

Lists supported clocks, ECC locations and power queries.

- Markdown · `8a97f12de864f8c19b72b245c9411d45108383ebf985da4e3c2f5a1a8e097f52`

### Data persistence

NVIDIA · online edition 2026-12-28 · [Source](https://docs.nvidia.com/deploy/driver-persistence/data-persistence.html) · Saved 2026-12-28

Separates GPU, driver and board lifetimes.

- Markdown · `1d8f167a0afbd2c9bfae349e4e72a198c7e95fb63863ccc5faa929d6f4c2754d`

### Blacklisting and ECC error recovery

NVIDIA · online edition 2026-12-28 · [Source](https://docs.nvidia.com/deploy/dynamic-page-retirement/latest/blacklisting-and-ecc-error-recovery.html) · Saved 2026-12-28

Explains when a retired page leaves the allocator.

- Markdown · `21f96ced8bdea3e22932e18b8cd35eb3e89d705d070d6615af1f05d2d1a40983`

### GPU node triage

NVIDIA · online edition 2026-12-28 · [Source](https://docs.nvidia.com/deploy/gpu-debug-guidelines/latest/gpu-node-triage.html) · Saved 2026-12-28

Identifies the response to Xid 48 with or without 63 or 64.

- Markdown · `addcf8e31ddf5c56270667ce34cd6f0d7ac57de0ba34fac888530a00c14c3dd5`

### Common Xid errors, Volta and older

NVIDIA · archive §4 · [Source](https://docs.nvidia.com/deploy/xid-errors/archive/index.html) · Saved 2026-12-28

The archived guide covers Volta fault classes and page retirement.

- Markdown · `8bafb703e67aa66709163d3b089a37093132dcb438d02fd97dfc4d60a8fc1651`

### Analyzing Xid errors with the Xid catalog

NVIDIA · online edition 2026-12-28 · [Source](https://docs.nvidia.com/deploy/xid-errors/analyzing-xid-catalog.html) · Saved 2026-12-28

Distinguishes memory events, application errors and recovery notices.

- Markdown · `6c1064edbebd1c7e90b364916c0486709ed449e59ea7874458e8b689c1ec6598`

### Memory Clock Table Specifications

NVIDIA · 2018-01-26 · [Source](https://download.nvidia.com/open-gpu-doc/MemoryClockTable/1/MemoryClockTable.html) · Saved 2026-12-28

Describes firmware clock table fields.

- Markdown · `fb663a0e6e0d4cc8b6153b64a9c09e6abd96ef7e4b57f8e55959eca1eb31e01a`

### Memory Tweak Table Specifications

NVIDIA · 2018-01-26 · [Source](https://download.nvidia.com/open-gpu-doc/MemoryTweakTable/1/MemoryTweakTable.html) · Saved 2026-12-28

Describes timing entries separate from clock selection.

- Markdown · `91ba5db5a212210e1d79f592e30de02e972255dbb3dad58570a08dcee83b6c2e`

### V100 超频研究手册

1CatAI · 2026-10-29 to 2026-11-09 trials · [Source](https://1catai.com/results/v100-overclock/) · Saved 2026-12-28

Gives vendor enumeration, per-card tables, read and model comparisons and silent mismatches.

- Markdown · `8abee8676a693db0168a52898ad23d5897e7b80c9f5b3a23f3be432fa895de76`

### Tesla V100 overclock

DmNep, Habr · 2026-12-21 · [Source](https://habr.com/ru/articles/1123308/) · Saved 2026-12-28

Russian first-hand report of a six-card experiment.

- Markdown · `fc2ad1bb6906d5769168b00500b9e533e02aaa599882306cc111a51db40ebfd4`

### Tesla V100 overclock discussion

Habr participants · 2026-12-22 onward · [Source](https://habr.com/ru/articles/1123308/comments/) · Saved 2026-12-28

Preserves reader questions and the operator’s replies.

- Markdown · `4f8fc4b6bb7b88cc3d9e36bfb060555da352f2e495c5153bd055464afe10adb5`

### Titan V GPU core vs HBM2 overclocking

GamersNexus · 2017-12-14 · [Source](https://gamersnexus.net/guides/3172-nvidia-titana-v-gpu-core-vs-hbm2-memory-overclocking) · Saved 2026-12-28

Isolates Titan V core and HBM changes in graphics workloads.

- Markdown · `7cfdbbe52e8288852f049e421b229ff8933164e758951fb410feebf84e0c2a28`

### Titan V gaming benchmarks

GamersNexus · 2017-12-12 · [Source](https://gamersnexus.net/guides/3170-titan-v-gaming-benchmarks-async-future-bright-volta) · Saved 2026-12-28

Records memory settings, artifacts and temperature.

- Markdown · `86176d120665a6af9b126cf6ff3c8a728c6aba79f875ce6de1b81796ba7165be`

### FBR RAM Downloader

FBR ROM · 2026, online edition · [Source](https://fbrrom.com/posts/fbr-ram-downloader) · Saved 2026-12-28

The authors describe discovering the usable GV100 path and testing it.

- Markdown · `58d889ca5d88e0aa706be35684051118f7df8bfd796aeab22419fb8ddb6885d1`

### V100 HBM2 unlock

nvdriver contributors · online edition 2026-12-28 · [Source](https://nvdriver.wiki/v100-hbm2-unlock/) · Saved 2026-12-28

Documents driver knobs and what the calculator assumes.

- Markdown · `70f6211d7b88d2f194803e1e00e1731593adb84aaafc8b98e8bf1f9d0948a4e9`

### Device commands, prior edition

NVIDIA · R550 · [Source](https://docs.nvidia.com/deploy/archive/R550/nvml-api/group__nvmlDeviceCommands.html) · Saved 2026-12-28

Confirms that the Ampere memory-lock cutoff predates R620.

- Markdown · `66c19e9d10708d17f560784e10dc231a411d0da56c598433a7fcbce1aeccc9e8`

### Page retirement implementation

NVIDIA · online edition 2026-12-28 · [Source](https://docs.nvidia.com/deploy/dynamic-page-retirement/latest/implementation.html) · Saved 2026-12-28

Describes ECC thresholds for marking a page.

- Markdown · `eead3c21b4205aeb42c9b99375d6839e9f1fb9df7614ff3eb30d0fc5e2489cae`

### Dynamic page retirement FAQ

NVIDIA · online edition 2026-12-28 · [Source](https://docs.nvidia.com/deploy/dynamic-page-retirement/latest/faq.html) · Saved 2026-12-28

Explains lifetime behavior and service thresholds.

- Markdown · `22787a86028c7dfac10b1d50f19ad003cd557e3e4ec42e51af2c35d8c22d7736`

### Availability of dynamic retirement

NVIDIA · online edition 2026-12-28 · [Source](https://docs.nvidia.com/deploy/dynamic-page-retirement/latest/availability.html) · Saved 2026-12-28

Lists supported devices for the mechanism.

- Markdown · `342d7401d401ce43f4fd270c2e3d1285f6abdf8ea9bf682dc48ee890a8c6a030`

## Clock tools and operator reports

### FBR RAM Downloader

FBR-ROM · 2026-11-30 · 3cf45c25de · [Source](https://github.com/FBR-ROM/FBR-RAM-Downloader/blob/3cf45c25de06b7cce7c26722f906d30d786ad2ae/README.md) · Saved 2026-12-28

Lists stock exceptions, supported steps, results and prior work.

- Markdown · `68e88e90d70eae371eaf4dc66180972c06cb0a588b99b598f8c0219d237e408f`

### 170tune

cachenetics · 2026-09-28 · 5eb4775063 · [Source](https://github.com/cachenetics/170tune/blob/5eb4775063b6cc055607ee5affecd210b13f0156/README.md) · Saved 2026-12-28

Describes GA100 timing, clock and refresh controls.

- Markdown · `375882f33b085505fa161584c66160b59cd22f4ef50073275695791d7f56fd6f`

### Understanding HBM timing

cachenetics · 2026-09-28 · 5eb4775063 · [Source](https://github.com/cachenetics/170tune/blob/5eb4775063b6cc055607ee5affecd210b13f0156/docs/hbm-timing-understanding.md) · Saved 2026-12-28

Connects DRAM timing cycles to margin.

- Markdown · `1b6ae003d53fd6381f2437b8ca32ce754fa5b9a5cb9dc26e225d5ec44e5e3336`

### 170tune reference matrices, memory section

cachenetics · 2026-09-28 · 5eb4775063 · [Source](https://github.com/cachenetics/170tune/blob/5eb4775063b6cc055607ee5affecd210b13f0156/docs/reference-matrices.md) · Saved 2026-12-28

Gives bandwidth, power and temperature across the CMP 170HX ladder.

- Markdown · `fac83540418991a71692b3efcffc1990263ea3109da7874a47d1b54750d11d15`

### Volta Doctor

wjsghk7664 · 2026-12-26 · 0ad81852d2 · [Source](https://github.com/wjsghk7664/volta-doctor/blob/0ad81852d2c19ed084751c7ddf4031f3f526aef2/README.md) · Saved 2026-12-28

Documents clock probing and the running guard.

- Markdown · `b38b482dc2f4c327565e3d5bb8d3cd9f165279da470f54bdae40a8fd9ad06632`

### Volta Doctor safety model

wjsghk7664 · 2026-12-26 · 0ad81852d2 · [Source](https://github.com/wjsghk7664/volta-doctor/blob/0ad81852d2c19ed084751c7ddf4031f3f526aef2/docs/SAFETY.md) · Saved 2026-12-28

Shows rollback thresholds and what they cannot establish.

- Markdown · `e42e81843dfe2393a7051f81a62e115e909cae126f84d9cbb1b18c8564834f83`

### V100 notes

nvdriver · 2026-12-28 · 3c93732635 · [Source](https://github.com/nvdriver/nvdriver/blob/3c937326357de37af16467129296d77fb2300515/docs/v100-notes.md) · Saved 2026-12-28

Compares drivers and reports NVML and workload behavior.

- Markdown · `072f620b47b9783a22ac345f7618103ae57b674be69499d60e335fcbbca54e28`

### V100 HBM2 overclock

DmNep · 2026-12-09 · 86a93a7cd7 · [Source](https://github.com/DmNep/v100-hbm2-overclock/blob/86a93a7cd7b9e165035e960e39c4fc8e474889c3/README.md) · Saved 2026-12-28

Reports a stepped six-card run with independent checks.

- Markdown · `a408e713aa5acd7f4033b00ef6724929a299c29888a445e7ad4dc54acd1580dd`

### V100 HBM OC for Windows

lube8163-lab · 2026-11-29 · 1d9f5ccc55 · [Source](https://github.com/lube8163-lab/v100-hbm-oc-windows/blob/1d9f5ccc551daecbbd0882f2c4df9073dc5532f4/README.md) · Saved 2026-12-28

Describes driver-enforced time limits on changes.

- Markdown · `2c93dfafa2029cd118ab2b50277e3c7238dde92987f73a98251841bfbe6943c8`

### Windows V100 comparison

lube8163-lab · 2026-11-29 · 1d9f5ccc55 · [Source](https://github.com/lube8163-lab/v100-hbm-oc-windows/blob/1d9f5ccc551daecbbd0882f2c4df9073dc5532f4/docs/RESULTS.md) · Saved 2026-12-28

Gives short Qwen and bandwidth figures at 250 W.

- Markdown · `2e900d4a3ceef04f94553f0ecaa1821ab468f160d92d88e2ce4b9e171fc09fb9`

### Continuous stability and practical value

lube8163-lab · 2026-11-29 · 1d9f5ccc55 · [Source](https://github.com/lube8163-lab/v100-hbm-oc-windows/blob/1d9f5ccc551daecbbd0882f2c4df9073dc5532f4/docs/STABILITY.md) · Saved 2026-12-28

Compares ECC, watts, HBM temperature and Inkling decode at two core settings.

- Markdown · `a6329fe3e19fb5f7b08c19afc9b896b3e7211bc0cc805196dfaf82be37c8fff4`

### Tesla V100-SXM2 vBIOS experiments

YuanYin72 · 2026-12-03 · beeca7adf6 · [Source](https://github.com/YuanYin72/tesla-v100-vbios-unlock/blob/beeca7adf69779f5d6e899ecd2f467ab11964566/README.md) · Saved 2026-12-28

Separates the reported max, requested and sustained clocks.

- Markdown · `da48d59df77149e2ac711f697b77915f00381c11522ec66a507a518da7d0d0a2`

### HBM strap and memory clock

YuanYin72 · 2026-12-03 · beeca7adf6 · [Source](https://github.com/YuanYin72/tesla-v100-vbios-unlock/blob/beeca7adf69779f5d6e899ecd2f467ab11964566/docs/06-memory-clock.md) · Saved 2026-12-28

Records the single exposed memory bin, rejected driver requests and error boundary.

- Markdown · `fc26f3bbbd4bedaa5db812e81b66a3168ad41a8193879c8d58afc284905d89b7`

### Flashing lessons

YuanYin72 · 2026-12-03 · beeca7adf6 · [Source](https://github.com/YuanYin72/tesla-v100-vbios-unlock/blob/beeca7adf69779f5d6e899ecd2f467ab11964566/docs/08-flashing-lessons.md) · Saved 2026-12-28

Documents failed programming and a failed Titan V segment swap.

- Markdown · `fe801ab4e2e08559619155c1d800e5f6a907d0c3ec803fd5a51592ba8ed983b7`

### Negative results

YuanYin72 · 2026-12-03 · beeca7adf6 · [Source](https://github.com/YuanYin72/tesla-v100-vbios-unlock/blob/beeca7adf69779f5d6e899ecd2f467ab11964566/docs/07-negative-results.md) · Saved 2026-12-28

Shows why changing a reported value can leave speed unchanged.

- Markdown · `a12ff68d85e4dd8dd50c0e3dd22e59fc29903e9115c9a90048dd23a02a74d4f0`

### nvdriver V100 overclock

The-Geek-Freaks · 2026-12-08 · 0ec97fb2c4 · [Source](https://github.com/The-Geek-Freaks/nvdriver-v100-overclock/blob/0ec97fb2c4cf583da2bcfbdd36cda5fceb906a5f/README.md) · Saved 2026-12-28

Eight-card test changes both core and memory.

- Markdown · `a4d7c163a7c79254ec04316669a96f0c87a533d1d97b178c564003ac357eaf8b`

### V100-OC

Warabii1248 · 2026-12-10 · 038c3e4372 · [Source](https://github.com/Warabii1248/V100-OC/blob/038c3e4372a2eaa6e22cc67918b3420c939da220/README.md) · Saved 2026-12-28

Distinguishes a modified timing profile from a change to NDIV alone.

- Markdown · `9e8202c7a0253cb416f73c0847eac7f83566e5eca38d6c734bc116ed46a48a44`

### V100 HBM OC verification

super001363 · 2026-12-06 · c3ff25dba6 · [Source](https://github.com/super001363/v100-hbm-oc-verify/blob/c3ff25dba68482428881e4e992431c2814640314/README.md) · Saved 2026-12-28

The operator reports a PCIe clock trial with workload checks.

- Markdown · `df26920794556c0db2c72c21c7dc9027e3ffda34fbe06a895c87f5358fb373db`

### GV100 Tuner Studio

mtbsk8 · 2026-12-10 · 81512ec29a · [Source](https://github.com/mtbsk8/gv100-tuner-studio/blob/81512ec29a462510badf8e584de61e8759a3e19b/README.md) · Saved 2026-12-28

Describes Windows firmware overrides and a 16 GB failure.

- Markdown · `605f634f7362c1288baf19f75584ccb6cf7af66e019ed1d402fdd08c9124db53`

### FBR GP100 extension

gloom1984 · 2026-12-11 · aef2255f1b · [Source](https://github.com/gloom1984/fbr-ram-downloader-gp100/blob/aef2255f1b8386049a0581cc4dc8b2b90a499ad2/README.md) · Saved 2026-12-28

Explains GP100 unicast verification and its limitations.

- Markdown · `32b16111196f3a7f2b3f7b5c284c345605d921d36644d4e113d37e9aa4bbc5ad`

### Tesla P100 overclocking

A4ax · 2026-12-25 · 3e4e8f3d5e · [Source](https://github.com/A4ax/Tesla-P100-overclocking/blob/3e4e8f3d5e0427b8dfc03094c6f63d5c9206f8ac/README.md) · Saved 2026-12-28

Reports a volatile GP100 core and memory profile.

- Markdown · `fad22487a43a058438d716b36cc133ee10b28a91497e4faf9adc3111cb72cc47`

### CMP100-210, memory results and board table

duggasco · 2026-09-09 · 0e5447b113 · [Source](https://github.com/duggasco/CMP100-210/blob/0e5447b11373e5e16fe0fd6533633194a4559331/README.md) · Saved 2026-12-28

Documents the different GV100 mining board and its multi-stage change.

- Markdown · `a6c4929f4ae181697e78d1afa8ef76bf3163a539c3a47761c27429c2c37ae7f2`

### CMP unlocker, HBM section

asm64-hooligan · 2026-09-06 · dea1e84871 · [Source](https://github.com/asm64-hooligan/cmpunlocker/blob/dea1e8487110918a9135f41863ac33a1f3effacc/README.md) · Saved 2026-12-28

Identifies the driver-based GA100 clock controls.

- Markdown · `c24eb5f0a4d7016a9bd981c41e936675708a07766d2bcc5923c52a11cf2ac35a`

### StrataV100

dollarwong · 2026-12-06 · 2a7493a1cd · [Source](https://github.com/dollarwong/strataV100/blob/2a7493a1cdb96e76f664911d6d05a5fd7d3af08e/README.md) · Saved 2026-12-28

Chinese model report compares stock and raised clocks under nvdriver.

- Markdown · `9ff8b0abbb863b93ea58c747fbb59d1beba209ca9255c8b5a23fb801384a1daa`

### Clockwork environment

MachineLearningSystem · 2022-02-02 · 6ce83e0290 · [Source](https://github.com/MachineLearningSystem/clockwork/blob/6ce83e029051015ce1df6135b55256d214fd9503/docs/environment.md) · Saved 2026-12-28

Gives a Volta supported-clock example.

- Markdown · `6ea296d62a84a61faaad3310a145910ac6ccefb92ff9733ca0a020342140153e`

### Tesla V100 vBIOS research

xmm2333 · 2026-10-25 · 31238ef9ee · [Source](https://github.com/xmm2333/Tesla-v100-vbios-research/blob/31238ef9ee891a998f2580342cafe72823cd0e70/README.md) · Saved 2026-12-28

Documents the earlier Chinese firmware experiment.

- Markdown · `7659a8f128b63989f1c7d7f2c1125413350110de78d89a578daca3aa277ed5ec`

### V100 vBIOS research

scvxzf1 · 2026-10-26 · 926bdcf91f · [Source](https://github.com/scvxzf1/v100-vbios-research/blob/926bdcf91f1ff4dc47dbab5bfe354febcd46dcc8/README.md) · Saved 2026-12-28

Reports power and core results and distinguishes the displayed maximum.

- Markdown · `f60b1dd76fac9aeca42b31b87456d3269bda2485a38ab0d3f268e77996830e80`

### Eight V100 benchmark

The-Geek-Freaks · 2026-12-08 · 0ec97fb2c4 · [Source](https://github.com/The-Geek-Freaks/nvdriver-v100-overclock/blob/0ec97fb2c4cf583da2bcfbdd36cda5fceb906a5f/docs/BENCHMARK.md) · Saved 2026-12-28

Provides run counts, workloads and the failed higher setting.

- Markdown · `79a1b12221dbc32d2ebeadf1797045a3a144638d1cceef26de9b61d2407b024a`

### V100 verification revisions

super001363 · 2026-12-06 · c3ff25dba6 · [Source](https://github.com/super001363/v100-hbm-oc-verify/blob/c3ff25dba68482428881e4e992431c2814640314/REVISIONS.md) · Saved 2026-12-28

Reports a retest after the earlier 1,120.5 MHz failure.

- Markdown · `3a9141c2767deb8807487fd98e3a9ae698311687971c3ba5e303ead8c39bd426`

### Volta NVFP4, power measurements

gilby · 2026-08-27 · b1a2181702 · [Source](https://github.com/gilby/volta-nvfp4/blob/b1a2181702e609dc92591343e46c63d1324ade43/README.md) · Saved 2026-12-28

Reports V100 PCIe throughput and actual power at two caps.

- Markdown · `9612af1717da9ffd27efb265032006ca575718c1d560adb5f8b13bae823cc07d`

## Reports from operators and driver developers

### nvdriver #76 · V100-PCIE-32GB: v100_hbm_ndiv=82/78 (1107/1053 MHz) is unstable - NaN logits then GPU hang; 67 (905 MHz) is stable

binarybrian and participants · 2026-12-01 · [Source](https://github.com/nvdriver/nvdriver/issues/76) · Saved 2026-12-28

Documents NaNs and hangs on PCIe despite clean ECC counts.

- Markdown · `f6c028cee243cb61bd0d030eac0e1fa7539713af8acff9a5948bae75bedf0098`

### nvdriver #160 · V100-SXM2 x8: first CUDA job triggers HBM back-off 1107->1053 MHz on all GPUs, RM_ALLOC class=0x40 status=0x65, 'device busy or unavailable'

kklouzal and participants · 2026-12-02 · [Source](https://github.com/nvdriver/nvdriver/issues/160) · Saved 2026-12-28

Shows the difference between driver start failures and testing data at each step.

- Markdown · `d65e302536d494f4869fa99fff9e89f8cf824bc823898d2264cbe79d1d297219`

### nvdriver #367 · Field report: V100-SXM2 LLM serving — at the VOLT-less 1290 MHz cap, prefill is ~9% below stock while +26% HBM gives no decode gain

lotteryxp and participants · 2026-12-03 · [Source](https://github.com/nvdriver/nvdriver/issues/367) · Saved 2026-12-28

Reports a bandwidth gain without an end-to-end decode gain.

- Markdown · `855fd88863aaead8c85bd8a0fa4f6d210af1ec306be7945dbe3d51e2780d7bc5`

### nvdriver #399 · CMP 100-210 (10de:1df4, 12 GB, 3 HBM2 stacks): HBM2 unlock fails silently (survey needs all 16 FBPAs, FBPA 0-3 fused off), PLL then does not lock at NDIV 82; plus 0x1df4 ID and a 12 vs 16 GB question

olobarius and participants · 2026-12-03 · [Source](https://github.com/nvdriver/nvdriver/issues/399) · Saved 2026-12-28

Describes the missing FBPA group on a three-stack GV100.

- Markdown · `1f097e0afd7a96ce46679f2074fdcb0065b85a7b019c106dcc5185df7e30b7b5`

### nvdriver #500 · [Silicon report] GV100 on master a52af77 — PCIe V100 16GB and SXM2 V100 32GB on a PCIe adapter: CUDA works, +26% HBM2 at NDIV 82 with 0 errors; adapter card still needs nvlink=0

Scottcjn and participants · 2026-12-04 · [Source](https://github.com/nvdriver/nvdriver/issues/500) · Saved 2026-12-28

Compares reads and copies on a mixed PCIe and SXM2 host.

- Markdown · `f9081233073b372fda2f539dd0282b06502a39603350106ec38a85535a306dfc`

### nvdriver #573 · GV100: 1107 MHz HBM2 with working nvidia-smi -pl on four Tesla V100-SXM2 GPUs

G-R-U-G-E-R and participants · 2026-12-05 · [Source](https://github.com/nvdriver/nvdriver/issues/573) · Saved 2026-12-28

Reports four SXM2 tests with a functioning power limit.

- Markdown · `8852b998f7c23aa3916872538dd9d9e2c838d0ad1645ccc4d0b1d1a85e440271`

### nvdriver #1538 · gv100/hbm: under sustained load, ECC backoff never fires after #1503 — 3 uncorrectable ECC errors at v100_hbm_ndiv=82 with no Xid, no step-down, no retirement

zzzztj · 2026-12-14 · [Source](https://github.com/nvdriver/nvdriver/issues/1538) · Saved 2026-12-28

Counts errors missed by the idle-only backoff during inference.

- Markdown · `ed5430491aa536fd707a3664dc7bc72dc4de9569f423b957c88838141958e027`

### nvdriver #1683 · gv100: repeated framebuffer DBEs (Xid 48) on one GPU of an 8×V100-SXM2-32GB under sustained inference — no backoff, no retirement, at stock HBM clock (`hbm_ndiv=65`); same card clean under stock 580.196.11

gordan-bobic and participants · 2026-12-15 · [Source](https://github.com/nvdriver/nvdriver/issues/1683) · Saved 2026-12-28

Shows double-bit errors at the nominal frequency with one driver.

- Markdown · `2b5c9adba4c4d0f87226510749f57f0e1b5d5359e33a5690b36c263a59399e81`

### nvdriver #1926 · gv100: Xid 8 (FIFO idle timeout) + Xid 31 (MMU fault) channel busts plus one Xid 48 (DBE) on two GPUs of an 8×V100-SXM2-32GB under sustained inference at stock HBM clock (`hbm_ndiv=65`); clean under stock 580.196.11

gordan-bobic and participants · 2026-12-18 · [Source](https://github.com/nvdriver/nvdriver/issues/1926) · Saved 2026-12-28

Reports an eight-card stock-clock control with a second driver.

- Markdown · `38c3320faa43373bfe58c95eb8d88b657580053bea44f75f68dd01a04691265c`

### nvdriver #2259 · Field report: V100 PG503-216 (10de:1df2) — ~80% reported GPU utilization and slower 1M prefill/decode at 1290/1425 MHz vs stock; 1530 MHz Xid 48

mondecao and participants · 2026-12-22 · [Source](https://github.com/nvdriver/nvdriver/issues/2259) · Saved 2026-12-28

Shows a PG503 failure while varying core frequency.

- Markdown · `5a444feec5e22a21ed8bbf42114d4169951440ae44860df5a97059134241d7df`

### nvdriver #3095 · GV100 / SD-189: native PMGR policy startup and HBM trials on four Tesla V100-SXM2 boards

G-R-U-G-E-R and participants · 2026-12-26 · [Source](https://github.com/nvdriver/nvdriver/issues/3095) · Saved 2026-12-28

Contrasts short calibration with longer SDXL runs.

- Markdown · `e82670a2983169cd1ef0ef454ac157233b07ff115e099f2693f1981eba01c2e7`

### nvdriver #1503 · opening report · gv100/hbm: defer live HBM2 PLL reclocking and coalesce ECC backoffs until GPU is idle

morebrackets · 2026-12-13 · [Source](https://github.com/nvdriver/nvdriver/pull/1503) · Saved 2026-12-28

The change description explains the hazard of live transitions.

- Markdown · `6a8806ad4bc9ae7cc745859b0e2cead87497207d1128b5b4d82e1c11a63532f5`

### nvdriver #2086 · opening report · gv100: fix HBM active-quiesce (PFIFO mask, FB idle bit), keep ECC backoff on live ndiv write, raise 1425 MHz rail

riony · 2026-12-20 · [Source](https://github.com/nvdriver/nvdriver/pull/2086) · Saved 2026-12-28

The experiment reports corrected and uncorrectable counts by partition.

- Markdown · `dbd478b267bd3ae60211aecde858c9293001dded1f5cd477ab97c61f287beb21`

### FBR #4 · Feature request: core voltage cap/offset from userspace (same safety design as the HBM unlock)

SabaTech-dev · 2026-12-22 · [Source](https://github.com/FBR-ROM/FBR-RAM-Downloader/issues/4) · Saved 2026-12-28

Gives a two-card V100 usage report.

- Markdown · `f361e025406fec95c30eb3a2370d10954a53d92c2ffdf609234e88f7ac8580f9`

### FBR #3 · GP100 (Tesla P100) support for v100-unlock + stability data from our P100-PCIE sample

gloom1984 · 2026-12-07 · [Source](https://github.com/FBR-ROM/FBR-RAM-Downloader/issues/3) · Saved 2026-12-28

Reports a P100 failure after an exact pattern test.

- Markdown · `f33aa9a35cae8b2ef935a734d9c8b47df1bed6ec3ae760514ca3d276c2dfdb7f`

### FBR #2 · Add --nvdiv option to allow selecting any valid clock speed.

AbirFaisal and participants · 2026-11-28 · [Source](https://github.com/FBR-ROM/FBR-RAM-Downloader/pull/2) · Saved 2026-12-28

Discusses intermediate PLL steps.

- Markdown · `30c0e460947ab9b6849d8f280cb4f21ae1dee0859498487f3730dff0d9b3779a`

### FBR #1 · Make the download real: live V100 memory overclock

dnv03 and participants · 2026-11-24 · [Source](https://github.com/FBR-ROM/FBR-RAM-Downloader/pull/1) · Saved 2026-12-28

Documents the introduction of live GV100 reclocking.

- Markdown · `01ac231f4cf102067aa812e801f1f7d4a4b75359fa49b09d16471668f7cdc79e`

### Tesla V100 SW Thermal Slowdown active

sushantc and Robert Crovella · 2020-12-02 to 2020-12-10 · [Source](https://forums.developer.nvidia.com/t/tesla-v100-sw-thermal-slowdown-active/160924) · Saved 2026-12-28

Shows the PCIe thermal limits beside actual slowdown flags.

- Markdown · `28b1c04c8c73559fc065a8729887e011584bca0fff0b83001ae891cab11a1cd4`

## PLI records

### V100 memory clock · README

PLI Labs · 2026-12-24 · ba08523 · [Source](https://github.com/ProprietaryLegal/v100-memory-clock/blob/ba08523f582f43b8016cd862b564f48150a78b6b/README.md) · Saved 2026-12-28

Published operator procedure and its hardware test status.

- Markdown · `fe99cb0f0348ce54464af5ac42c52f535af65b29e8e7a9ce2c5bd34ffec46d00`

### V100 memory clock · RESULTS

PLI Labs · 2026-12-24 · ba08523 · [Source](https://github.com/ProprietaryLegal/v100-memory-clock/blob/ba08523f582f43b8016cd862b564f48150a78b6b/RESULTS.md) · Saved 2026-12-28

Paired timing trials, failure sequence and the total-counter trap.

- Markdown · `efd7198d2bb778f629aa10ed87e06fe98bc789070b0c30722d55ca6c610b144b`

### V100 memory clock · AUDIT

PLI Labs · 2026-12-24 · ba08523 · [Source](https://github.com/ProprietaryLegal/v100-memory-clock/blob/ba08523f582f43b8016cd862b564f48150a78b6b/AUDIT.md) · Saved 2026-12-28

What the agent writes and when a rollback can leave the raised value.

- Markdown · `bc5eb41b1694e5f2eb00abb56b32b34006e44f46f3a7740d4d04b139eb8f845e`

### GV100 clock agent · source extracts, licence and notice

FBR ROM · 2026-11-30 · 3cf45c25de · [Source](https://github.com/ProprietaryLegal/v100-memory-clock/tree/ba08523f582f43b8016cd862b564f48150a78b6b/agent) · Saved 2026-12-28

Defines SKU defaults, coefficient fields, polling, rollback and the counter meter.

- Markdown · `8f7ed1177e4042ef691248a8719097242f72f250ba2a4f25a4b3b477b8235fb7`

### Paired trials on one V100

PLI Labs · 2026-12-19 · measurement record · Saved 2026-12-28

Medians include temperature, board draw and core speed.

- Markdown · `11565d2d4bb249333cea166039bf334acafa42869e58f44c1ae7f7b411aa7f48`

### Eight-card load after the airflow change

PLI Labs · 2026-12-23 · measurement record · Saved 2026-12-28

Gives all eight peak temperatures under the same load.

- Markdown · `70ab53f24ee0d7f563376bfd32d54f6a03c6b2ea5ce05f23cb4e79c5a39ad5ef`

### Error record

PLI Labs · 2026-12-24 · measurement record · Saved 2026-12-28

Locates three faults in one subpartition and times the last one to the second.

- Markdown · `a6345cd31f23cbd009fff8533d17df28e7a1cc7a4c675963e89df82c30afacde`

### Twelve-card DeepSeek comparisons

PLI Labs · 2026-11-17 and 2026-12-19, 5e3ba1f · measurement record · Saved 2026-12-28

Shows the power comparison and the mixed-clock trial that also changed the power limit.

- Markdown · `8fce2840df6a8206141d0554b34aaafbecb25ee004a33b7a66520c2a815a2bdc`

### Trial power limits

PLI Labs · 2026-12-28, 5e3ba1f · measurement record · Saved 2026-12-28

Records the power limits and memory clocks after the third failure.

- Markdown · `83d0785485d326b2adea695096a4bc990f19aef3714be4634d9e1743ce44da81`

### Board map at the clock trial

PLI Labs · 2026-12-19 · measurement record · Saved 2026-12-28

Identifies three groups of four at the December trial.

- Markdown · `4c8dcd7e9c9f7a2fe8bbea441ec99846954f9181d2129f90e7bb93b9afb8061e`

### December 27 board samples and DeepSeek results

PLI Labs · 2026-12-27, 5e3ba1f · measurement record · Saved 2026-12-28

Records 2,706 samples per card, with memory and SM clocks, power and temperatures.

- Markdown · `f65bf37c787fa68c17dd9bd669c096af18628019f7f9b32ec1f20708051cfbdc`

### Reported kernel events from December 19

PLI Labs · 2026-12-24 · measurement record · Saved 2026-12-28

Records Xid 171 alongside 48 and the required recovery action.

- Markdown · `7a8dd0885a1391619502f87f06c829f38ea5190fa8976144fcf0dee9ff38168f`

### V100 hardware notes · power and heat

ProprietaryLegal · 2026-12-28 · 24eae5c91b · [Source](https://github.com/ProprietaryLegal/volta-v100-research/blob/24eae5c91b71107efa744557858d3bc928c4a9bb/hardware.md) · Saved 2026-12-28

Provides the earlier short account to check against the per-card record.

- Markdown · `24beddf4ed5e60412341fff2ee6dc829cb1357c5d5c9abfbeaabf0eb841b62b1`

### V100-skinny · kernel benchmarks and hardware

dnv2003 · 2026-08-20 · 5b589c0dc8 · [Source](https://github.com/dnv2003/v100-skinny/blob/5b589c0dc81223e0ba65bcb3e755874723f8b515/README.md) · Saved 2026-12-28

Measures a read ceiling and effective projection speed in one harness.

- Markdown · `ce3628d1261f46da41ed5e99aea5cbf6c532500bae51fa65b4287da22ffc2a02`

### Memory test · timing and host comparisons

PLI Labs · 2026-12-24 · ba08523 · [Source](https://github.com/ProprietaryLegal/v100-memory-clock/tree/ba08523f582f43b8016cd862b564f48150a78b6b/clock) · Saved 2026-12-28

Defines soak limits, steady temperatures and host-side patterns.

- Markdown · `5da636a6a8f1ba134819ebb6a3834398e20520edb9eee669ec0ad56dc52c46df`

## Sources without a complete copy

**High Bandwidth Memory DRAM** · JEDEC · JESD235D, 2021 · [Address](https://www.jedec.org/standards-documents/docs/jesd235a) · Checked 2026-12-28 · No local file or SHA-256. Full text requires access. The archived B synopsis and D preview above give the channel and refresh rules.

**HBM2 standard mirror** · StudyLib · JESD235C, 2020 · [Address](https://studylib.net/doc/28046328/hbm2) · Checked 2026-12-28 · No local file or SHA-256. The mirror returned HTTP 403. Use the later D preview for the sections it covers.

**NVML reference** · NVIDIA · R580 · [Address](https://docs.nvidia.com/deploy/archive/R580/pdf/NVML_API_Reference_Guide.pdf) · Checked 2026-12-28 · No local file or SHA-256. This archive address returned HTTP 404. The R550 and R620 device command pages bracket the installed driver.

**Temperature estimation** · Hanyang University · 2023 · [Address](https://repository.hanyang.ac.kr/bitstream/20.500.11754/183601/1/98532_%EB%B0%B1%EC%83%81%ED%98%84.pdf) · Checked 2026-12-28 · No local file or SHA-256. The repository hostname did not resolve. The complete publisher PDF is saved above.

**Samsung 4 GB HBM2** · Samsung Electronics · 2016 · [Address](https://news.samsung.com/global/samsung-electronics-begins-mass-production-of-industrys-first-4-gigabyte-dram-package-based-on-second-generation-high-bandwidth-memory-hbm2-interface) · Checked 2026-12-28 · No local file or SHA-256. The live request stalled and the archive returned HTTP 404. The archived 8 GB announcement above includes first-generation speeds.

**V100 PCIe HBM2 trial** · r/v100 · post 1y7qhl8 · [Address](https://www.reddit.com/r/v100/comments/1y7qhl8/v100_pcie_hbm2_can_be_overclocked_mine_passed_a/) · Checked 2026-12-28 · No local file or SHA-256. The HTML returned a challenge, alternate and JSON addresses returned 403 and the archive lookup returned 503. The Windows stability report above gives the operator data.

**P100 Qwen4 overclock** · r/Qwen_AI · post 1ytncvg · [Address](https://www.reddit.com/r/Qwen_AI/comments/1ytncvg/i_overclocked_a_tesla_p100_for_qwen435b_it_went/) · Checked 2026-12-28 · No local file or SHA-256. The page returned a challenge and JSON returned 403. See the independent GP100 reports above.

**Quadro GV100 HBM clock trial** · nvdriver contributors · online notes · [Address](https://raw.githubusercontent.com/nvdriver/nvdriver/master/docs/v100-notes.md) · Checked 2026-12-28 · No local file or SHA-256. No separate Quadro trial with measured before and after clocks located. Family support alone gives no result.
