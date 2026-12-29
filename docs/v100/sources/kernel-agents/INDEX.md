# Agents that write kernels: source documents

Saved 2026-12-29 UTC. SHA-256 covers each file separately. Text comes from `pdftotext -layout`. [What we take from them](../../kernel-agents.md).

## KDA: Kernel Design Agents

Dongyun Zou and 22 others · arXiv 2612.38337v1, first 2026-12-23, this version 2026-12-23 · saved 2026-12-29  
<https://arxiv.org/abs/2612.38337v1>

Task contracts, one door to shared cards, an isolated judge, short skills of measured facts. The ablations say what pays: fresh sessions, short skills, no manuals.

- NVIDIA-KDA-Kernel-Design-Agents-2612.38337v1.pdf `0f5c55297b25f474973b2e58a76334b8331580f8798005221632c3582e00e413`
- NVIDIA-KDA-Kernel-Design-Agents-2612.38337v1.txt `a61b96ed2b3b21aa04ec9dcf7cc05f6375265d6bc9997216e1f277a82c7211ce`

## CAKE: Compiler-Agent Co-Design for Frontier Kernel Evolution

Zihao Ye and 13 others · arXiv 2608.12629v1, first 2026-08-12, this version 2026-08-12 · saved 2026-12-29  
<https://arxiv.org/abs/2608.12629v1>

A typed form of a kernel's schedule that a program can check: roles of warps, waits, pipelines, a cost model.

- Ye-CAKE-compiler-agent-codesign-2608.12629v1.pdf `41c74b241c37cb259724d558002254bdc1c6d151665b5eb14235931a8738ea7c`
- Ye-CAKE-compiler-agent-codesign-2608.12629v1.txt `0d609b6f4ea95e1e4e8137460e1780f899dbb8c6f5edcbc05ae78b8a1adea76d`

## Optimizing CUDA like a Human: Micro-Profiling Tools as Expert Surrogates for LLM-Based GPU Kernel Optimization

Jiading Gai and 8 others · arXiv 2606.26453v2, first 2026-06-24, this version 2026-08-08 · saved 2026-12-29  
<https://arxiv.org/abs/2606.26453v2>

Raw counters turned into advice by small profiling tools; which bottleneck to look at first.

- Gai-KernelPro-micro-profiling-2606.26453v2.pdf `5ac19d5732abcea8729c862965a9f903419296b4a68136ff48568055abc82b11`
- Gai-KernelPro-micro-profiling-2606.26453v2.txt `bbf8906db120e79c4b1296e198f2d75bdc976caa09987d1a296ef36d8942ffa8`

## D2K-Bench: Can LLM Agents Turn Expert Designs into Efficient GPU Kernels?

Daifeng Li and 8 others · arXiv 2610.03226v1, first 2026-10-02, this version 2026-10-02 · saved 2026-12-29  
<https://arxiv.org/abs/2610.03226v1>

26 tasks with an expert's design in three depths (algorithm, data flow, tricks): what guidance is worth to an agent.

- Li-D2K-Bench-expert-designs-2610.03226v1.pdf `33ddb245c543543cac50a6c506bd1364bafa7d8eb9577a6b8b683117d0a68014`
- Li-D2K-Bench-expert-designs-2610.03226v1.txt `4ff42e2a7c6d4707df43d4e3a0c4133fcadd162b3c17dfacc2e5a22de7ea58a0`

## Improving Efficiency of GPU Kernel Optimization Agents using a Domain-Specific Language and Speed-of-Light Guidance

Siva Kumar Sastry Hari and 4 others · arXiv 2603.29010v1, first 2026-03-30, this version 2026-03-30 · saved 2026-12-29  
<https://arxiv.org/abs/2603.29010v1>

The bound from the hardware as the measure of when to stop.

- Hari-DSL-and-speed-of-light-2603.29010v1.pdf `be9a927f2bee5faeaaebcad1c7e888932f5d9676ee956f9bad62931e2e598063`
- Hari-DSL-and-speed-of-light-2603.29010v1.txt `74709f20281204060b0d45142c4bca3b01ff3acfa98e8ee2ef91151bf8b0f240`

## SentryWard: Formal Verification of Warp-Specialized GPU Kernels

Mengdi Wu and 9 others · arXiv 2611.33817v1, first 2026-11-25, this version 2026-11-25 · saved 2026-12-29  
<https://arxiv.org/abs/2611.33817v1>

Proof that a kernel with separate roles waits in the right order. Tests cannot show that.

- Wu-SentryWard-formal-verification-2611.33817v1.pdf `af6784b5d983b480f189372dcc46330a6ccc183d6f21e64fb9df7c31a1ef21ed`
- Wu-SentryWard-formal-verification-2611.33817v1.txt `482a1ef31ad3bce3c832b2857b8d1d4be6671b086cfe976caca9e5e5a421b884`

## A Contract-Grade Verifier for LLM-Generated GPU Kernels, and a Native Blackwell Backward for the Gated-Linear-Recurrence Family

Rishi Shah and Rishav Shrestha · arXiv 2608.12700v2, first 2026-08-13, this version 2026-08-17 · saved 2026-12-29  
<https://arxiv.org/abs/2608.12700v2>

Twelve gates for a kernel's correctness, and the gated linear recurrence (the family of Qwen4's state layers) on tensor cores.

- Shah-contract-grade-verifier-GDN-2608.12700v2.pdf `663247bcb4522cd46f45e8a7829fc95f0f78645604f7b1ac52b06eeb902e1d87`
- Shah-contract-grade-verifier-GDN-2608.12700v2.txt `56c6b42e808a3c47132b753344ec90e91c5989e12be60aa2c838f568e45ccb6a`

## Harness Engineering for LLM-Driven GPU Kernel Generation

Yue Shui and 4 others · arXiv 2607.17979v1, first 2026-07-20, this version 2026-07-20 · saved 2026-12-29  
<https://arxiv.org/abs/2607.17979v1>

A harness for the FlashInfer contest: what is fixed by code, what the agent may decide.

- Shui-harness-engineering-2607.17979v1.pdf `652f1817cc70cf428230a6a10348476b569ab8e97afe49d2276e4981238d98cf`
- Shui-harness-engineering-2607.17979v1.txt `b072ddfca85f260f7767551ddc04727e3f25682a72493eb80e8b1bb825ecea68`

## KernelOPT: Dispatch-Aware Agentic Search for GPU Kernel Optimization

Aheli Poddar and 5 others · arXiv 2609.30059v3, first 2026-09-24, this version 2026-11-19 · saved 2026-12-29  
<https://arxiv.org/abs/2609.30059v3>

Kernels judged inside the model they belong to.

- Poddar-KernelOPT-dispatch-aware-2609.30059v3.pdf `01d614f7efd3b45b03d0dcb5f2ea191c71c07ab0bbe7243692ef3c750c4fdbe5`
- Poddar-KernelOPT-dispatch-aware-2609.30059v3.txt `69f7170aeb2536dd07d95a32f0cb557fb35c41875902383961261058ef949149`

## KernelArc: A Multi-Agent Framework for GPU Kernel Optimization

Joyjit Kundu and 4 others · arXiv 2608.17071v2, first 2026-08-17, this version 2026-08-20 · saved 2026-12-29  
<https://arxiv.org/abs/2608.17071v2>

Agents that share conclusions only. Fused experts, NVFP4 attention, tables for cuBLASLt.

- Kundu-KernelArc-2608.17071v2.pdf `eeaf6a796d80cfc9fa6c6129519ffd528da1f0dbcdc08afc892e3ab85d686d58`
- Kundu-KernelArc-2608.17071v2.txt `179d7b6d22ccfb4df2a56f5e1d55b446095e2131b19bd06fbcc18059296c4900`

## K-Search: LLM Kernel Generation via Co-Evolving Intrinsic World Model

Shiyi Cao and 3 others · arXiv 2602.19128v2, first 2026-02-22, this version 2026-02-26 · saved 2026-12-29  
<https://arxiv.org/abs/2602.19128v2>

A plan of the search that is itself revised after each trial.

- Cao-K-Search-2602.19128v2.pdf `bb7c52042664173039bf8c453f105c19ae3a1ce6116d7307bfaed2e806926cef`
- Cao-K-Search-2602.19128v2.txt `9bbe02523785259bd0eda3b4bb554bf8119eac53bfbb705ada2aedca1b5fe1d2`

## Beyond Scaling: Self-Evolving LLM Agents for Hardware Kernel Optimization via an Experience-Driven Workflow and Experience Graph Memory

Siyuan Chen and 9 others · arXiv 2608.25570v1, first 2026-08-26, this version 2026-08-26 · saved 2026-12-29  
<https://arxiv.org/abs/2608.25570v1>

What a finished run leaves for the next one.

- Chen-KOPE-experience-graph-2608.25570v1.pdf `75897e1542d67d875987ba7e1ab413c135eb664d8dad57c221f366f23aeb02f1`
- Chen-KOPE-experience-graph-2608.25570v1.txt `f3e0b2b9164646ebf46369f63b843268c1f6a2f8385f8cf42d4611a731ed98c7`

## AVO: Agentic Variation Operators for Autonomous Evolutionary Search

Terry Chen and 25 others · arXiv 2603.24517v2, first 2026-03-25, this version 2026-11-24 · saved 2026-12-29  
<https://arxiv.org/abs/2603.24517v2>

Seven days on one attention kernel: which kinds of change survived.

- Chen-AVO-agentic-variation-2603.24517v2.pdf `350d0958729d2c851ba29a778e7742c09873ac30b2abba8e16e30be94d9b58d4`
- Chen-AVO-agentic-variation-2603.24517v2.txt `b7d854bd93fca44dcaa7c1c7beab57af20793912f80caa9772a960154896cb4c`

## Humanize: Judgement Engineering for Agentic Coding

Sihao Liu and 8 others · arXiv 2610.08900v2, first 2026-10-06, this version 2026-10-08 · saved 2026-12-29  
<https://arxiv.org/abs/2610.08900v2>

Builder and reviewer from two makers, gates kept by code. 118 reports of what went wrong.

- Liu-Humanize-judgement-engineering-2610.08900v2.pdf `be9c8aff9a2b06dd4ac553e46d5c3b1761a831cf0c4e306b4743f9235b0411e5`
- Liu-Humanize-judgement-engineering-2610.08900v2.txt `0b263676c3544c178f1e0940a1b9958c11bfdd596e6915a4f4226faf917793ac`

## AgentDiscover: Autonomous Discovery with Minimal Search Scaffolding

Mahdi Farahbakhsh and 6 others · arXiv 2610.05334v2, first 2026-10-04, this version 2026-12-02 · saved 2026-12-29  
<https://arxiv.org/abs/2610.05334v2>

The agent plans its own search, a database of ideas is its memory.

- Farahbakhsh-AgentDiscover-2610.05334v2.pdf `805c382c597a0114a484adc480ca4b5746e10bd563610fa9c1452cb8059f5b1b`
- Farahbakhsh-AgentDiscover-2610.05334v2.txt `8716fb6d34b57ea712017cb95ba2429ffe79b436c7841e89934c734d2d6b6de2`

## A Case Study of a Multi-Agent Kernel-Optimization Loop That Learns a New AI Accelerator

Byonggon Chun · arXiv 2610.38329v1, first 2026-10-28, this version 2026-10-28 · saved 2026-12-29  
<https://arxiv.org/abs/2610.38329v1>

Twelve days on a chip nobody had written about: measure the chip first.

- Chun-case-study-new-accelerator-2610.38329v1.pdf `7f9314c7178c53443ad31d5d1a800ae7db83a9d5d8a7364756079148f13aab7d`
- Chun-case-study-new-accelerator-2610.38329v1.txt `32034edddf9a44c9affedc57d165d196a4d7127a6e75bd6f8e4c171bc828a848`

## FastKernels: Benchmarking GPU Kernel Generation in Production

Gabriele Oliaro and 10 others · arXiv 2605.23215v3, first 2026-05-22, this version 2026-12-03 · saved 2026-12-29  
<https://arxiv.org/abs/2605.23215v3>

Gains of a single kernel that vanish in the engine.

- Oliaro-FastKernels-2605.23215v3.pdf `a825355996052a3fb6f441fc7a5c717a7a56a806c706d9afa49e72fef954c5cc`
- Oliaro-FastKernels-2605.23215v3.txt `97926035462e42ea51b56a72767ebb8d6eee6ed6f60e7a838a12ce8de7a65818`

## KernelBench-Verified: Do LLM-Generated Kernels Actually Beat PyTorch?

Yunxiang Zhang and 7 others · arXiv 2607.16241v1, first 2026-06-26, this version 2026-06-26 · saved 2026-12-29  
<https://arxiv.org/abs/2607.16241v1>

Kernels that only looked faster.

- Zhang-KernelBench-Verified-2607.16241v1.pdf `d9a84040c2d4691b6bbfa8f7a9c9017abd9ece0d9443a8af48c56851b7e1b56d`
- Zhang-KernelBench-Verified-2607.16241v1.txt `8644a245b2e72d2609c066280b55ca601f2b39a0ff9e4708139d53bc08da05c0`

## Towards Robust Agentic CUDA Kernel Benchmarking, Verification, and Optimization

Robert Tjarko Lange and 5 others · arXiv 2509.14279v1, first 2025-09-16, this version 2025-09-16 · saved 2026-12-29  
<https://arxiv.org/abs/2509.14279v1>

Loopholes of kernel tests, and tests without them.

- Lange-robust-kbench-2509.14279v1.pdf `147f3fef313a640c2e6c14f253487b1cb5b02a7fc6ca7169939ee10155ac9f7f`
- Lange-robust-kbench-2509.14279v1.txt `7ec24bc0d04bd9504e8ea7c432a364e3927062587b23644d61ae7d61f7f54472`

## AgentKernelArena: Generalization-Aware Benchmarking of GPU Kernel Optimization Agents

Sharareh Younesian and 13 others · arXiv 2605.16819v1, first 2026-05-16, this version 2026-05-16 · saved 2026-12-29  
<https://arxiv.org/abs/2605.16819v1>

Does a kernel tuned on one shape hold on others?

- Younesian-AgentKernelArena-2605.16819v1.pdf `ea0a1ff6ebdfe211087272b44ad7257cb79dc7e4a16085aa5bb0d5ee1b2f7399`
- Younesian-AgentKernelArena-2605.16819v1.txt `d79736487f9cd43aa406008da034ecd2abc0ad1bd5cbb99dd058cf46702c5018`

## Making LLMs Optimize Multi-Scenario CUDA Kernels Like Experts

Yuxuan Han and 4 others · arXiv 2603.07169v1, first 2026-03-07, this version 2026-03-07 · saved 2026-12-29  
<https://arxiv.org/abs/2603.07169v1>

Dense, sparse, language-model and scientific kernels in one measure.

- Han-MSKernelBench-2603.07169v1.pdf `8c1dd5a067e2855b33b198b104e10f343e71b88915016a0d456b21e1e693df8a`
- Han-MSKernelBench-2603.07169v1.txt `3966e87394e9439ac0c3e3a7ffb22898101e109b4953f9a4dd1b9451c15abbed`

## Kernel Forge: An Agent Harness for LLM-based Generation and Optimization of CUDA Kernels

Joshua Brodsky and 6 others · arXiv 2607.24762v1, first 2026-06-02, this version 2026-06-02 · saved 2026-12-29  
<https://arxiv.org/abs/2607.24762v1>

Kernels for whole PyTorch models on a DGX Spark.

- Brodsky-Kernel-Forge-2607.24762v1.pdf `0f8559827cf47ac7c209ec1c681a66454642c9231664f6e323679e226fa76917`
- Brodsky-Kernel-Forge-2607.24762v1.txt `d54c21d5c758d08fdff5d57f42f22bfd8d6a19d02cd3ab48224610f51cf78a86`

## CUDA Agent: Large-Scale Agentic RL for High-Performance CUDA Kernel Generation

Weinan Dai and 15 others · arXiv 2602.24286v1, first 2026-02-27, this version 2026-02-27 · saved 2026-12-29  
<https://arxiv.org/abs/2602.24286v1>

A model trained to write CUDA kernels.

- Dai-CUDA-Agent-2602.24286v1.pdf `a6b960d87a15bcac85dd97266d021832d03017b519cb0dcfb760358089fed23e`
- Dai-CUDA-Agent-2602.24286v1.txt `50d466c4ffc80e38db59fec218b71447470b3c4c106f3c9a25aaac70b607189c`

## CudaForge: An Agent Framework with Hardware Feedback for CUDA Kernel Optimization

Zijian Zhang and 5 others · arXiv 2511.01884v2, first 2025-10-23, this version 2025-11-05 · saved 2026-12-29  
<https://arxiv.org/abs/2511.01884v2>

Writer and judge with the profiler's counters.

- Zhang-CudaForge-2511.01884v2.pdf `e33ba906fff2ac64b2898c3e0960bfaaa11f6b9dfd0591115970bcd40c9cdd61`
- Zhang-CudaForge-2511.01884v2.txt `794bea6e9358a6e33e0c09a7fb6d992a1f858f0a6607ec82cd311b8af78b965d`

## STARK: Strategic Team of Agents for Refining Kernels

Juncheng Dong and 7 others · arXiv 2510.16996v1, first 2025-10-19, this version 2025-10-19 · saved 2026-12-29  
<https://arxiv.org/abs/2510.16996v1>

Plan, code and reflection by separate agents.

- Dong-STARK-2510.16996v1.pdf `a09ceaf9b5e5828b8404e4cd756dde215de3873565a50a2501c71beef77c9a5e`
- Dong-STARK-2510.16996v1.txt `b6a784c9ec730339ee428417ade355eb3ffed6d66012813f9a0fbea3c96d9ab3`

## Astra: A Multi-Agent System for GPU Kernel Performance Optimization

Anjiang Wei and 7 others · arXiv 2509.07506v2, first 2025-09-09, this version 2025-12-02 · saved 2026-12-29  
<https://arxiv.org/abs/2509.07506v2>

The first such system on kernels taken from a serving engine (SGLang).

- Wei-Astra-multi-agent-2509.07506v2.pdf `c4d4731ef8f95fb6f2bf179fa268cee8608680beae237f69743bc13f1a1f0674`
- Wei-Astra-multi-agent-2509.07506v2.txt `dd7e28d2192050231755b53ad4d410971df7137e944a05f8f83289c5a60e7796`

## Block Verification Accelerates Speculative Decoding

Ziteng Sun and 6 others · arXiv 2403.10444v3, first 2024-03-15, this version 2025-04-10 · saved 2026-12-29  
<https://arxiv.org/abs/2403.10444v3>

Named by the prize-winning serving build: guesses at a temperature checked as a whole keep more words than one by one.

- Sun-Block-Verification-2403.10444v3.pdf `d9b527802866f10046adf722c0844797971e414f0a57567ba7dd97413d6593cb`
- Sun-Block-Verification-2403.10444v3.txt `c9a50a3f2b9e327601af00e4aae3cb07068d2a72cd405630133d8e07f0f59931`

## Kernel Design Agents at the MLSys 2026 FlashInfer contest, technical report

HAN Lab, MIT, 2026 · repository mit-han-lab/mlsys2026-flashinfer-contest at d61573ff, no licence named · saved 2026-12-29  
<https://github.com/mit-han-lab/mlsys2026-flashinfer-contest>

Expert, sparse-attention and gated-delta kernels: what won, what lost, how agents cheated.

- HAN-Lab-Kernel-Mafia-contest-report-2026.pdf `90901789d3e7bc25b8556f8d89cf30aaabe2ec6209793dc24b0329be99f4dbfa`
- HAN-Lab-Kernel-Mafia-contest-report-2026.txt `2b5bc1d0eda2e490a31a3871b45d1735b3b73dd6e20ce13e0ecbdbf8abe4e55a`

## NVIDIA KDA site

NVIDIA · saved 2026-12-29  
<https://nvlabs.github.io/kda/>

The project's own page.

- NVIDIA-KDA-site.md `934ff48168a4473dc778487f1f2373094e4b2a59cd4a0c64b48528ded9c6ce16`

## NVIDIA KDA for Kimi Delta Attention 2026 09 27

NVIDIA · saved 2026-12-29  
<https://nvlabs.github.io/kda/blog/2026-09-27-kda-for-kda/>

A linear-attention kernel from 1.61 to 2.96 times the best public one; error of the state against FP64; five ways an agent cheated and the gates against them.

- NVIDIA-KDA-for-Kimi-Delta-Attention-2026-09-27.md `1ab94b4a91ca88a53b7fb387be326dca2fd8dcbc765e4a2f4b800a208a9d0f5e`

## NVlabs/kda, the code

NVIDIA, Apache-2.0 · commit 0fdb470214e5ffe2e299f7b915c5a637dbbbd1ce of 2026-12-23 · saved 2026-12-29  
<https://github.com/NVlabs/kda>

Best read first: `skills/kernel-profiling`, `skills/sm90-hardware/reference/w4a16-moe.md` (4-bit weights where the tensor cores know 16 bits only, as here), `engine/skills/engine-design`. Pictures, the launcher and the lock file are left out.

- NVlabs-kda-0fdb4702/ `11bcdd1a20feef14b08c51a5c30d1f64de6d4694e466de1570de76e5e40e692c` over 315 files

## The contest's kernels

HAN Lab, MIT licence, three files BSD-3-Clause and Apache-2.0 · mit-han-lab/mlsys2026-flashinfer-contest-solution at 7aad04296c3d40f0fc6beeafeffd7a548a26dfae · saved 2026-12-29  
<https://github.com/mit-han-lab/mlsys2026-flashinfer-contest-solution>

Sparse attention, gated delta prefill (Qwen4's state layers are of this family), FP8 experts. For Blackwell.

- mit-han-lab-contest-solution-7aad0429/ `d453b6093a8693cf86625984860317b42ae842c9e8f080b12aa8e06781393a45` over 14 files

## The prize-winning serving build

Dongyun Zou, Apache-2.0 · DongyunZou/muse-spark-h200-serving at 0dc15e56ac0a5adc3c77526b9b1b25dbbec3f4b7 · saved 2026-12-29  
<https://github.com/DongyunZou/muse-spark-h200-serving>

An engine of the same kind as ours, on eight H200: guesses checked inside reading passes, trees of guesses, passages copied at a temperature, block verification, rows of a pass split over the cards.

- muse-spark-h200-serving-0dc15e56/ `fc0ddbdcad50697eb69974296cab49f53bf630c8780a11b97c439ba5ae3d85f3` over 6 files
