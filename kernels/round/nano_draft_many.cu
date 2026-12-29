// SPDX-License-Identifier: Apache-2.0
#define NANO_DRAFT 1
#define NANO_ROWS 32
#include "nano_walk.cuh"

int32_t honeypot::nano::draft_many(const walk::Walk& work, void* queue) { return launch_together("round_nano_draft", kernel, dim3(walk::Blocks), walk::BlockThreads, work, queue); }
