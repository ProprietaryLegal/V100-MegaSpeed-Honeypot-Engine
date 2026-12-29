// SPDX-License-Identifier: Apache-2.0
#define NANO_ROWS 32
#define WALK_ROOM 47104
#include "nano_walk.cuh"

int32_t honeypot::nano::walk_many(const walk::Walk& work, void* queue) { return launch_together("round_nano", kernel, dim3(walk::Blocks), walk::BlockThreads, work, queue); }
