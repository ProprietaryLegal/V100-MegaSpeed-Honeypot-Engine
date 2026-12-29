// SPDX-License-Identifier: Apache-2.0
#define NANO_DRAFT 1
#include "nano_walk.cuh"

int32_t honeypot::nano::draft_few(const walk::Walk& work, void* queue) { return launch_together("round_nano_draft", kernel, dim3(walk::Blocks), walk::BlockThreads, work, queue); }

int32_t round_nano_draft(const round_nano_draft_t* d, void* queue) {
  using namespace honeypot;
  const walk::Walk work{static_cast<const walk::Step*>(d->list), static_cast<uint32_t*>(d->counts), d->steps};
  return d->rows > nano::FewRows ? nano::draft_many(work, queue) : nano::draft_few(work, queue);
}
