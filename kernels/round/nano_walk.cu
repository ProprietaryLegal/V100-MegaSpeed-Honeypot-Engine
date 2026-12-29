// SPDX-License-Identifier: Apache-2.0
#include "nano_walk.cuh"

int32_t honeypot::nano::walk_few(const walk::Walk& work, void* queue) { return launch_together("round_nano", kernel, dim3(walk::Blocks), walk::BlockThreads, work, queue); }

int32_t round_nano(const round_nano_t* d, void* queue) {
  using namespace honeypot;
  const walk::Walk work{static_cast<const walk::Step*>(d->list), static_cast<uint32_t*>(d->counts), d->steps};
  return d->rows > nano::FewRows ? nano::walk_many(work, queue) : nano::walk_few(work, queue);
}
