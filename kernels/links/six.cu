// SPDX-License-Identifier: Apache-2.0
// The end of a half of a DeepSeek layer for a round of up to six rows, and the start of the next one (common/settle.cuh). PLI Labs' twelve-card
// build e1bc3acc3a2a355b: v41late6/settle.cu. The same sums in the same order. Changed, beside the cut: fewer rows than six; gains and transport
// of a row together, the norm as the pack has it; a wait that ends says so in this card's box as our other links do.
#include "six.cuh"

namespace {
honeypot::Kernels brought(settle::settle<Round>);
}  // namespace

int32_t links_six_settle(const links_six_settle_t* d, void* queue) {
  if (!d->routes != !d->weights) return refuse(__func__, "routes need their weights");
  return settle::run<Round>(__func__, taken<Take>(d), queue);
}

int32_t links_six_settle_tap(const links_six_settle_tap_t* d, void* queue) {
  if (!d->routes != !d->weights) return refuse(__func__, "routes need their weights");
  Take a = taken<Take>(d);
  a.tap = static_cast<half*>(d->tap);
  return settle::run<Round>(__func__, a, queue);
}
