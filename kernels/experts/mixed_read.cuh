// SPDX-License-Identifier: Apache-2.0
namespace {
using MixedRead = experts_mixed_read_t;

honeypot::Kernels mixed_prompt(native_plan<32, MixedRead>, native_plan<40, MixedRead>,
                               native_strips<false, false, MixedRead>, native_strips<false, true, MixedRead>,
                               native_strips<true, false, MixedRead>, native_strips<true, true, MixedRead>);
}  // namespace

int32_t experts_mixed_read(const experts_mixed_read_t* a, void* queue) {
  return (a->rows < ChunkFrom ? run<false, MixedRead> : run<true, MixedRead>)(__func__, *a, queue);
}
