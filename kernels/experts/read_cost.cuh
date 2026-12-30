// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>

namespace read_cost {
constexpr int Experts = 384;

// In 48ths of a microsecond, all three interpolation intervals are exact.
#ifdef __CUDACC__
__host__ __device__
#endif
constexpr uint64_t price(const unsigned* us, int n) {
  if (n <= 0 || n > 64) return 0;
  const int i = n <= 4 ? 0 : n <= 16 ? 1 : 2;
  const int first = 1 << (2 * i);
  const int right = (n - first) * (16 / first);
  return uint64_t(48 - right) * us[i] + uint64_t(right) * us[i + 1];
}

// Test one boundary per thread. In order of (visits, id), advancing
// past this expert lowers max(link, processor) exactly when the NEW
// processor total is below the OLD link total. Equality keeps it on
// the link. Ineligible experts still contribute to the link total.
#ifdef __CUDACC__
__host__ __device__
#endif
inline bool send(int id, const int* visits, const uint64_t* cost, unsigned link) {
  if (!cost[id]) return false;
  uint64_t through = 0;
  int left = 0;
  for (int other = 0; other < Experts; ++other) {
    const int n = visits[other];
    if (!n) continue;
    const bool before = n < visits[id] || (n == visits[id] && other < id);
    left += !before;
    if (before || other == id) through += cost[other];
  }
  return through < uint64_t(left * 48) * link;
}
}  // namespace read_cost
