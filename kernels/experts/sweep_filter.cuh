// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>

namespace sweep_filter {
// Pass the flags for the layer being filled. Before routing these
// are forecasts. After routing they name only real processor jobs.
__host__ __device__ inline bool fetch(const int* places, const unsigned* selected, int id) {
  return places && places[id] == -1 && !(selected && selected[id]);
}

// The keeper's history first, then the public fit order (also the
// cold start order). A resident sorts after every missing expert.
__host__ __device__ inline uint64_t heat(const int* places, const unsigned* history,
                                        const uint16_t* priority, int id) {
  if (!fetch(places, nullptr, id)) return ~uint64_t(0);
  return (uint64_t(history[id]) << 18) | ((383 - priority[id]) << 9) | id;
}

// ESTIMATE: 19 ms of attention and routing per 8,000 rows,
// or 114 ticks of 1/48 us per row. Use only board-wide inputs.
__host__ __device__ inline bool withhold(int rank, int absent, int rows,
                                         const uint64_t* estimate, uint64_t copy) {
  if (rank >= absent) return false;
  uint64_t through = uint64_t(rows) * 114;
  for (int i = 0; i <= rank; ++i) through += estimate[i];
  return through < copy * (absent - rank);
}
}  // namespace sweep_filter
