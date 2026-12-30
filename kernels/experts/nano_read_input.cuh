// SPDX-License-Identifier: Apache-2.0
// PLI Labs. Full 128 by 128 blocks only. Each warp owns 32
// rows by 128 columns, four groups of each in flight at a time.
#pragma once
#include "../common/lines.cuh"
#include "../include/experts_doors.h"
#include <type_traits>

namespace honeypot::nano_router {

// One step spans 32 halves. Exchange the two halves of a 16-byte load
// every 16 rows to spread the warp's 8-byte reads across the banks.
__device__ __forceinline__ int fragment(int r) {
  return r * 8 + ((r & 2) ^ ((r >> 1) & 4) ^ ((r >> 4) & 1));
}

__global__ __launch_bounds__(128, 2) void full_input(experts_nano_read_linear_t d) {
  constexpr int pitch = 3072 / 8, steps = 3072 / 32, bank = 1024;
  __shared__ uint4 room[2 * bank];
  const int t = threadIdx.x, line = t / 4, slot = t % 4;
  const int first = 128 * blockIdx.y, start = 128 * blockIdx.x, y = t / 32 * 32;
  const Seat seat(t % 32);
  const uint4* source[8];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    int r = line + 32 * i;
    const int c = start + lines::column_of(r);
    source[i] = static_cast<const uint4*>(d.input) + (first + r) * pitch + slot;
    source[i + 4] = static_cast<const uint4*>(d.matrix) + c * pitch + slot;
  }
  uint4 next[8];
  const int at = lines::spot(line, slot);
  const auto fetch = [&](int i, int step) {
    next[i] = i < 4 ? source[i][4 * step] : __ldg(source[i] + 4 * step);
  };
  const auto stage = [&](int i, int side) {
    uint4 v = next[i];
    room[side * bank + i * 128 + at] = line & 16 ? make_uint4(v.z, v.w, v.x, v.y) : v;
  };
#pragma unroll
  for (int i = 0; i < 8; ++i) fetch(i, 0);
#pragma unroll
  for (int i = 0; i < 8; ++i) stage(i, 0);
#pragma unroll
  for (int i = 0; i < 8; ++i) fetch(i, 1);

  honeypot::Tile sums[4][4]{};
  const int left = fragment(y + seat.line), right = bank + fragment(seat.group * 8 + seat.line);
  // Only the final two steps run out of work to fetch. Compile them
  // separately so the main loop issues all eight reads unconditionally.
  const auto pair = [&](auto end) {
    constexpr bool last = decltype(end)::value;
#pragma unroll
    for (int side = 0; side < 2; ++side) {
      const auto* words = reinterpret_cast<const uint2*>(room + side * bank);
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        // Trade one vector for its successor at each eighth of a step.
        if (!last || side == 0) stage(k, side ^ 1);
        if (!last) fetch(k, side + 2);
        uint2 a[4], b[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          a[i] = words[(left ^ k ^ ((i & 1) << 2) ^ (i >> 1)) + i * 64];
          b[i] = words[(right ^ k) + i * 256];
        }
#pragma unroll
        for (int i = 0; i < 16; ++i)
          sums[i % 4][i / 4].add_row_column(a[i % 4], b[i / 4]);
      }
      __syncthreads();
    }
    if constexpr (!last) {
#pragma unroll
      for (int i = 0; i < 8; ++i) source[i] += 8;
    }
  };
  __syncthreads();
#pragma unroll 1
  for (int step = 2; step < steps; step += 2) pair(std::false_type{});
  pair(std::true_type{});
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int row = first + y + i * 8 + seat.row;
#pragma unroll
    for (int j = 0; j < 4; j += 2) {
      const int c = start + 32 * j + lines::column_of(seat);
      auto* dst = static_cast<uint4*>(d.output) + (row * d.columns + c) / 8;
      dst[0] = lines::close(lines::upper(sums[i][j], sums[i][j + 1]));
      dst[d.columns / 4] = lines::close(lines::lower(sums[i][j], sums[i][j + 1]));
    }
  }
}
}  // namespace honeypot::nano_router
