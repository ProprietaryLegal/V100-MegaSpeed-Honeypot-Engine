// SPDX-License-Identifier: Apache-2.0
// PLI Labs. Short prompts put only a few slots at each expert. One warp takes eight of
// them by one panel. The panel's packed order feeds the tensor cores straight from registers.
// Part of qwen_rows.cu: the same door, the same bits.
#pragma once

namespace honeypot::experts::prompt::few {
constexpr int Slots = 8, Threads = 128;

__device__ __forceinline__ void add(Tile& sum, uint4 x, uint4 w) {
  sum.add_row_column(make_uint2(x.x, x.y), make_uint2(w.x, w.y));
  sum.add_row_column(make_uint2(x.z, x.w), make_uint2(w.z, w.w));
}

template <bool Inward, int Middle>
__global__ __launch_bounds__(Threads) void project(WorkOf<Middle> a) {
  const int t = threadIdx.x, lane = t % 32, block = blockIdx.y;
  const int* offsets = static_cast<const int*>(a.offsets);
  // A short pass may have fewer slots than there are experts. A group's first
  // block is its index plus the number of complete eights before its first slot.
  const auto starts = [&](int i) { return i < a.rows * 8 && i + offsets[i] / Slots <= block; };
  const int low = __syncthreads_count(starts(t));
  const int group = low + __syncthreads_count(starts(t + Threads)) - 1;
  const int begin = offsets[group], first = begin + Slots * (block - group - begin / Slots);
  const int count = offsets[group + 1] - first;
  if (count <= 0) return;
  const int expert = static_cast<const int*>(a.ids)[group];
  const int* slots = static_cast<const int*>(a.perm) + first;
  const Seat seat(lane);
  const int slot = slots[min(seat.line, count - 1)];
  const int panel = blockIdx.x * (Threads / 32) + t / 32;
  constexpr int depth = Inward ? Width : Middle, panels = (Inward ? 2 * Middle : Width) / 32;
  const half* row = Inward ? static_cast<const half*>(a.hidden) + (slot / 8) * Width : static_cast<const half*>(a.middle) + size_t(slot) * Middle;
  const auto codes = static_cast<const uint2*>(Inward ? a.w13 : a.w2);
  const auto scales = static_cast<const uint8_t*>(Inward ? a.s13 : a.s2);
  const float scale = static_cast<const float*>(Inward ? a.g13 : a.g2)[expert] * Undone;
  const int start = (expert * panels + panel) * (depth / 16) * 32 + lane;
  Tile sum{}, up{};
#pragma unroll 4
  for (int k = 0; k < depth; k += 16) {
    const uint4 x = eight(row + k), y = eight(row + k + 8);
    const auto product = [&](Tile& out, int at) {
      const uint2 packed = __ldg(codes + at);
      const half2 by = plain_scale_pair(__ldg(scales + at));
      add(out, x, eight_of_panel(packed.x, by));
      add(out, y, eight_of_panel(packed.y, by));
    };
    product(sum, start + k * 2);
    if constexpr (Inward) product(up, start + Middle * depth / 16 + k * 2);
  }

  const auto store = [&](int r, float4 v, float4 u) {
    if (r >= count) return;
    const int at = slots[r];
    const float by = Inward ? scale : scale * static_cast<const float*>(a.weights)[at];
    const auto finish = [&](float x, float y) {
      const float z = x * by;
      if constexpr (Inward) return z / (1.f + expf(-z)) * (y * by);
      return z;
    };
    half* dest = Inward ? static_cast<half*>(a.middle) + size_t(at) * Middle : static_cast<half*>(a.parts) + size_t(at) * Width;
    dest += panel * 32 + seat.column;
    *reinterpret_cast<half2*>(dest) = __floats2half2_rn(finish(v.x, u.x), finish(v.y, u.y));
    *reinterpret_cast<half2*>(dest + 4) = __floats2half2_rn(finish(v.z, u.z), finish(v.w, u.w));
  };
  store(seat.row, make_float4(sum.v0, sum.v1, sum.v4, sum.v5), make_float4(up.v0, up.v1, up.v4, up.v5));
  store(seat.row + 2, make_float4(sum.v2, sum.v3, sum.v6, sum.v7), make_float4(up.v2, up.v3, up.v6, up.v7));
}

Kernels programs(project<true, 128>, project<false, 128>, project<true, 512>, project<false, 512>);

template <int Middle>
int run(const WorkOf<Middle>& d, void* queue, const char* name) {
  const int blocks = min(256, d.rows * 8) + d.rows * 8 / Slots;
  if (int e = launch(name, project<true, Middle>, dim3(Middle / Threads, blocks), Threads, d, queue)) return e;
  return launch(name, project<false, Middle>, dim3(Width / Threads, blocks), Threads, d, queue);
}
}  // namespace honeypot::experts::prompt::few
