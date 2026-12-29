// SPDX-License-Identifier: Apache-2.0
#include "read.cuh"

namespace honeypot::experts::prompt {
constexpr auto name = "experts_qwen_rows";
using Work = experts_qwen_rows_t;
constexpr int height = 32;

// One warp owns 32 columns. The same 16 weights serve four tiles of
// eight slots without a trip through shared memory.
__global__ __launch_bounds__(256) void down(Work a) {
  const int t = threadIdx.x, lane = t % 32, tile = blockIdx.y;
  const int* offsets = rows::ints(a.offsets);
  const int group = __syncthreads_count(t + offsets[t] / height <= tile) - 1;
  const int start = offsets[group];
  const int first = start + height * (tile - group - start / height);
  const int count = offsets[group + 1] - first;
  if (count <= 0) return;
  const int* slots = rows::ints(a.perm) + first;
  const int expert = rows::ints(a.ids)[group];
  const int panel = 8 * blockIdx.x + t / 32;
  const int at = (expert * 64 + panel) * 256 + lane;
  const auto* codes = static_cast<const uint2*>(a.w2) + at;
  const auto* scales = static_cast<const uint8_t*>(a.s2) + at;
  __shared__ uint4 x[height][17];
  const int row = t / 8, k = 2 * (t % 8);
  const int slot = row < count ? slots[row] : 0;
  const auto* middle = static_cast<const uint4*>(a.middle) + slot * 16;
  x[row][k] = middle[k];
  x[row][k + 1] = middle[k + 1];
  __syncthreads();

  const Seat seat(lane);
  Tile sums[4]{};
#pragma unroll
  for (int step = 0; step < 8; ++step) {
    const uint2 code = __ldg(codes + 32 * step);
    const half2 scale = scale_pair(__ldg(scales + 32 * step));
    half2 w0, w1, w2, w3, w4, w5, w6, w7;
    values_of_panel(code.x, scale, w0, w1, w2, w3);
    values_of_panel(code.y, scale, w4, w5, w6, w7);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint4 u = x[8 * i + seat.line][2 * step];
      const uint4 v = x[8 * i + seat.line][2 * step + 1];
      // One eighth is exactly 16 terms on four ranks.
      Tile even{}, odd{};
      even.add_row_column(make_uint2(u.x, u.y), make_uint2(as_bits(w0), as_bits(w1)));
      odd.add_row_column(make_uint2(u.z, u.w), make_uint2(as_bits(w2), as_bits(w3)));
      even.add_row_column(make_uint2(v.x, v.y), make_uint2(as_bits(w4), as_bits(w5)));
      odd.add_row_column(make_uint2(v.z, v.w), make_uint2(as_bits(w6), as_bits(w7)));
      even.add(odd);
      sums[i].add(even);
    }
  }
  // The four values of a lane occupy one contiguous vector in scratch.
  // Undo this permutation once per output, after summing the eight slots.
  const int col = panel * 8 + seat.group * 2 + (lane >> 1 & 1);
  const float global = rows::f(a.g2)[expert] * Undone;
  const auto put = [&](int r, float x0, float x1, float x4, float x5) {
    if (r >= count) return;
    const int s = slots[r];
    const float w = rows::f(a.weights)[s];
    __stcs(static_cast<float4*>(a.partial) + s * 512 + col,
        make_float4(x0 * global * w, x1 * global * w, x4 * global * w, x5 * global * w));
  };
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const Tile& y = sums[i];
    put(8 * i + seat.row, y.v0, y.v1, y.v4, y.v5);
    put(8 * i + seat.row + 2, y.v2, y.v3, y.v6, y.v7);
  }
}

__global__ void combine(Work a) {
  const int r = blockIdx.x, t = threadIdx.x;
  const float4* p = static_cast<const float4*>(a.partial) + r * 8 * 512 + t;
  float4 pair[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float4 x = p[j * 1024], y = p[j * 1024 + 512];
    pair[j] = make_float4(x.x + y.x, x.y + y.y, x.z + y.z, x.w + y.w);
  }
  const auto add = [](float a, float b, float c, float d) { return (a + b) + (c + d); };
  const float x = add(pair[0].x, pair[1].x, pair[2].x, pair[3].x);
  const float y = add(pair[0].y, pair[1].y, pair[2].y, pair[3].y);
  const float z = add(pair[0].z, pair[1].z, pair[2].z, pair[3].z);
  const float w = add(pair[0].w, pair[1].w, pair[2].w, pair[3].w);
  const float u = __shfl_xor_sync(~0u, t & 1 ? x : z, 1);
  const float v = __shfl_xor_sync(~0u, t & 1 ? y : w, 1);
  static_cast<float4*>(a.routed)[r * 512 + t] = t & 1 ? make_float4(u, v, z, w) : make_float4(x, y, u, v);
}

Kernels programs(down, combine);
}  // namespace honeypot::experts::prompt

int32_t experts_qwen_rows(const experts_qwen_rows_t* d, void* queue) {
  using namespace honeypot;
  using namespace honeypot::experts::prompt;
  if (d->rows < 512 || d->rows > 4096 || uintptr_t(d->partial) % 16 || uintptr_t(d->routed) % 16)
    return refuse(name, "bad prompt size or alignment");
  const experts_skinny_t a{d->rows, 128, d->hidden, d->weights, d->perm, d->ids, d->offsets, d->w13, d->s13, d->g13,
                           d->w2, d->s2, d->g2, d->middle, d->partial, d->routed};
  const int slots = d->rows * 8;
  if (int e = launch(name, experts::read<true, 128>, dim3(2, 256 + slots / experts::Rows), 256, a, queue)) return e;
  if (int e = launch(name, down, dim3(8, 256 + slots / height), 256, *d, queue)) return e;
  return launch(name, combine, d->rows, 512, *d, queue);
}
