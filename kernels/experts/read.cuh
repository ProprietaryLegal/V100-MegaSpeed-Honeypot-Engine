// SPDX-License-Identifier: Apache-2.0
// A block serves at most 64 slots of one expert. It unpacks each group of 16
// weights once and passes it to all eight warps. Keep the two chains in each
// eighth of the dot product and the eight additions of the short form.
#pragma once
#include "../multiply/panels.cuh"
#include "../state/rows.cuh"
#include "../include/experts_doors.h"

namespace honeypot::experts {
namespace {

constexpr int Rows = 64;

struct Stage {
  uint4 inputs[Rows][4];
  uint4 weights[128][4];
  __device__ static int at(int line, int k) { return k ^ ((line >> 1) & 1) ^ ((line >> 2) & 2); }
};

struct Strip {
  uint4 input;
  uint2 codes;
  uint8_t scale;

  __device__ void put(Stage& stage, const Seat& seat) const {
    const int t = threadIdx.x;
    stage.inputs[t / 4][Stage::at(t / 4, t % 4)] = input;
    const int column = (t / 32 % 4) * 32 + seat.group * 8 + seat.line;
    const half2 by = scale_pair(scale);
    const auto unpack = [by](uint32_t bits) {
      half2 a, b, c, d;
      values_of_panel(bits, by, a, b, c, d);
      return make_uint4(as_bits(a), as_bits(b), as_bits(c), as_bits(d));
    };
    const int k = (t / 128) * 2;
    stage.weights[column][Stage::at(column, k)] = unpack(codes.x);
    stage.weights[column][Stage::at(column, k + 1)] = unpack(codes.y);
  }
};

template <bool Gate, int Width>
__global__ __launch_bounds__(256) void read(experts_skinny_t a) {
  constexpr int K = Gate ? 2048 : Width;
  const int t = threadIdx.x, warp = t / 32;
  const Seat seat(t % 32);
  const int tile = blockIdx.y;
  const int* offsets = rows::ints(a.offsets);
  // Expert i starts at i + floor(offset[i] / Rows). The next start
  // leaves space for the rounded-up count, with at most one empty tile.
  const int group = __syncthreads_count(t + offsets[t] / Rows <= tile) - 1;
  const int begin = offsets[group];
  const int first = begin + Rows * (tile - group - begin / Rows);
  const int count = offsets[group + 1] - first;
  if (count <= 0) return;
  const int e = rows::ints(a.ids)[group];
  const int* slots = rows::ints(a.perm) + first;
  const int slot = t / 4 < count ? slots[t / 4] : 0;
  const int row = Gate ? slot / 8 : slot;
  const auto* inputs = static_cast<const uint4*>(Gate ? a.hidden : a.middle) + row * (K / 8) + t % 4;
  const int p = warp % 4;
  const int panel = Gate ? (2 * e + p / 2) * (Width / 32) + 2 * blockIdx.x + p % 2
                         : e * 64 + 4 * blockIdx.x + p;
  const int at = (panel * (K / 16) + t / 128) * 32 + t % 32;
  const auto* codes = static_cast<const uint2*>(Gate ? a.w13 : a.w2) + at;
  const auto* scales = static_cast<const uint8_t*>(Gate ? a.s13 : a.s2) + at;
  const auto load = [&](int step) {
    return Strip{__ldg(inputs + 4 * step), __ldg(codes + 64 * step), __ldg(scales + 64 * step)};
  };

  __shared__ Stage stage[2];
  const int top = (warp / 4) * 32 + (seat.group / 2) * 8;
  const int left = (warp % 4) * 16 + (seat.group % 2) * 8;
  const int r = top + seat.line, c = left + seat.line;
  Tile total[2][2]{}, even[2][2]{}, odd[2][2]{};
  load(0).put(stage[0], seat);
  Strip next = load(1);
  __syncthreads();
#pragma unroll 1
  for (int step = 0; step < K / 32; ++step) {
    const Stage& now = stage[step & 1];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const uint4 x[] = {now.inputs[r][Stage::at(r, k)], now.inputs[r + 16][Stage::at(r, k)]};
      const uint4 w[] = {now.weights[c][Stage::at(c, k)], now.weights[c + 64][Stage::at(c, k)]};
      if (!k) {
        next.put(stage[(step + 1) & 1], seat);
        if (step + 2 < K / 32) next = load(step + 2);
      }
#pragma unroll
      for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          even[i][j].add_row_column(make_uint2(x[i].x, x[i].y), make_uint2(w[j].x, w[j].y));
          odd[i][j].add_row_column(make_uint2(x[i].z, x[i].w), make_uint2(w[j].z, w[j].w));
        }
      if ((step * 4 + k + 1) % (K / 64) == 0) {
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
          for (int j = 0; j < 2; ++j) {
            even[i][j].add(odd[i][j]);
            total[i][j].add(even[i][j]);
            even[i][j].clear();
            odd[i][j].clear();
          }
      }
    }
    __syncthreads();
  }
  const float scale = rows::f(Gate ? a.g13 : a.g2)[e] * Undone;
  const int col = blockIdx.x * (Gate ? 64 : 128) + left + (seat.column & 7);
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const Tile &x = total[i][0], &y = total[i][1];
    const auto store = [&](int offset, float x0, float x1, float x4, float x5, float y0, float y1, float y4, float y5) {
      if (offset >= count) return;
      const int s = slots[offset];
      if constexpr (Gate) {
        half* out = rows::h(a.middle) + s * Width + col;
        const auto mix = [scale](float g, float u) { return silu(g * scale) * (u * scale); };
        *reinterpret_cast<half2*>(out) = __floats2half2_rn(mix(x0, y0), mix(x1, y1));
        *reinterpret_cast<half2*>(out + 4) = __floats2half2_rn(mix(x4, y4), mix(x5, y5));
      } else {
        // The door promises only four-byte alignment for partial.
        float* out = rows::f(a.partial) + s * 2048 + col;
        const float by = rows::f(a.weights)[s];
        const auto pair = [&](int at, float a, float b) {
          out[at] = a * scale * by;
          out[at + 1] = b * scale * by;
        };
        pair(0, x0, x1);
        pair(4, x4, x5);
        pair(64, y0, y1);
        pair(68, y4, y5);
      }
    };
    const int line = top + seat.row + i * 16;
    store(line, x.v0, x.v1, x.v4, x.v5, y.v0, y.v1, y.v4, y.v5);
    store(line + 2, x.v2, x.v3, x.v6, x.v7, y.v2, y.v3, y.v6, y.v7);
  }
}

const Kernels reads(read<true, 512>, read<false, 512>, read<true, 256>, read<false, 256>, read<true, 128>, read<false, 128>);

template <int Width>
int32_t project(const experts_skinny_t& a, void* queue) {
  const int tiles = 256 + a.rows * 8 / Rows;
  if (int e = launch("experts_skinny", read<true, Width>, dim3(Width / 64, tiles), 256, a, queue)) return e;
  return launch("experts_skinny", read<false, Width>, dim3(16, tiles), 256, a, queue);
}

}  // namespace
}  // namespace honeypot::experts
