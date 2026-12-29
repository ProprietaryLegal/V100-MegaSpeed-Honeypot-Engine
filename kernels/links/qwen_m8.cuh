// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "../round/mixer.cuh"

namespace honeypot::qwen::m8 {
using rows::f;
using rows::h;

// M8 is a permutation of FP16 weights. Four residual streams go
// through 32 ordered pieces each. Both products add their two
// four-channel halves only after the last group of sixteen.
struct Parts {
  float value[2048];

  template <int Columns>
  __device__ void put(const Tile& s, const Seat& seat, int piece, int col) {
    float* p = value + (piece * 8 + seat.row) * Columns + col + (seat.column & 7);
    p[0] = s.v0;
    p[1] = s.v1;
    p[4] = s.v4;
    p[5] = s.v5;
    p[2 * Columns] = s.v2;
    p[2 * Columns + 1] = s.v3;
    p[2 * Columns + 4] = s.v6;
    p[2 * Columns + 5] = s.v7;
  }
};

struct Weight {
  uint4 halves[8][256];
  template <int Stride>
  __device__ void ask(const void* panel, int start) {
    const auto* w = static_cast<const uint4*>(panel);
#pragma unroll
    for (int i = 0; i < 8; ++i)
      halves[i][threadIdx.x] = __ldcs(w + 2 * (start + (i / 2) * Stride) + (i & 1));
  }
  __device__ Tile apply(const half* x) const {
    Tile low{}, high{};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const uint4 v = reinterpret_cast<const uint4*>(x)[i];
      const uint4 w = halves[i][threadIdx.x];
      low.add_row_column(make_uint2(v.x, v.y), make_uint2(w.x, w.y));
      high.add_row_column(make_uint2(v.z, v.w), make_uint2(w.z, w.w));
    }
    __syncthreads();
    low.add(high);
    return low;
  }
};

__device__ __forceinline__ float gate(float v) { return 1.f / (1.f + __expf(-v)); }

// As for the FP16 walk, 160 blocks report, followed by rows finishes
// and 128 up panels. A receiver's wait includes adding incoming words.
template <class Here, class Door>
__device__ __forceinline__ void step(Here& here, const Door& d) {
  const int b = here.block(), t = threadIdx.x, w = t / 32;
  const Seat seat(t % 32);
  const int r = seat.line < d.rows ? seat.line : 0;
  const int panel = b / 4, stream = b % 4, piece = 4 * w + seat.group;
  const int readers = d.inject ? 132 : 128;
  auto& sums = *reinterpret_cast<Parts*>(here.room());
  auto* scratch = reinterpret_cast<void*>((reinterpret_cast<uintptr_t>(d.scratch) + 15) & ~uintptr_t{15});
  const mix::Read a{{d.rows, d.wide, d.norm, d.down, d.up, nullptr, d.hidden, d.gains, scratch}, nullptr, nullptr};
  auto& down = *reinterpret_cast<Weight*>(here.room());
  if (b < readers) down.ask<8>(d.down, (panel * 512 + stream * 128 + 4 * piece) * 8 + seat.line);
  here.wait();
  if (b >= readers) {
    for (int i = b - readers; i < d.rows * 4; i += 160 - readers)
      mix::from_stream(a, i % 4, i / 4, [](float x, int) { return x; }, [](float x) { return rows::sum(x); });
  } else {
    here.wait_for_own(160 - readers);
    const half* x = h(mix::row(a, r)) + stream * 2048 + piece * 64;
    sums.put<8>(down.apply(x), seat, piece, 0);
    __syncthreads();
    if (t < 8 * d.rows) {
      float total = 0;
#pragma unroll
      for (int i = 0; i < 32; ++i) total += sums.value[64 * i + t];
      mix::row(a, t / 8)[4096 + stream * 264 + panel * 8 + t % 8] = total;
    }
  }
  here.block_tells();
  const int branch = w / 2;
  const int split = 2 * (w % 2) + seat.group / 2;
  auto& up = *reinterpret_cast<Weight*>(here.room());
  if (b < 128) up.ask<16>(d.up, ((4 * b + branch) * 16 + split * 4) * 16 + (t % 8) + (t & 16) / 2);
  if (b < d.rows) {
    here.wait_for_own(160);
    auto* p = mix::row(a, b);
    const auto reduce = [&](int c) {
      const float* y = p + 4096 + c;
      return .25f * float(__float2half_rn(y[0] + y[264] + y[528] + y[792]));
    };
    const float v = reduce(t);
    h(p + 8192)[t] = __float2half_rn(v / (1.f + __expf(-v)));
    if (t < 4) f(d.gains)[b * 4 + t] = d.inject ? 2 * gate(reduce(t + 256)) : 0.f;
    here.block_tells();
  }
  if (b < 128) {
    here.wait_for_own(160 + d.rows);
    const half* x = h(mix::row(a, r) + 8192) + 64 * split;
    sums.put<16>(up.apply(x), seat, branch * 4 + split, (seat.group % 2) * 8);
    __syncthreads();
    if (t < 16 * d.rows) {
      const int row = t / 16, c = b * 16 + t % 16;
      float value = 0.f;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float* p = sums.value + k * 512 + t;
        const float mask = float(__float2half_rn(p[0] + p[128] + p[256] + p[384]));
        const float v = float(h(mix::row(a, row))[2048 * k + c]);
        value = fmaf(gate(mask), v, value);
      }
      h(d.hidden)[row * 2048 + c] = __float2half_rn(.25f * value);
    }
    here.block_tells();
  }
}
}  // namespace honeypot::qwen::m8
