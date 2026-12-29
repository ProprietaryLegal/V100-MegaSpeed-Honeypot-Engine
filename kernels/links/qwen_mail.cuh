// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "mail.cuh"
#ifndef HONEYPOT_QWEN_WALK
#include "../multiply/half_tiles.cuh"
#endif

namespace honeypot::qwen {
using links::Epoch;
using links::Mail;

// One turn per 256 output columns. Producers never poll. All consumers
// finish before the next grid advances the counters, including on replay.
template <class D>
const char* wrong(const D& d) {
  if (d.columns != 1024) return "expected 256 stamped words per mail row";
  return links::wrong_mail(d, d.rows * 8);
}

__device__ __forceinline__ uint4 fetch8(const half* p) {
  return *reinterpret_cast<const uint4*>(p);
}

#ifndef HONEYPOT_QWEN_WALK
// Post eight columns per block, keeping many posters in flight.
template <int Pieces, class Product>
int post_rows(const char* name, Product a, void* queue) {
  if (a.rows <= 256)
    return launch(name, dense::few<Product, Pieces>, dim3(a.columns / 8, (a.rows + 7) / 8), 8 * Pieces, a, queue);
  return dense::run<Pieces>(name, a, queue);
}
#endif

template <int Cards>
__device__ __forceinline__ void post_pair(const Mail& m, int i, float x, float y) {
  const int row = i / 256;
  const unsigned turn = m.head(row).turn[0];
  const Epoch stamp = Epoch(turn + 1) << 32;
  const Epoch a = stamp | __float_as_uint(x), b = stamp | __float_as_uint(y);
#pragma unroll
  for (int k = 0; k < Cards; ++k) {
    auto* dst = m.row(k, m.rank, row, turn) + 2 * (i % 256);
    asm volatile("st.relaxed.sys.global.v2.u64 [%0], {%1,%2};" :: "l"(dst), "l"(a), "l"(b) : "memory");
  }
}

// Four stripes of a stream have independent counters. Ask for all four
// before waiting, then round in rank order as in the lexical receiver.
template <int Cards>
__device__ __forceinline__ void take_four(const Mail& m, int base, int lane, float (&v)[4]) {
  if (*static_cast<volatile unsigned*>(&m.box->fault)) return;
  unsigned turn[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) turn[j] = m.head(base + j).turn[0];
  Epoch got[Cards][4];
  links::wait_for_all<Cards>(m, [&](int k) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const auto* src = m.row(m.rank, k, base + j, turn[j]) + 2 * lane;
      asm volatile("ld.relaxed.sys.global.u64 %0, [%1];" : "=l"(got[k][j]) : "l"(src) : "memory");
    }
  }, [&](int k) {
    unsigned changed = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) changed |= unsigned(got[k][j] >> 32) ^ (turn[j] + 1);
    return !changed;
  });
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    float sum = __uint_as_float(unsigned(got[0][j]));
#pragma unroll
    for (int k = 1; k < Cards; ++k) sum += __uint_as_float(unsigned(got[k][j]));
    v[j] = __half2float(__float2half_rn(sum));
  }
}

// Read local and peer contributions by rank so every card rounds once,
// in the same order. A fault sticks even if a late sender catches up.
template <int Cards>
__device__ __forceinline__ float take(const Mail& m, int i) {
  const int row = i / 256;
  const unsigned turn = m.head(row).turn[0];
  Epoch got[Cards];
  if (*static_cast<volatile unsigned*>(&m.box->fault)) return 0;
  links::wait_for_all<Cards>(m, [&](int k) {
    const auto* src = m.row(m.rank, k, row, turn) + 2 * (i % 256);
    asm volatile("ld.relaxed.sys.global.u64 %0, [%1];" : "=l"(got[k]) : "l"(src) : "memory");
  }, [&](int k) { return unsigned(got[k] >> 32) == turn + 1; });
  float result = __uint_as_float(unsigned(got[0]));
#pragma unroll
  for (int k = 1; k < Cards; ++k) result += __uint_as_float(unsigned(got[k]));
  return __half2float(__float2half_rn(result));
}

__device__ __forceinline__ void advance(const Mail& m, int r) {
  if (threadIdx.x < 8) ++m.head(r * 8 + threadIdx.x).turn[0];
}
}  // namespace honeypot::qwen
