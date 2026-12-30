// SPDX-License-Identifier: Apache-2.0
// PLI Labs V-12 7cc56eb3, decode/kernels/inkling2_dense/{tile.cuh,open.cu,dense.cu}.
// The three calibrated shapes and only the unjoined global wide product.
// Each warp keeps its original strip and input order in a flat block.
#include "../common/door.hpp"
#include "../include/multiply_doors.h"
#include <cuda_fp16.h>
#include <cstdint>

// C[8 x 8] += A[8 x 4] B[4 x 8]. The macro is that of decode/kernels/v41slim/mma.cuh (Apache-2.0).
#define INK_MMA(C, A0, A1, B0, B1)                                  \
  asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "   \
               "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "    \
               "{%0,%1,%2,%3,%4,%5,%6,%7};\n"                       \
      : "+f"(C[0]), "+f"(C[1]), "+f"(C[2]), "+f"(C[3]), "+f"(C[4]), \
        "+f"(C[5]), "+f"(C[6]), "+f"(C[7])                          \
      : "r"(A0), "r"(A1), "r"(B0), "r"(B1))

namespace {
constexpr int Lanes = 32, Rows = 8, Strip = 16;

__host__ __device__ constexpr uint32_t twice(uint32_t half) { return half | half << 16; }
__device__ __forceinline__ half2 as_half2(uint32_t v) { return *reinterpret_cast<const half2*>(&v); }
__device__ __forceinline__ uint32_t as_bits(half2 v) { return *reinterpret_cast<const uint32_t*>(&v); }
// 9 and 8 bits. A code is the number plus 256 or 128; 0x6400 | code is 1024 + code in FP16, exactly. Times the factor, less 1280 or 1152 times the factor, rounded
// once: the factor has six significant bits, so the second product is exact.
template <int Bits>
__device__ __forceinline__ void times(uint32_t factor, uint32_t (&p)[16]) {
  const uint32_t s = factor * twice(0x0020) + twice(0x2000);
  const half2 by = as_half2(s), less = __hmul2(by, as_half2(twice(Bits == 9 ? 0xe500 : 0xe480)));
#pragma unroll
  for (int i = 0; i < 16; ++i) p[i] = as_bits(__hfma2(as_half2(p[i] | twice(0x6400)), by, less));
}
// 9 bits: pairs 0 to 8 lie in the low bits of their words; pairs 9 to 15 take the seven high bits of words 0 to 6, and two each of words 7 and 8.
__device__ __forceinline__ void open9(const uint32_t (&w)[9], uint32_t factor, uint32_t (&p)[16]) {
#pragma unroll
  for (int i = 0; i < 9; ++i) p[i] = w[i] & twice(0x01ff);
#pragma unroll
  for (int i = 0; i < 6; ++i) p[9 + i] = ((w[i] >> 9) & twice(0x007f)) | ((w[7 + i / 3] >> (2 + 2 * (i % 3))) & twice(0x0180));
  p[15] = ((w[6] >> 9) & twice(0x007f)) | ((w[7] >> 8) & twice(0x0080)) | ((w[8] >> 7) & twice(0x0100));
  times<9>(factor, p);
}
// 8 bits: bytes 0 and 2 of a word are the first pair, bytes 1 and 3 the second.
__device__ __forceinline__ void open8(const uint32_t (&w)[8], uint32_t factor, uint32_t (&p)[16]) {
#pragma unroll
  for (int i = 0; i < 8; ++i) p[2 * i] = w[i] & twice(0x00ff), p[2 * i + 1] = (w[i] >> 8) & twice(0x00ff);
  times<8>(factor, p);
}

template <int Bits>
__device__ __forceinline__ void unpack(const uint32_t (&c)[Bits], uint32_t factor, uint32_t (&p)[16]) {
  if constexpr (Bits == 8) open8(c, factor, p);
  else open9(c, factor, p);
}

template <int Bits>
__device__ __forceinline__ void take(uint32_t (&c)[Bits], const char* unit, int lane, int j, bool wanted) {
  if (!wanted) return;
  if (j < 2) {
    uint4 v = __ldg(reinterpret_cast<const uint4*>(unit) + j * Lanes + lane);
    c[4 * j] = v.x;
    c[4 * j + 1] = v.y;
    c[4 * j + 2] = v.z;
    c[4 * j + 3] = v.w;
  } else if constexpr (Bits == 9) {
    if (j == 2) c[8] = __ldg(reinterpret_cast<const uint32_t*>(unit + 1024) + lane);
  }
}

// Each of the three input groups begins a fresh strip and a fresh tile.
// In an output projection there is just one group.
template<int Bits, int KV>
struct Shape {
  static constexpr int bits = Bits;
  static constexpr int k = KV ? 4608 : 1536;
  static constexpr int main = KV ? 205 : 288;
  static constexpr int total = main + 2 * KV;
  static constexpr int strips = KV ? 3 : 4, crew = 24 / strips, turns = k / (64 * crew);
  static constexpr int blocks = (total + strips - 1) / strips;
  static constexpr int factor_words = (turns + 3) / 4;
  static constexpr int codes = blocks * turns * 24 * Bits * 128;
  static constexpr int factors = blocks * 24 * factor_words * 128;
  static constexpr int packed = codes + factors + total * Strip * 4;
  static constexpr int tiles = (main + 1) / 2 + 2 * ((KV + 1) / 2);
  static constexpr int opened = tiles * 32 * (2 * k + 4);
};

using Local = Shape<8, 16>;
using Global = Shape<8, 17>;
using Out = Shape<9, 0>;
static_assert(Local::packed == 18216768 && Local::opened == 35109760);
static_assert(Global::packed == 18447296 && Global::opened == 35699840);
static_assert(Out::packed == 8202240 && Out::opened == 14174208);

template<class S, class Door>
__global__ void opened(const __grid_constant__ Door a) {
  if (a.head && static_cast<const int*>(a.head)[3] <= 0) return;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int member = warp % S::crew, strip = blockIdx.x * S::strips + warp / S::crew;
  if (strip >= S::total) return;
  constexpr int kv = (S::total - S::main) / 2;
  const int group = (strip >= S::main) + (strip >= S::main + kv);
  const int n = strip - (group ? S::main : 0) - (group == 2 ? kv : 0);
  const int tile = n / 2 + (group ? (S::main + 1) / 2 : 0) + (group == 2 ? (kv + 1) / 2 : 0);
  const int to_lane = (lane & 23) | ((n & 1) << 3);
  const bool lonely = n + 1 == (group ? kv : S::main) && !(n & 1);
  const char* matrix = static_cast<const char*>(a.matrix);
  const char* w = matrix + (blockIdx.x * S::turns * 24 + warp) * S::bits * 128;
  const auto* f = reinterpret_cast<const uint32_t*>(matrix + S::codes)
                + (blockIdx.x * 24 + warp) * S::factor_words * Lanes + lane;
  uint32_t factor = 0;
#pragma unroll 1
  for (int i = 0; i < S::turns; ++i, w += 24 * S::bits * 128) {
    uint32_t c[S::bits], p[16];
#pragma unroll
    for (int j = 0; j < 4; ++j) take(c, w, lane, j, true);
    factor = i & 3 ? factor >> 8 : __ldg(f + Lanes * (i >> 2));
    unpack(c, factor & 255, p);
    const int unit = tile * (S::k / 32) + 2 * (i * S::crew + member) + ((lane >> 3) & 1);
    auto* to = static_cast<uint4*>(a.opened) + unit * 128;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      to[32 * j + to_lane] = make_uint4(p[4*j], p[4*j+1], p[4*j+2], p[4*j+3]);
      if (lonely) to[32 * j + (to_lane ^ 8)] = uint4{};
    }
  }
  if (member == 0 && lane < Strip) {
    const auto* scale = reinterpret_cast<const float*>(matrix + S::codes + S::factors);
    auto* dst = reinterpret_cast<float*>(static_cast<char*>(a.opened) + S::tiles * S::k * 64) + tile * 32 + lane;
    dst[(n & 1) * Strip] = scale[strip * Strip + lane];
    if (lonely) dst[Strip] = 0.f;
  }
}

__device__ __forceinline__ uint32_t halves(float a, float b) { return as_bits(__floats2half2_rn(a, b)); }

// Middle stage starts at layer 17 without a preceding layer to settle.
// Eight warps per strip, nine 64-input units per warp.
// A pair of lanes owns a row, so a warp can name twice the rows in part.
__host__ __device__ constexpr bool writes(int member, int y_row, int live) {
  if (member > 0 || y_row >= Rows || live > Rows || y_row >= live) return false;
  return true;
}
static_assert([] {
  for (int live = -1; live <= 16; ++live)
    for (int lane = 0; lane < Lanes; ++lane) {
      const int row = lane / 2;
      if (writes(0, row, live) != (live <= 8 && row < live) || writes(1, row, live)) return false;
    }
  return true;
}());

__global__ void __launch_bounds__(768) wide(const __grid_constant__ multiply_ink_wide_t a) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, member = warp & 7, own = warp >> 3;
  const int strip = blockIdx.x * 3 + own;
  if (strip >= Global::total) return;
  const int row = (lane & 3) + (lane >> 4) * 4;
  const int group = (strip >= 205) + (strip >= 222);
  const char* matrix = static_cast<const char*>(a.matrix);
  const char* w = matrix + (blockIdx.x * 9 * 24 + warp) * 1024;
  const auto* x = static_cast<const uint4*>(group == 0 ? a.xq : group == 1 ? a.xk : a.xv)
                + row * 576 + member * 8 + (lane & 8) / 2;
  uint32_t c[8];
  uint4 v[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) v[j] = __ldg(x + j), take(c, w, lane, j, true);
  const auto* f = reinterpret_cast<const uint32_t*>(matrix + Global::codes) + (blockIdx.x * 24 + warp) * 96 + lane;
  uint32_t factor = __ldg(f);
  const auto* powers = reinterpret_cast<const float*>(matrix + Global::codes + Global::factors);
  float scale = 0.f;
  if (member == 0 && lane < Strip) scale = __ldg(powers + strip * Strip + lane);
  const int live = __ldg(static_cast<const int*>(a.head) + 3);
  float sum[8] = {};
#pragma unroll 1
  for (int left = 8, used = 0;; --left) {
    const bool more = left > 0 && live > 0, more_x = more && row < live;
    w += 24 * 1024;
    x += 64;
    uint32_t p[16];
    open8(c, factor & 255, p);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      INK_MMA(sum, v[j].x, v[j].y, p[4 * j], p[4 * j + 1]);
      INK_MMA(sum, v[j].z, v[j].w, p[4 * j + 2], p[4 * j + 3]);
      if (more_x) v[j] = __ldg(x + j);
      take(c, w, lane, j, more);
    }
    factor >>= 8;
    if (more && (++used & 3) == 0) factor = __ldg(f += Lanes);
    if (!more) break;
  }
  // The two halves of the inputs lie eight lanes apart; then the crew's sums meet in shared memory.
#pragma unroll
  for (int j = 0; j < 8; ++j) sum[j] += __shfl_xor_sync(~0u, sum[j], 8);
  __shared__ float part[24][Rows][Strip], scales[3][Strip];
  const int sum_row = (lane & 1) + (lane >> 4) * 4, column = ((lane >> 2) & 1) * 8 + (lane & 2);
  if (!(lane & 8)) {
#pragma unroll
    for (int j = 0; j < 4; ++j) *reinterpret_cast<float2*>(&part[warp][sum_row + (j & 1) * 2][column + (j >> 1) * 4]) = make_float2(sum[2 * j], sum[2 * j + 1]);
  }
  if (member == 0 && lane < Strip) scales[own][lane] = scale;
  __syncthreads();
  const int y_row = lane >> 1, eight = (lane & 1) * 8;
  if (!writes(member, y_row, live)) return;
  float4 lo{}, hi{};
#pragma unroll 1
  for (int m = 0; m < 8; ++m) {
    const float4 l = *reinterpret_cast<const float4*>(&part[warp + m][y_row][eight]), h = *reinterpret_cast<const float4*>(&part[warp + m][y_row][eight + 4]);
    lo.x += l.x, lo.y += l.y, lo.z += l.z, lo.w += l.w;
    hi.x += h.x, hi.y += h.y, hi.z += h.z, hi.w += h.w;
  }
  const float4 sl = *reinterpret_cast<const float4*>(&scales[own][eight]), sh = *reinterpret_cast<const float4*>(&scales[own][eight + 4]);
  lo.x *= sl.x, lo.y *= sl.y, lo.z *= sl.z, lo.w *= sl.w;
  hi.x *= sh.x, hi.y *= sh.y, hi.z *= sh.z, hi.w *= sh.w;
  // Round each group's origin up to the next 32-column tile.
  const int at = (y_row * 3872 + group * 16 + strip * Strip + eight) / 8;
  static_cast<uint4*>(a.wide)[at] = make_uint4(halves(lo.x, lo.y), halves(lo.z, lo.w), halves(hi.x, hi.y), halves(hi.z, hi.w));
}

const honeypot::Kernels kernels(opened<Local, multiply_ink_open_local_t>,
                                opened<Global, multiply_ink_open_global_t>,
                                opened<Out, multiply_ink_open_out_t>, wide);
}  // namespace

int32_t multiply_ink_open_local(const multiply_ink_open_local_t* d, void* queue) {
  return honeypot::launch("multiply_ink_open_local", opened<Local, multiply_ink_open_local_t>, Local::blocks, 768, *d, queue);
}

int32_t multiply_ink_open_global(const multiply_ink_open_global_t* d, void* queue) {
  return honeypot::launch("multiply_ink_open_global", opened<Global, multiply_ink_open_global_t>, Global::blocks, 768, *d, queue);
}

int32_t multiply_ink_open_out(const multiply_ink_open_out_t* d, void* queue) {
  return honeypot::launch("multiply_ink_open_out", opened<Out, multiply_ink_open_out_t>, Out::blocks, 768, *d, queue);
}

int32_t multiply_ink_wide(const multiply_ink_wide_t* d, void* queue) {
  return honeypot::launch("multiply_ink_wide", wide, Global::blocks, 768, *d, queue);
}
