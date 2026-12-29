// SPDX-License-Identifier: Apache-2.0
// Copyright contributors to the vLLM project. PLI Labs' twelve-card build e1bc3acc3a2a355b,
// v41pf23_layer fold after v41mhc. Keep the unfused FP32 products explicit.
// Eight row sums share a shuffle tree. Each exchange leaves a copy in each
// half of the lanes so that the next exchange can carry another row.
#include "../include/state_doors.h"
#include "../common/balance.cuh"
#include "../common/door.hpp"
#include <cuda_fp16.h>

namespace {
constexpr int H = 5120;
constexpr int Streams = 4, Mixes = 24, Columns = 256, Tiles = H / Columns, Rows = 8, Threads = Columns / 2, Warps = Threads / 32, Partials = Mixes + 1;

__device__ __forceinline__ float pair_dot(const float2 (&a)[Streams], const float2 (&b)[Streams]) {
  const float even = __fmul_rn(a[0].x, b[0].x) + __fmul_rn(a[1].x, b[1].x) + __fmul_rn(a[2].x, b[2].x) + __fmul_rn(a[3].x, b[3].x);
  const float odd = __fmul_rn(a[0].y, b[0].y) + __fmul_rn(a[1].y, b[1].y) + __fmul_rn(a[2].y, b[2].y) + __fmul_rn(a[3].y, b[3].y);
  return even + odd;
}

// Lane l keeps the sum of row (l & 16 ? 1 : 0) + (l & 8 ? 2 : 0) + (l & 4 ? 4 : 0).
__device__ __forceinline__ float fold8(const float (&v)[Rows], int lane) {
  constexpr int first = 16, second = 8;

  float a[4], b[2];
  const bool one = lane & 16, two = lane & 8, four = lane & 4;
  const bool p = one, q = two;

#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const float x = v[2 * k], y = v[2 * k + 1];
    a[k] = (p ? y : x) + __shfl_xor_sync(0xffffffffu, p ? x : y, first);
  }
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    const float x = a[2 * k], y = a[2 * k + 1];
    b[k] = (q ? y : x) + __shfl_xor_sync(0xffffffffu, q ? x : y, second);
  }
  float s = (four ? b[1] : b[0]) + __shfl_xor_sync(0xffffffffu, four ? b[0] : b[1], 4);
  s += __shfl_xor_sync(0xffffffffu, s, 2);
  return s + __shfl_xor_sync(0xffffffffu, s, 1);

}

// The same four additions as expand_norm, including the FP32 boundary
// before each add. The sum across ranks has already rounded to half.
__device__ __forceinline__ float combine(const float* x, const float* w, int stride) {
  using namespace honeypot::streams;
  float total = mul(x[0], w[0]);
#pragma unroll
  for (int i = 1; i < 4; ++i) total = add(total, mul(x[i], w[i * stride]));
  return total;
}

// Each thread owns a pair of columns throughout the fold. Writing that
// pair here saves the next read of the expanded streams. Keep both FP32
// products and additions separate, as in expand.
__device__ __forceinline__ void update(const state_flash_read_update_t& a, int row, int col,
                                       float2 (&n)[Streams]) {
  using namespace honeypot::streams;
  const auto* m = static_cast<const float*>(a.mix) + row * 20;
  const auto y = __half22float2(static_cast<const half2*>(a.result)[(row*H+col)/2]);
  auto* dest = static_cast<float*>(a.wide) + row*4*H + col;
  const float x[4] = {n[0].x, n[1].x, n[2].x, n[3].x};
  const float z[4] = {n[0].y, n[1].y, n[2].y, n[3].y};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float lo = add(combine(x, m+4+j, 4), mul(m[j], y.x));
    const float hi = add(combine(z, m+4+j, 4), mul(m[j], y.y));
    n[j] = make_float2(lo, hi);
    *reinterpret_cast<float2*>(dest + j*H) = n[j];
  }
}

template <class Fold>
__global__ void __launch_bounds__(Threads) fold(Fold a) {
  const float* residual = static_cast<const float*>(a.wide);
  const float* fn = static_cast<const float*>(a.matrix);
  float* dots = static_cast<float*>(a.dots);
  float* squares = static_cast<float*>(a.squares);
  const int rows = a.rows;
  __shared__ float part[Warps][Rows * Partials];
  const int tile = blockIdx.x, first = blockIdx.y * Rows, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int col = tile * Columns + 2 * tid;
  const int mine = (lane & 16 ? 1 : 0) + (lane & 8 ? 2 : 0) + (lane & 4 ? 4 : 0);

  float2 n[Rows][Streams];
  float v[Rows];
#pragma unroll
  for (int r = 0; r < Rows; ++r) {
    const bool there = first + r < rows;
#pragma unroll
    for (int s = 0; s < Streams; ++s)
      n[r][s] = there ? *reinterpret_cast<const float2*>(residual + (size_t(first + r) * Streams + s) * H + col) : make_float2(0.f, 0.f);
    if constexpr (requires { a.result; }) {
      if (there) update(a, first + r, col, n[r]);
    }
    v[r] = pair_dot(n[r], n[r]);
  }
  float sum = fold8(v, lane);
  if (!(lane & 3)) part[warp][mine * Partials + Mixes] = sum;
#pragma unroll 2
  for (int m = 0; m < Mixes; ++m) {
    float2 w[Streams];
#pragma unroll
    for (int s = 0; s < Streams; ++s) w[s] = __ldg(reinterpret_cast<const float2*>(fn + (m * Streams + s) * H + col));
#pragma unroll
    for (int r = 0; r < Rows; ++r) v[r] = pair_dot(w, n[r]);
    sum = fold8(v, lane);
    if (!(lane & 3)) part[warp][mine * Partials + m] = sum;
  }
  __syncthreads();
#pragma unroll
  for (int at = tid; at < Rows * Partials; at += Threads) {
    const int row = first + at / Partials, mix = at % Partials;
    if (row >= rows) continue;
    const float total = (part[0][at] + part[2][at]) + (part[1][at] + part[3][at]);

    const size_t to = size_t(row) * Tiles + tile;
    if (mix == Mixes)
      squares[to] = total;
    else
      dots[to * Mixes + mix] = total;
  }
}

__global__ void expand(state_flash_read_write_t a) {
  using namespace honeypot::streams;
  const int r = blockIdx.y, i = blockIdx.x * 256 + threadIdx.x;
  const auto* m = static_cast<const float*>(a.mix) + r * 20;
  const float y = __half2float(static_cast<const half*>(a.result)[r*H+i]);
  auto* x = static_cast<float*>(a.wide) + r*4*H+i;
  float v[4] = {x[0], x[H], x[2*H], x[3*H]};
#pragma unroll
  for (int j = 0; j < 4; ++j) x[j*H] = add(combine(v, m+4+j, 4), mul(m[j], y));
}

template <class Mix>
__global__ void collapse(Mix a) {
  using namespace honeypot::streams;
  const int t = threadIdx.x, row = blockIdx.x, lane = t & 31;
  const Half weights(a.matrix);
  auto* pre = static_cast<float*>(a.pre)+row*4;
  auto* mix = static_cast<float*>(a.mix)+row*20;
  const auto* x = static_cast<const float*>(a.wide)+row*4*H;
  __shared__ float old[4], partial[80], inv;
  if (t < 4) old[t] = pre[t];
  __syncthreads();
  float2 held[10];
#pragma unroll
  for (int i = 0; i < 10; ++i) {
    const int col = 2*(i*256+t);
    float v[2][4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 y = *reinterpret_cast<const float2*>(x+j*H+col);
      v[0][j] = y.x;
      v[1][j] = y.y;
    }
    const float lo = combine(v[0], old, 1), hi = combine(v[1], old, 1);
    held[i] = make_float2(lo, hi);
    float sum = add(mul(lo,lo), mul(hi,hi));
#pragma unroll
    for (int d = 16; d; d >>= 1) sum = add(sum, __shfl_xor_sync(~0u, sum, d));
    if (!lane) partial[i*8 + t/32] = sum;
  }
  __syncthreads();
  if (t < 32) {
    const int side = t & 7, grid = t & 15;
    const auto* dots = static_cast<const float*>(a.dots) + row * 20 * 24;
    const auto* squares = static_cast<const float*>(a.squares) + row * 20;
    float edge = 0, inside = 0, square = 0;
#pragma unroll
    for (int i = 0; i < 20; ++i) {
      edge = add(edge, dots[i*24+side]);
      inside = add(inside, dots[i*24+8+grid]);
      square = add(square, squares[i]);
    }
    const float root = inverse_rms(square, 4*H);
    const float e = add(mul(mul(edge,root), weights.scale[side/4]), weights.base[side]);
    const float sig = div_full(1.f, add(1.f, expo(-e)));
    const float z = add(mul(mul(inside,root), weights.scale[2]), weights.base[8+grid]);
    float peak = fmaxf(z, __shfl_xor_sync(~0u, z, 2));
    peak = fmaxf(peak, __shfl_xor_sync(~0u, peak, 1));
    float s = expo(add(z, -peak));
    constexpr float eps = 1.e-6f;
    s = add(div_full(s, four<1>(s)), eps);
    s = div_full(s, add(four<4>(s), eps));
#pragma unroll 1
    for (int i = 1; i < 20; ++i) {
      s = div_full(s, add(four<1>(s), eps));
      s = div_full(s, add(four<4>(s), eps));
    }
    if (t < 16) mix[4+t] = s;
    if (t < 4) pre[t] = add(sig, eps);
    else if (t < 8) mix[t-4] = mul(2.f, sig);
  } else if (t == 32) {
    float total = 0;
#pragma unroll
    for (int i = 0; i < 20; ++i) {
      const float* p = partial + 4*i;
      total = add(total, add(add(p[0],p[2]),add(p[1],p[3])));
    }
    inv = inverse_rms(total, H);
  }
  __syncthreads();
#pragma unroll
  for (int i = 0; i < 10; ++i) {
    const int k = 2 * (i*256+t);
    const float u = __uint_as_float(unsigned(weights.norm[k]) << 16);
    const float v = __uint_as_float(unsigned(weights.norm[k+1]) << 16);
    const half2 value = __floats2half2_rn(mul(mul(held[i].x,inv),u), mul(mul(held[i].y,inv),v));
    const int at = (row*H+k)/2;
    if constexpr (requires { a.hidden; }) {
      static_cast<half2*>(a.hidden)[at] = value;
    } else {
      static_cast<half2*>(a.dst0)[at] = value;
      static_cast<half2*>(a.dst1)[at] = value;
      static_cast<half2*>(a.dst2)[at] = value;
      static_cast<half2*>(a.dst3)[at] = value;
    }
  }
}

honeypot::Kernels brought(fold<state_flash_read_fold_t>, fold<state_flash_read_update_t>,
                           collapse<state_flash_read_mix_t>, collapse<state_flash_read_post_t>, expand);
}  // namespace

int32_t state_flash_read_fold(const state_flash_read_fold_t* a, void* q) {
  return honeypot::launch(__func__, fold<state_flash_read_fold_t>, dim3(Tiles, (a->rows + Rows - 1)/Rows), Threads, *a, q);
}
int32_t state_flash_read_update(const state_flash_read_update_t* a, void* q) {
  return honeypot::launch(__func__, fold<state_flash_read_update_t>, dim3(Tiles, (a->rows + Rows - 1)/Rows), Threads, *a, q);
}
int32_t state_flash_read_mix(const state_flash_read_mix_t* a, void* q) {
  return honeypot::launch(__func__, collapse<state_flash_read_mix_t>, a->rows, 256, *a, q);
}
int32_t state_flash_read_post(const state_flash_read_post_t* a, void* q) {
  return honeypot::launch(__func__, collapse<state_flash_read_post_t>, a->rows, 256, *a, q);
}
int32_t state_flash_read_write(const state_flash_read_write_t* a, void* q) {
  return honeypot::launch(__func__, expand, dim3(H/256, a->rows), 256, *a, q);
}
