// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// The shared expert's second matrix as its file has it (Q5_K): 28 bytes for 32 weights of one output column, 2.6 MB a card for 5.9 in FP16.
// Written by v41downq_bind.pack; a weight comes out with the bits that the loader's FP16 matrix has (checked at the start for every weight).
// PLI Labs' twelve-card build e1bc3acc3a2a355b, v41downq and v41pf23_layer. The activation
// is the same as six.cu. Explicit arguments and queue for prompt rows.
#include "../common/door.hpp"
#include "../include/experts_doors.h"
#include "../links/exchange.cuh"
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace {
constexpr int Warps = 6, Groups = 18, K = 32 * Groups, N = 5120, Tile = 32, Tiles = N / Tile;

// Planes of [160 tiles][18 groups][32 lanes]; lane l of a tile holds column 8 ((l >> 2) & 3) + (l & 3) + 4 (l >> 4), as mma.sync wants it.
struct Planes {
  const uint4* low;    // four words of codes
  const uint2* scale;  // step x 2^130 and offset, FP32
  const uint32_t* top; // the fifth word
};
struct Codes {
  uint32_t word[5];
  float step, offset;
};

__device__ __forceinline__ int own_column(int lane) { return 8 * ((lane >> 2) & 3) + (lane & 3) + (lane >> 4) * 4; }

__device__ __forceinline__ Codes load(const Planes& p, int tile, int group, int lane) {
  const int at = (tile * Groups + group) * Tile + lane;
  const uint4 low = __ldcs(p.low + at);
  const uint2 scale = __ldcs(p.scale + at);
  return {{low.x, low.y, low.z, low.w, __ldcs(p.top + at)}, __uint_as_float(scale.x), __uint_as_float(scale.y)};
}

// Places 6 w to 6 w + 5 lie in word w from bit 2 on, five bits each; places 30 and 31 in the words' lowest two bits.
// A code at bits 19 to 23 of a float IS the number code x 2^-130 (up to 2^-125 floats are evenly spaced), so one fused multiply-add gives
// code x step + offset, rounded once.
__device__ __forceinline__ float weight(const Codes& c, int place) {
  uint32_t bits;
  if (place < 30) {
    const int from = 2 + 5 * (place % 6), left = 19 - from;
    bits = (left >= 0 ? c.word[place / 6] << (left >= 0 ? left : 0) : c.word[place / 6] >> (left < 0 ? -left : 0)) & 0xf80000u;
  } else if (place == 30) {
    bits = (c.word[0] & 3) << 19 | (c.word[1] & 3) << 21 | (c.word[2] & 1) << 23;
  } else {
    bits = (c.word[2] & 2) << 18 | (c.word[3] & 3) << 20 | (c.word[4] & 3) << 22;
  }
  return __fmaf_rn(__uint_as_float(bits), c.step, c.offset);
}

__device__ __forceinline__ void unpack(const Codes& c, uint32_t (&w)[16]) {
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const half2 two = __floats2half2_rn(weight(c, 2 * i), weight(c, 2 * i + 1));
    w[i] = *reinterpret_cast<const uint32_t*>(&two);
  }
}

__global__ void whole(experts_flash_third_t a) {
  const Planes planes{static_cast<const uint4*>(a.low), static_cast<const uint2*>(a.scale), static_cast<const uint32_t*>(a.top)};
  auto* out = static_cast<half*>(a.output);
  const int lane = threadIdx.x & 31, tile = blockIdx.x;
  uint4* to = reinterpret_cast<uint4*>(out + (tile * Tile + own_column(lane)) * K);
#pragma unroll 1
  for (int group = threadIdx.x >> 5; group < Groups; group += Warps) {
    uint32_t w[16];
    unpack(load(planes, tile, group, lane), w);
#pragma unroll
    for (int j = 0; j < 4; ++j) to[4 * group + j] = make_uint4(w[4 * j], w[4 * j + 1], w[4 * j + 2], w[4 * j + 3]);
  }
}

__global__ void __launch_bounds__(256) pass(experts_flash_act_t a) {
  const int at = blockIdx.x * blockDim.x + threadIdx.x, row = at / K, col = at % K;
  if (row >= a.rows) return;
  const half* from = static_cast<const half*>(a.middle) + row * 2 * K + col;
  float gate = __half2float(from[0]), up = __half2float(from[K]);
  gate = gate > 10.f ? 10.f : gate, up = up > 10.f ? 10.f : up, up = up < -10.f ? -10.f : up;
  static_cast<half*>(a.output)[at] = __float2half_rn(__fmul_rn(__fdiv_rn(gate, __fadd_rn(1.f, expf(-gate))), up));
}

constexpr int H = 5120, Top = 6;

template <class Join>
__global__ void __launch_bounds__(256) ffn_sum(Join a) {
  const auto* down = static_cast<const uint2*>(a.routes);
  const auto* weights = static_cast<const float*>(a.gains);
  const auto* shared = static_cast<const uint2*>(a.shared);
  auto* out = static_cast<uint2*>(a.output);
  int token = blockIdx.y, row = token;
  if constexpr (requires { a.rank; }) {
    // Alternate recipients so adjacent groups can use different links.
    const int to = token % 4;
    row = token / 4;
    token = to * honeypot::links::quarter(a.rows) + row;
    if (token >= a.rows) return;
    out = static_cast<uint2*>(honeypot::links::destination(a, to));
    if (!out) return;
  }
  const auto* ids = static_cast<const int*>(a.ids);
  const auto* places = static_cast<const int*>(a.places);
  const int col = blockIdx.x * 256 + threadIdx.x;
  uint2 terms[Top];
  float w[Top];
#pragma unroll
  for (int j = 0; j < Top; ++j) {
    const int pick = token * Top + j;
    const int id = (places && ids) ? ids[pick] : 0;
    const bool skip = places && ids && unsigned(id) < 384u && places[id] < 0;
    terms[j] = skip ? make_uint2(0, 0) : __ldg(down + size_t(pick) * (H / 4) + col);
    w[j] = skip ? 0.f : weights[pick];
  }
  const uint2 s = __ldg(shared + token * (H / 4) + col);
  float acc[4] = {};
#pragma unroll
  for (int j = 0; j < Top; ++j) {
    const half2 lo = *reinterpret_cast<const half2*>(&terms[j].x), hi = *reinterpret_cast<const half2*>(&terms[j].y);
    const float2 a = __half22float2(lo), b = __half22float2(hi);
    acc[0] = __fmaf_rn(w[j], a.x, acc[0]);
    acc[1] = __fmaf_rn(w[j], a.y, acc[1]);
    acc[2] = __fmaf_rn(w[j], b.x, acc[2]);
    acc[3] = __fmaf_rn(w[j], b.y, acc[3]);
  }
  const float2 s0 = __half22float2(*reinterpret_cast<const half2*>(&s.x)), s1 = __half22float2(*reinterpret_cast<const half2*>(&s.y));

  const float2 r0 = __half22float2(__floats2half2_rn(acc[0], acc[1])), r1 = __half22float2(__floats2half2_rn(acc[2], acc[3]));
  const half2 lo = __floats2half2_rn(s0.x + r0.x, s0.y + r0.y), hi = __floats2half2_rn(s1.x + r1.x, s1.y + r1.y);
  out[size_t(row) * (H / 4) + col] = make_uint2(*reinterpret_cast<const unsigned*>(&lo), *reinterpret_cast<const unsigned*>(&hi));
}
honeypot::Kernels brought(whole, pass, ffn_sum<experts_flash_join_t>, ffn_sum<experts_flash_join_post_t>);
}  // namespace

int32_t experts_flash_third(const experts_flash_third_t* d, void* q) { return honeypot::launch(__func__, whole, Tiles, Warps * 32, *d, q); }
int32_t experts_flash_act(const experts_flash_act_t* d, void* q) { return honeypot::launch(__func__, pass, (d->rows * K + 255) / 256, 256, *d, q); }
int32_t experts_flash_join(const experts_flash_join_t* d, void* q) {
  return honeypot::launch(__func__, ffn_sum<experts_flash_join_t>, dim3(H / 1024, d->rows), 256, *d, q);
}
int32_t experts_flash_join_post(const experts_flash_join_post_t* d, void* q) {
  if (const char* error = honeypot::links::invalid_post(*d)) return honeypot::refuse(__func__, error);
  const dim3 grid(H / 1024, 4 * honeypot::links::quarter(d->rows));
  return honeypot::launch(__func__, ffn_sum<experts_flash_join_post_t>, grid, 256, *d, q);
}
