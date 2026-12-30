// SPDX-License-Identifier: Apache-2.0
// PLI Labs' twelve-card build e1bc3acc3a2a355b, v41pf25/attn.cu. Changed for Honeypot.
// Packed attention of a DeepSeek-V4.1 prompt chunk on SM70, one key a lane: everything between the query projection and the output projection in two
// launches. scores: turns the queries (step_rope._turn) and multiplies them with the keys. values: soft-max, second multiply, the turn back and the
// rounding of astra_rope._astra_inverse_qdq.
//
// Shapes of one card: 16 heads of 512, 128 window keys (FP16 rows of 512) and 512 picked keys (288 bytes: 512 codes of e2m1, 32 scales of
// e4m3, one a sixteen). Same numbers as v41astra's qk_banks and pv_banks and Triton's _sink_softmax, bit for bit:
//   scores: one FP32 chain a (head, key) over the 512 numbers, four a step, from +0;
//   soft-max: _sink_softmax's own additions (below);
//   values: one FP32 chain a (head, column) over the 640 key slots, four a step, from +0, rounded once to FP16.
//
// mma.m8n8k4 (PTX ISA 9.7.15.4.1): lanes 4 g + 0..3 and 16 + 4 g + 0..3 form group g. A by rows: lane gives row a = (l & 3) + 4 (l >> 4).
// B by columns: the lane gives column a, so a lane can own a key in the first multiply. B by rows: the lane gives row l & 3, columns
// 0..3 (l < 16) or 4..7, so a lane can own a key and four columns in the second. C: rows (l & 1) + (i & 2) + 4 (l >> 4),
// columns (i & 4) + (l & 2) + (i & 1).
#include "../common/door.hpp"
#include "../include/attention_doors.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

namespace {
constexpr int Heads = 16, Dim = 512, Window = 128, Picked = 512, Slots = Window + Picked, Row = 288, Ring = 256, Turned = 64;

struct Step {
  const uint4* q;          // FP16 [tokens, 16, 512], not turned yet
  const float4* angles;    // [tokens, 64]: 32 cosines, 32 sines of the row's position
  const half *ring, *values;  // FP16 [256, 512], [tokens, 512]: the window's keys before and in this step. No ring: the step's rows see none before it
  const uint8_t* hot;      // [groups, 288]
  const int64_t* pos;      // consecutive in what the engine sends; only pos[0] and the row's own are used, as in setup_indices
  const uint8_t* valid;
  const int* topk;         // [tokens, 512]
  const float* sink;
  int tokens, shift, groups;
};
// Which rows a slot of query t reads; -1: none, zeros. As v41astra's setup_indices.
struct Slot {
  int p, start, tokens, limit, oldest;
  bool live;
  __device__ __forceinline__ Slot(const Step& s, int t) : p(int(__ldg(s.pos + t))), start(int(__ldg(s.pos))), tokens(s.tokens), limit((p + 1) >> s.shift), oldest(s.ring ? 0 : start), live(__ldg(reinterpret_cast<const uint8_t*>(s.valid) + t)) {}
  __device__ __forceinline__ int window(int k) const {  // under 256: a row of the ring; from 256 on: row - 256 of this step
    const int at = p - Window + 1 + k;
    return live && at >= oldest && at - start < tokens ? (at >= start ? at - start + Ring : at & (Ring - 1)) : -1;
  }
  __device__ __forceinline__ int picked(int r, int groups) const { return live && r >= 0 && r < limit && r < groups ? r : -1; }
};
__device__ __forceinline__ const uint4* row_of(const Step& s, int id) {
  return reinterpret_cast<const uint4*>(id < Ring ? s.ring + int64_t(id < 0 ? 0 : id) * Dim : s.values + int64_t(id - Ring) * Dim);
}

__device__ __forceinline__ void mma_rc(float (&v)[8], unsigned a, unsigned b, unsigned c, unsigned d) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};"
      : "+f"(v[0]), "+f"(v[1]), "+f"(v[2]), "+f"(v[3]), "+f"(v[4]), "+f"(v[5]), "+f"(v[6]), "+f"(v[7])
      : "r"(a), "r"(b), "r"(c), "r"(d));
}
__device__ __forceinline__ void mma_rr(float (&v)[8], unsigned a, unsigned b, unsigned c, unsigned d) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};"
      : "+f"(v[0]), "+f"(v[1]), "+f"(v[2]), "+f"(v[3]), "+f"(v[4]), "+f"(v[5]), "+f"(v[6]), "+f"(v[7])
      : "r"(a), "r"(b), "r"(c), "r"(d));
}

// Eight e2m1 codes, low nibble first, to eight FP16 numbers times one scale. The high byte of the FP16 number is all there is of a code.
// prmt picks a byte by three bits of a nibble and, where the fourth bit is set, spreads the byte's top bit, which is 0 in both tables:
// so the first pick is the number where the sign is off, else 0; the second, on turned signs, the negative number shifted right by one.
struct Eight { unsigned v[4]; };
__device__ __forceinline__ unsigned times(unsigned h, half2 s) {
  const half2 r = __hmul2(*reinterpret_cast<half2*>(&h), s);
  return *reinterpret_cast<const unsigned*>(&r);
}
__device__ __forceinline__ unsigned prmt(unsigned a, unsigned b, unsigned s) {
  unsigned r;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s));
  return r;
}
__device__ __forceinline__ unsigned signed4(unsigned q, unsigned turned) {
  const unsigned plus = prmt(0x3e3c3800u, 0x46444240u, q);     // 0, .5, 1, 1.5, 2, 3, 4, 6
  const unsigned minus = prmt(0x5f5e5c40u, 0x63626160u, turned);  // (0x80 | the same) >> 1
  return plus + (minus << 1);
}
__device__ __forceinline__ Eight decode(unsigned q, half2 s) {
  const unsigned t = q ^ 0x88888888u, lo = signed4(q, t), hi = signed4(q >> 16, t >> 16);
  Eight e;
  e.v[0] = times(prmt(lo, 0, 0x1404u), s);  // bytes 0, code 0, 0, code 1
  e.v[1] = times(prmt(lo, 0, 0x3424u), s);
  e.v[2] = times(prmt(hi, 0, 0x1404u), s);
  e.v[3] = times(prmt(hi, 0, 0x3424u), s);
  return e;
}
// Four e4m3 scales of a word as FP16: their seven bits are FP16's exponent and mantissa less a factor of 256 (subnormals too). 0x7f, the
// not-a-number of e4m3, does not occur: the store writes finite scales only (kv_pack), and the test asserts it.
struct Scales { half2 even, odd; };  // of bytes 0 and 2, 1 and 3
__device__ __forceinline__ Scales scales(unsigned w) {
  const unsigned e = (w << 7) & 0x3f803f80u, o = (w >> 1) & 0x3f803f80u;
  const half2 k = __halves2half2(__ushort_as_half(0x5c00), __ushort_as_half(0x5c00));
  Scales s;
  s.even = __hmul2(*reinterpret_cast<const half2*>(&e), k);
  s.odd = __hmul2(*reinterpret_cast<const half2*>(&o), k);
  return s;
}
__device__ __forceinline__ half2 pick(const Scales& s, int i) {
  const half2 w = i & 1 ? s.odd : s.even;
  const half h = i & 2 ? __high2half(w) : __low2half(w);
  return __halves2half2(h, h);
}

// ---- first multiply -------------------------------------------------------------------------------------------------------------------
// _turn of eight numbers, four pairs: FP32 products and one FP32 sum, each rounded, then FP16.
__device__ __forceinline__ uint4 turned(uint4 v, float4 c, float4 s, bool back) {
  auto pair = [&](unsigned x, float co, float si) {
    const float2 a = __half22float2(*reinterpret_cast<const half2*>(&x));
    if (back) si = -si;
    const half2 r = __floats2half2_rn(__fsub_rn(__fmul_rn(a.x, co), __fmul_rn(a.y, si)), __fadd_rn(__fmul_rn(a.x, si), __fmul_rn(a.y, co)));
    return *reinterpret_cast<const unsigned*>(&r);
  };
  return make_uint4(pair(v.x, c.x, s.x), pair(v.y, c.y, s.y), pair(v.z, c.z, s.z), pair(v.w, c.w, s.w));
}

// One query a block, four warps: window keys 32 w .. + 32, picked keys 128 w .. + 128 (two rounds of 64). Each stage of the keys is asked for while the one
// before is computed. out: FP32 [rows of this launch, 16, 640]; first: the launch's first query.
template <int R, int Stride = Row>
__global__ void __launch_bounds__(128, R) scores(const Step step, float* __restrict__ out, int first) {
  __shared__ uint4 sq[64][2][8];  // eight numbers, half of the heads, head: turned by the first index so that eight lanes store to all banks
  const int t = first + blockIdx.x, tid = threadIdx.x, l = tid & 31, w = tid >> 5;
#pragma unroll
  for (int i = tid; i < Heads * 64; i += 128) {
    const int h = i >> 6, j = i & 63;
    uint4 v = __ldg(step.q + (int64_t(blockIdx.x) * Heads + h) * 64 + j);
    if (j >= 64 - Turned / 8) {
      const float4* at = step.angles + int64_t(t) * (Turned / 4) + (j - (64 - Turned / 8));
      v = turned(v, __ldg(at), __ldg(at + 8), false);
    }
    sq[j][h >> 3][(h ^ j) & 7] = v;
  }
  const Slot slot(step, t);
  const int a = (l & 3) + ((l >> 4) << 2), g = (l >> 2) & 3;
  const int key = (g << 3) + ((a & 1) | ((a >> 1) & 2) | ((a & 2) << 1));
  const int head = (l & 1) + ((l >> 4) << 2), at = (g << 3) + ((l & 2) << 1);
  float* to = out + (int64_t(blockIdx.x) * Heads + head) * Slots;
  auto put = [&](const float (&v)[2][8], int first) {
#pragma unroll
    for (int hs = 0; hs < 2; hs++)
#pragma unroll
      for (int i = 0; i < 4; i += 2)
        *reinterpret_cast<float4*>(to + (hs * 8 + i) * Slots + first + at) = make_float4(v[hs][i], v[hs][i + 1], v[hs][i + 4], v[hs][i + 5]);
  };
  {  // window keys: a stage is two of the 64 steps of eight numbers
    struct Two { uint4 k[2]; } next[2];
    const int id = slot.window(32 * w + key);
    const uint4* p = row_of(step, id);
    auto fetch = [&](int stage) {
      Two f;
#pragma unroll
      for (int j = 0; j < 2; j++) f.k[j] = id >= 0 ? __ldg(p + 2 * stage + j) : make_uint4(0, 0, 0, 0);
      return f;
    };
    next[0] = fetch(0);
    next[1] = fetch(1);
    __syncthreads();
    float acc[2][8] = {};
#pragma unroll 1
    for (int two = 0; two < 32; two += 2)
#pragma unroll
      for (int i = 0; i < 2; i++) {
        const Two f = next[i];
        if (two + 2 < 32) next[i] = fetch(two + i + 2);
#pragma unroll
        for (int j = 0; j < 2; j++) {
          const int s = 2 * (two + i) + j;
          uint4 u[2];
#pragma unroll
          for (int hs = 0; hs < 2; hs++) u[hs] = sq[s][hs][(a ^ s) & 7];
#pragma unroll
          for (int hs = 0; hs < 2; hs++) mma_rc(acc[hs], u[hs].x, u[hs].y, f.k[j].x, f.k[j].y);
#pragma unroll
          for (int hs = 0; hs < 2; hs++) mma_rc(acc[hs], u[hs].z, u[hs].w, f.k[j].z, f.k[j].w);
        }
      }
    put(acc, 32 * w);
  }
  if constexpr (Stride != Row) {
    if (!step.hot) {
      for (int i = tid; i < Heads * Picked; i += 128)
        out[(blockIdx.x * Heads + i / Picked) * Slots + Window + i % Picked] = 0.f;
      return;
    }
  }
  struct Two { uint4 c[2][2]; unsigned z[2]; } next;
  int id[2][2];
#pragma unroll
  for (int round = 0; round < 2; round++)
#pragma unroll
    for (int n = 0; n < 2; n++) id[round][n] = slot.picked(__ldg(step.topk + int64_t(t) * Picked + 128 * w + 64 * round + 32 * n + key), step.groups);
  auto fetch = [&](int stage, bool second) {  // 64 numbers of each of two keys
    const int from[2] = {second ? id[1][0] : id[0][0], second ? id[1][1] : id[0][1]};
    Two f;
#pragma unroll
    for (int n = 0; n < 2; n++) {
      // A row with its index is four-aligned. Only a packed plane may use vector loads.
      const auto* p = reinterpret_cast<const unsigned*>(step.hot + int64_t(from[n] < 0 ? 0 : from[n]) * Stride);
#pragma unroll
      for (int i = 0; i < 2; i++) {
        const auto* c = p + 4 * (2 * stage + i);
        if (from[n] < 0) f.c[n][i] = {};
        else if constexpr (Stride == Row) f.c[n][i] = __ldg(reinterpret_cast<const uint4*>(c));
        else f.c[n][i] = make_uint4(__ldg(c), __ldg(c + 1), __ldg(c + 2), __ldg(c + 3));
      }
      f.z[n] = __ldg(p + 64 + stage);
    }
    return f;
  };
  next = fetch(0, false);
#pragma unroll 1
  for (int round = 0; round < 2; round++) {
    float acc[2][2][8] = {};
#pragma unroll 1
    for (int stage = 0; stage < 8; stage++) {
      const Two f = next;
      if (stage < 7) next = fetch(stage + 1, round);
      else if (!round) next = fetch(0, true);
      Scales z[2];
#pragma unroll
      for (int n = 0; n < 2; n++) z[n] = scales(f.z[n]);
#pragma unroll
      for (int j = 0; j < 8; j++) {
        const int s = 8 * stage + j;
        Eight k[2];
        uint4 u[2];
#pragma unroll
        for (int hs = 0; hs < 2; hs++) u[hs] = sq[s][hs][(a ^ s) & 7];
#pragma unroll
        for (int n = 0; n < 2; n++) {
          const uint4& x = f.c[n][j >> 2];
          k[n] = decode((j & 3) == 0 ? x.x : (j & 3) == 1 ? x.y : (j & 3) == 2 ? x.z : x.w, pick(z[n], j >> 1));
        }
#pragma unroll
        for (int n = 0; n < 2; n++)
#pragma unroll
          for (int hs = 0; hs < 2; hs++) mma_rc(acc[n][hs], u[hs].x, u[hs].y, k[n].v[0], k[n].v[1]);
#pragma unroll
        for (int n = 0; n < 2; n++)
#pragma unroll
          for (int hs = 0; hs < 2; hs++) mma_rc(acc[n][hs], u[hs].z, u[hs].w, k[n].v[2], k[n].v[3]);
      }
    }
#pragma unroll
    for (int n = 0; n < 2; n++) put(acc[n], Window + 128 * w + 64 * round + 32 * n);
  }
}

// ---- soft-max and second multiply --------------------------------------------------------------------------------------------------
__device__ __forceinline__ float ex2(float x) {
  asm("ex2.approx.f32 %0, %1;" : "=f"(x) : "f"(x));
  return x;
}
__device__ __forceinline__ float over(float a, float b) {
  asm("div.full.f32 %0, %1, %2;" : "=f"(a) : "f"(a), "f"(b));
  return a;
}
__device__ __forceinline__ unsigned two(float a, float b) {
  const half2 h = __halves2half2(__float2half_rn(a), __float2half_rn(b));
  return *reinterpret_cast<const unsigned*>(&h);
}

// _sink_softmax adds a head's 640 numbers so: 80 lanes of eight neighbours, one chain each; 32 lanes of a warp 16, 8, 4, 2, 1 apart; then
// (warp 0 + warp 2) + (warp 1 + warp 3), warp 2 half empty, warp 3 empty. Here a warp does that for two heads at a time in five parts:
// parts 0, 1 are warps 0, 1 of the first head, 2, 3 of the second, and part 4 has both warps 2, sixteen lanes each.
__device__ __forceinline__ void soft(const float* __restrict__ s, const float* __restrict__ sink, const int* id, uint4 (*prob)[2][8], int warp, int l) {
  constexpr float Scale = 0.044194173824159216f, Log2e = 1.4426950408889634f;
#pragma unroll 1
  for (int pair = 2 * warp; pair < 2 * warp + 2; pair++) {
    float e[5][8], top[2] = {-INFINITY, -INFINITY};
    int head[5], col[5];
#pragma unroll
    for (int p = 0; p < 5; p++) {
      head[p] = 2 * pair + (p < 4 ? p >> 1 : l >> 4);
      col[p] = p < 4 ? 32 * (p & 1) + l : 64 + (l & 15);
      const float4* from = reinterpret_cast<const float4*>(s + head[p] * Slots) + 2 * col[p];
      const int4* dead = reinterpret_cast<const int4*>(id) + 2 * col[p];
#pragma unroll
      for (int i = 0; i < 2; i++) {
        const float4 v = __ldg(from + i);
        const int4 d = dead[i];
        e[p][4 * i] = d.x < 0 ? -INFINITY : v.x * Scale;
        e[p][4 * i + 1] = d.y < 0 ? -INFINITY : v.y * Scale;
        e[p][4 * i + 2] = d.z < 0 ? -INFINITY : v.z * Scale;
        e[p][4 * i + 3] = d.w < 0 ? -INFINITY : v.w * Scale;
      }
    }
#pragma unroll
    for (int p = 0; p < 5; p++) {
      float m = e[p][0];
#pragma unroll
      for (int i = 1; i < 8; i++) m = fmaxf(m, e[p][i]);
      if (p < 4) top[p >> 1] = fmaxf(top[p >> 1], m);
      else if (l < 16) top[0] = fmaxf(top[0], m);
      else top[1] = fmaxf(top[1], m);
    }
    float all[2], part[5];
#pragma unroll
    for (int h = 0; h < 2; h++) {
#pragma unroll
      for (int d = 16; d; d >>= 1) top[h] = fmaxf(top[h], __shfl_xor_sync(~0u, top[h], d));
      top[h] = fmaxf(top[h], __ldg(sink + 2 * pair + h));
    }
#pragma unroll
    for (int p = 0; p < 5; p++) {
      const float m = p < 4 ? top[p >> 1] : l < 16 ? top[0] : top[1];
#pragma unroll
      for (int i = 0; i < 8; i++) e[p][i] = ex2((e[p][i] - m) * Log2e);
      part[p] = e[p][0];
#pragma unroll
      for (int i = 1; i < 8; i++) part[p] = part[p] + e[p][i];
#pragma unroll
      for (int d = p < 4 ? 16 : 8; d; d >>= 1) part[p] = part[p] + __shfl_xor_sync(~0u, part[p], d);
    }
#pragma unroll
    for (int h = 0; h < 2; h++) {
      const float half = __shfl_sync(~0u, part[4], 16 * h);
      all[h] = (part[2 * h] + half) + part[2 * h + 1];
      all[h] = all[h] + ex2((__ldg(sink + 2 * pair + h) - top[h]) * Log2e);
    }
#pragma unroll
    for (int p = 0; p < 5; p++) {
      const float d = p < 4 ? all[p >> 1] : l < 16 ? all[0] : all[1];
#pragma unroll
      for (int i = 0; i < 8; i++) e[p][i] = over(e[p][i], d);
      prob[col[p]][head[p] >> 3][(head[p] ^ col[p]) & 7] = make_uint4(two(e[p][0], e[p][1]), two(e[p][2], e[p][3]), two(e[p][4], e[p][5]), two(e[p][6], e[p][7]));
    }
  }
}

// The rounding of _astra_inverse_qdq: to four bits of e4m3 on a power of two taken from the greatest of a row's 128 numbers.
__device__ __forceinline__ float nearest(float x, int least) {
  const int bits = __float_as_int(fabsf(x)) & 0x7F800000;
  const float bias = __int_as_float((bits > least ? bits : least) + (20 << 23));
  const float near = __fsub_rn(__fadd_rn(fabsf(x), bias), bias);
  return __int_as_float(__float_as_int(near) | (__float_as_int(x) & int(0x80000000)));
}

// One query a block. Warp w: columns 128 w .. + 128 of all heads. A lane holds sixteen neighbouring columns of two keys of every eight.
template <int R, bool Published = false, int Stride = Row>
__global__ void __launch_bounds__(128, R)
    values(const Step step, const float* __restrict__ s, half* __restrict__ out, int first) {
  __shared__ uint4 prob[Slots / 8][2][8];  // eight keys, half of the heads, head: turned by the first index so that a warp's stores meet few banks
  __shared__ __align__(16) int id[Slots];
  const int t = first + blockIdx.x, tid = threadIdx.x, l = tid & 31, w = tid >> 5;
  {
    const Slot slot(step, t);
    id[tid] = slot.window(tid);
#pragma unroll
    for (int i = tid; i < Picked; i += 128) id[Window + i] = (Stride != Row && !step.topk) ? -1 : slot.picked(__ldg(step.topk + int64_t(t) * Picked + i), step.groups);
  }
  __syncthreads();
  soft(s + int64_t(blockIdx.x) * Heads * Slots, step.sink, id, prob, w, l);
  __syncthreads();
  const int a = (l & 3) + ((l >> 4) << 2), side = ((l >> 2) & 3) + ((l >> 4) << 2);  // side: which sixteen of the warp's 128 columns
  float acc[4][2][8] = {};
  auto multiply = [&](const uint4 (&u)[2], int half, const unsigned (&v)[8]) {
#pragma unroll
    for (int n = 0; n < 4; n++)
#pragma unroll
      for (int hs = 0; hs < 2; hs++) mma_rr(acc[n][hs], half ? u[hs].z : u[hs].x, half ? u[hs].w : u[hs].y, v[2 * n], v[2 * n + 1]);
  };
  {  // window keys
    struct Two { uint4 v[2][2]; } next;
    auto fetch = [&](int at) {
      Two f;
#pragma unroll
      for (int k = 0; k < 2; k++) {
        const int r = id[8 * at + 4 * k + (l & 3)];
        const uint4* p = row_of(step, r) + 16 * w + 2 * side;
#pragma unroll
        for (int i = 0; i < 2; i++) f.v[k][i] = r >= 0 ? __ldg(p + i) : make_uint4(0, 0, 0, 0);
      }
      return f;
    };
    next = fetch(0);
#pragma unroll 1
    for (int at = 0; at < Window / 8; at++) {
      const Two f = next;
      if (at + 1 < Window / 8) next = fetch(at + 1);
      uint4 u[2];
#pragma unroll
      for (int hs = 0; hs < 2; hs++) u[hs] = prob[at][hs][(a ^ at) & 7];
#pragma unroll
      for (int k = 0; k < 2; k++) {
        const unsigned v[8] = {f.v[k][0].x, f.v[k][0].y, f.v[k][0].z, f.v[k][0].w, f.v[k][1].x, f.v[k][1].y, f.v[k][1].z, f.v[k][1].w};
        multiply(u, k, v);
      }
    }
  }
  if (Stride == Row || step.hot) {  // picked keys
    struct Two { uint2 q[2]; unsigned s[2]; } next[2];
    auto fetch = [&](int eight) {
      Two f;
#pragma unroll
      for (int k = 0; k < 2; k++) {
        const int r = id[8 * eight + 4 * k + (l & 3)];
        const uint8_t* p = step.hot + int64_t(r < 0 ? 0 : r) * Stride;
        const auto* word = reinterpret_cast<const unsigned*>(p) + 2 * (8 * w + side);
        if constexpr (Stride == Row) f.q[k] = __ldg(reinterpret_cast<const uint2*>(word));
        else f.q[k] = make_uint2(__ldg(word), __ldg(word + 1));
        f.s[k] = __ldg(p + 256 + 8 * w + side);
        if (r < 0) f.q[k] = make_uint2(0, 0);
      }
      return f;
    };
    constexpr int First = Window / 8, Last = Slots / 8;
    next[0] = fetch(First);
    next[1] = fetch(First + 1);
#pragma unroll 1
    for (int at = First; at < Last; at += 2) {
#pragma unroll
      for (int i = 0; i < 2; i++) {
        const int eight = at + i;
        const Two f = next[i];
        if (at + 2 < Last) next[i] = fetch(eight + 2);
        uint4 u[2];
#pragma unroll
        for (int hs = 0; hs < 2; hs++) u[hs] = prob[eight][hs][(a ^ eight) & 7];
#pragma unroll
        for (int k = 0; k < 2; k++) {
          const half2 z = __hmul2(__halves2half2(__ushort_as_half((f.s[k] & 127) << 7), __ushort_as_half((f.s[k] & 127) << 7)),
                                  __halves2half2(__ushort_as_half(0x5c00), __ushort_as_half(0x5c00)));
          const Eight x = decode(f.q[k].x, z), y = decode(f.q[k].y, z);
          const unsigned v[8] = {x.v[0], x.v[1], x.v[2], x.v[3], y.v[0], y.v[1], y.v[2], y.v[3]};
          multiply(u, k, v);
        }
      }
    }
  }
  // A lane has rows (l & 1) + 4 (l >> 4) and + 2, and of each four columns the two from l & 2 on. FP16 first, then the last 64 columns turn back, then
  // the rounding; then it gives its neighbour l ^ 2 half of them, and each stores eight neighbouring columns: the 32 lanes of a store fill whole lines.
  half* to = out + int64_t(blockIdx.x) * Heads * Dim + 128 * w;
  const int row = (l & 1) + ((l >> 4) << 2), group = (l >> 2) & 3, mine = l & 2;
  float cosine[4], sine[4];
  if (w == 3) {
    const float* at = reinterpret_cast<const float*>(step.angles) + int64_t(t) * Turned + 8 * group + (mine >> 1);
#pragma unroll
    for (int n = 0; n < 4; n++) cosine[n] = __ldg(at + 2 * n), sine[n] = -__ldg(at + 32 + 2 * n);
  }
#pragma unroll
  for (int hs = 0; hs < 2; hs++)
#pragma unroll
    for (int r = 0; r < 4; r += 2) {
      float2 v[2][4];
      // c separates columns 0..63 and 64..127. For a 32-wide scale,
      // exchange within the two adjacent 16-column groups only.
      constexpr int Parts = Published ? 2 : 1;
      float peak[Parts];
#pragma unroll
      for (int i = 0; i < Parts; ++i) peak[i] = 1.0e-4f;
#pragma unroll
      for (int c = 0; c < 2; c++)
#pragma unroll
        for (int n = 0; n < 4; n++) {
          v[c][n] = __half22float2(__floats2half2_rn(acc[n][hs][r + 4 * c], acc[n][hs][r + 4 * c + 1]));
          if (c == 1 && w == 3) {
            const float x = v[c][n].x, y = v[c][n].y;
            v[c][n] = __half22float2(__floats2half2_rn(__fsub_rn(__fmul_rn(x, cosine[n]), __fmul_rn(y, sine[n])), __fadd_rn(__fmul_rn(x, sine[n]), __fmul_rn(y, cosine[n]))));
          }
          float& most = peak[Published ? c : 0];
          most = fmaxf(most, fmaxf(fabsf(v[c][n].x), fabsf(v[c][n].y)));
        }
      int exponent[Parts];
#pragma unroll
      for (int i = 0; i < Parts; ++i) {
        float most = peak[i];
#pragma unroll
        for (int d = 2; d < (Published ? 8 : 16); d <<= 1) most = fmaxf(most, __shfl_xor_sync(~0u, most, d));
        exponent[i] = ((__float_as_int(most * (1.0f / 448.0f)) + 0x7FFFFF) & 0x7F800000) - (6 << 23);
      }
#pragma unroll
      for (int c = 0; c < 2; c++) {
        const int least = exponent[Published ? c : 0];
        unsigned x[4], y[2];
#pragma unroll
        for (int n = 0; n < 4; n++) x[n] = two(nearest(v[c][n].x, least), nearest(v[c][n].y, least));
#pragma unroll
        for (int n = 0; n < 2; n++) y[n] = __shfl_xor_sync(~0u, mine ? x[n] : x[n + 2], 2);
        *reinterpret_cast<uint4*>(to + (8 * hs + row + r) * Dim + 16 * (group + 4 * c) + (mine << 2)) = mine ? make_uint4(y[0], x[2], y[1], x[3]) : make_uint4(x[0], y[0], x[1], y[1]);
      }
    }
}
}  // namespace

namespace {
// The two projections share an input matrix. Separate them before the two
// norms, and calculate the angles for the whole pass from its actual start.
__global__ void stamp(attention_latent_prompt_split_t a) {
  const int row = blockIdx.x, t = threadIdx.x;
  if (a.joined && t < 224) {
    const uint4 x = static_cast<const uint4*>(a.joined)[row * 224 + t];
    if (t < 160) static_cast<uint4*>(a.query)[row * 160 + t] = x;
    else static_cast<uint4*>(a.keys)[row * 64 + t - 160] = x;
  }
  if (t < 32) {
    const int pos = static_cast<const int*>(a.meta)[1] + a.first + row;
    if (!t) {
      static_cast<uint64_t*>(a.positions)[row] = pos;
      static_cast<uint8_t*>(a.valid)[row] = 1;
    }
    float theta = pos * powf(a.indexed ? 160000.f : 10000.f, -t / 32.f);
    if (a.indexed) theta *= 1.f - .9375f * fminf(1.f, fmaxf(0.f, (t - 15) * .1f));
    float* turn = static_cast<float*>(a.angles) + 64 * row;
    sincosf(theta, turn + 32 + t, turn + t);
  }
}

// A warp copies one key. Its start in the interleaved table can be
// four, eight or twelve bytes off a vector boundary. The destination
// is vector aligned for all the queries that will share the key.
__global__ void gather_hot(attention_latent_prompt_hot_t a) {
  const int row = blockIdx.x * 8 + threadIdx.x / 32;
  if (row >= min(a.groups, (static_cast<const int*>(a.meta)[1] + a.rows) / a.ratio)) return;
  const auto* p = static_cast<const unsigned*>(a.cache) + row * (356 / 4);
  auto* q = static_cast<unsigned*>(a.output) + row * (Row / 4);
#pragma unroll
  for (int i = threadIdx.x % 32; i < Row / 4; i += 32) q[i] = __ldg(p + i);
}

// Each of the last 256 consecutive rows owns a different slot. Publish only
// after all scores and values have read the old window.
__global__ void publish(attention_latent_publish_t a) {
  const int row = a.rows - 1 - int(blockIdx.x);
  const int place = static_cast<const uint64_t*>(a.positions)[row] & (Ring - 1);
  static_cast<uint4*>(a.ring)[place * 64 + threadIdx.x] =
      static_cast<const uint4*>(a.window)[row * 64 + threadIdx.x];
}

template <class T>
Step inputs(const T& d, const void* q, const void* sink) {
  return {static_cast<const uint4*>(q), static_cast<const float4*>(d.angles),
          static_cast<const half*>(d.ring), static_cast<const half*>(d.window),
          static_cast<const uint8_t*>(d.cache), static_cast<const int64_t*>(d.positions),
          static_cast<const uint8_t*>(d.valid), static_cast<const int*>(d.chosen),
          static_cast<const float*>(sink), d.rows, d.ratio - 1, d.groups};
}
}  // namespace

static honeypot::Kernels ready(scores<4>, values<4>, values<4,true>, publish, stamp, gather_hot, scores<4,356>, values<4,false,356>);

int32_t attention_latent_scores(const attention_latent_scores_t* d, void* queue) {
  scores<4><<<d->rows, 128, 0, static_cast<cudaStream_t>(queue)>>>(
      inputs(*d, d->query, nullptr), static_cast<float*>(d->scores), 0);
  return honeypot::answer(__func__, cudaGetLastError());
}

int32_t attention_latent_values(const attention_latent_values_t* d, void* queue) {
  values<4><<<d->rows, 128, 0, static_cast<cudaStream_t>(queue)>>>(
      inputs(*d, nullptr, d->sink), static_cast<const float*>(d->scores), static_cast<half*>(d->output), 0);
  return honeypot::answer(__func__, cudaGetLastError());
}

int32_t attention_latent_values32(const attention_latent_values32_t* d, void* queue) {
  values<4,true><<<d->rows, 128, 0, static_cast<cudaStream_t>(queue)>>>(
      inputs(*d, nullptr, d->sink), static_cast<const float*>(d->scores), static_cast<half*>(d->output), 0);
  return honeypot::answer(__func__, cudaGetLastError());
}

int32_t attention_latent_publish(const attention_latent_publish_t* d, void* queue) {
  return honeypot::launch(__func__, publish, d->rows < Ring ? d->rows : Ring, 64, *d, queue);
}

int32_t attention_latent_prompt_hot(const attention_latent_prompt_hot_t* d, void* queue) {
  return honeypot::launch(__func__, gather_hot, (d->groups + 7) / 8, 256, *d, queue);
}

int32_t attention_latent_prompt_split(const attention_latent_prompt_split_t* d, void* queue) {
  if (d->first + d->rows > 4092) return honeypot::refuse(__func__, "projection extends beyond the prompt");
  return honeypot::launch(__func__, stamp, d->rows, 224, *d, queue);
}

int32_t attention_latent_prompt_read(const attention_latent_prompt_read_t* d, void* queue) {
  if (bool(d->cache) != bool(d->chosen)) return honeypot::refuse(__func__, "expected cache and picks together");
  if (d->keep > d->rows) return honeypot::refuse(__func__, "query suffix longer than window");
  const int first = d->rows - d->keep;
  const auto stream = static_cast<cudaStream_t>(queue);
  const auto step = inputs(*d, d->query, d->sink);
  scores<4,356><<<d->keep, 128, 0, stream>>>(step, static_cast<float*>(d->scores), first);
  if (int err = honeypot::answer(__func__, cudaGetLastError())) return err;
  values<4,false,356><<<d->keep, 128, 0, stream>>>(step, static_cast<const float*>(d->scores), static_cast<half*>(d->output), first);
  return honeypot::answer(__func__, cudaGetLastError());
}

int32_t attention_latent_prompt_clock(const attention_latent_prompt_clock_t* d, void* queue) {
  attention_latent_prompt_split_t a{};
  a.rows = d->rows;
  a.indexed = d->indexed;
  a.meta = d->meta;
  a.positions = d->positions;
  a.valid = d->valid;
  a.angles = d->angles;
  return honeypot::launch(__func__, stamp, a.rows, 32, a, queue);
}
