// SPDX-License-Identifier: Apache-2.0
// Query projection and norm for up to eight rows, bit-identical to attention/latent_split.cu.
#include "../common/door.hpp"
#include "../include/attention_doors.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "latent_dmv.cuh"

namespace {
constexpr int Rows = 8, Wide = 1792, Query = 1280, Deep = 5120, Groups = Deep / 128, Chains = 4;
constexpr int Cards = 4, Tiles = Wide / 32, Share = Tiles / Cards, Senders = 4 * Share;  // 56 sender blocks (8 cols = 1 packet each)
constexpr int Pack = 8, Slots = Wide / Pack;
constexpr int Pitch = 17, Relay = Groups / Chains;  // 10 warps per block, all 4 chains inside each warp
constexpr int Threads = 32 * Relay, Normers = 64;
constexpr unsigned Empty = 0x7f7f7f7fu;

struct Args {
  unsigned* status;
  uint4* box[Cards];  // [8, 224]
  int rank, rows;
  const uint4* x;     // FP16 [8, 5120]
  XSeg s[2];          // wq_a, wkv
  const float* norm;  // [1280]
  half *query, *key;  // [8, 1280], [8, 512]
};

__device__ __forceinline__ void send(uint4* dst, uint4 value) {
  asm volatile("st.volatile.global.v4.b32 [%0], {%1,%2,%3,%4};"
               : : "l"(dst), "r"(value.x), "r"(value.y), "r"(value.z), "r"(value.w) : "memory");
}
__device__ __forceinline__ uint4 get(const uint4* src) {
  uint4 value;
  asm volatile("ld.volatile.global.v4.b32 {%0,%1,%2,%3}, [%4];"
               : "=r"(value.x), "=r"(value.y), "=r"(value.z), "=r"(value.w) : "l"(src) : "memory");
  return value;
}
__device__ __forceinline__ unsigned escape(unsigned word) { return word ^ (__vcmpeq2(word, Empty) & 0x017f017fu); }
__device__ __forceinline__ unsigned missing(uint4 w) {
  return __vcmpeq2(w.x, Empty) | __vcmpeq2(w.y, Empty) | __vcmpeq2(w.z, Empty) | __vcmpeq2(w.w, Empty);
}

__device__ __forceinline__ void weights_of(const uint4 (&code)[2], uint32_t scale, uint32_t (&w)[16]) {
  const half2 by = x_lo2(scale), bias = x_h2(0x64806480u);
#pragma unroll
  for (int c = 0; c < 8; ++c) {
    const uint32_t v = x_word(code[c >> 2], c & 3) ^ 0x80808080u;
    w[2 * c] = x_u32(__hmul2(__hsub2(x_h2(__byte_perm(v, 0x64646464u, 0x4140)), bias), by));
    w[2 * c + 1] = x_u32(__hmul2(__hsub2(x_h2(__byte_perm(v, 0x64646464u, 0x4342)), bias), by));
  }
}

__device__ __forceinline__ void arrive(int which, int threads) { asm volatile("bar.arrive %0, %1;" :: "r"(which), "r"(threads) : "memory"); }
__device__ __forceinline__ void meet(int which, int threads) { asm volatile("bar.sync %0, %1;" :: "r"(which), "r"(threads) : "memory"); }

struct Hall {
  uint4 in[Relay][Chains][Rows * Pitch];  // 87,040 bytes
  float4 sums[2][32];                     // 1,024 bytes
  float2 part[Chains][4][8];              // 1,024 bytes
};
static_assert(sizeof(Hall) <= (96 << 10));

template<bool Solo=false>
__device__ __forceinline__ void multiply(const Args& a, Hall& hall) {
  const int tile = a.rank * Share + (blockIdx.x >> 2), q = blockIdx.x & 3;
  const XSeg& sg = a.s[tile >= Query / 32];
  const int t = tile - sg.tile0, turn = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int chain = (lane >> 2) & 3, from = (lane & 3) + 4 * q + (lane & 16), row = (lane & 3) + (lane >> 4) * 4;
  if (turn > 1) meet(Relay - 1 + turn / 2, 128);
  constexpr int Each = Chains * Rows * 16 / 32;  // 16 uint4/lane
  uint4 x[Each], code[4][2];
#pragma unroll
  for (int k = 0; k < Each; ++k) {
    const int i = k * 32 + lane, c = i >> 7, r = (i & 127) >> 4;
    x[k] = __ldg(a.x + (r >= a.rows ? 0 : r) * (Deep / 8) + (c + Chains * turn) * 16 + (i & 15));
  }
  const size_t group = size_t(t) * Groups + chain + Chains * turn;
  const uint4 scale = __ldcs(sg.scale + group * 32 + from);
#pragma unroll
  for (int i = 0; i < 8; ++i) code[i / 2][i % 2] = __ldcs(sg.codes + (group * 8 + i) * 32 + from);
  if (turn < Relay - 2) arrive(Relay + turn / 2, 128);
  uint4* const own = hall.in[turn][0];
#pragma unroll
  for (int k = 0; k < Each; ++k) {
    const int i = k * 32 + lane;
    own[(i >> 7) * Rows * Pitch + ((i & 127) >> 4) * Pitch + (i & 15)] = x[k];
  }
  __syncwarp();
  uint32_t w[4][16];
#pragma unroll
  for (int st = 0; st < 4; ++st) weights_of(code[st], x_word(scale, st), w[st]);
  const uint4* const in = own + chain * Rows * Pitch + row * Pitch;
  float4* const sums = hall.sums[0] + lane;
  float acc[8] = {};
  do {
    if (turn) {
      meet(turn, 64);
      const float4 v[2] = {sums[0], sums[32]};
      acc[0] = v[0].x, acc[1] = v[0].y, acc[2] = v[0].z, acc[3] = v[0].w, acc[4] = v[1].x, acc[5] = v[1].y, acc[6] = v[1].z, acc[7] = v[1].w;
    }
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const uint4 v = in[i];
      const uint32_t* const b = w[i / 4] + i % 4 * 4;
      x_mma(acc, v.x, v.y, b[0], b[1]);
      x_mma(acc, v.z, v.w, b[2], b[3]);
    }
  } while (a.rank >= Cards);
  if (turn + 1 < Relay) {
    sums[0] = make_float4(acc[0], acc[1], acc[2], acc[3]), sums[32] = make_float4(acc[4], acc[5], acc[6], acc[7]);
    return arrive(turn + 1, 64);
  }
  const int at = (lane & 3) + (lane >> 4) * 4;
#pragma unroll
  for (int j = 0; j < 4; ++j) hall.part[chain][j][at] = make_float2(acc[2 * j], acc[2 * j + 1]);
  __syncwarp();
  if (lane < Rows) {
    const int m = lane, base_at = (m & 1) + (m >> 2) * 4, base_j = (m >> 1) & 1;
    half2 v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int j = base_j + 2 * (i >> 1), a_idx = base_at + 2 * (i & 1);
      float2 sum{};
#pragma unroll
      for (int z = 0; z < Chains; ++z) {
        const float2 part = hall.part[z][j][a_idx];
        sum.x += part.x, sum.y += part.y;
      }
      v[i] = __floats2half2_rn(sum.x, sum.y);
    }
    const uint4 bits = *reinterpret_cast<const uint4*>(v);
    const uint4 value = make_uint4(escape(bits.x), escape(bits.y), escape(bits.z), escape(bits.w));
#pragma unroll
    for (int r = 0; r < (Solo ? 1 : Cards); ++r) send(a.box[r] + m * Slots + tile * 4 + q, value);
  }
}

struct Row {
  float sum[2];
};
__device__ __forceinline__ void collect(const Args& a, Row& s, int row) {
  const int t = threadIdx.x;
  if (t >= Normers) return;
  constexpr int Own = 4;
  const auto place = [&](int i) { return t + (i == 0 ? 0 : i == 1 ? 2 * Normers : i == 2 ? Normers : Query / Pack); };
  const auto there = [&](int i) { return i != 1 || t < Query / Pack - 2 * Normers; };
  uint4 weight[3][2] = {}, value[Own];
#pragma unroll
  for (int i = 0; i < 3; ++i)
    if (there(i)) {
      const uint4* from = reinterpret_cast<const uint4*>(a.norm) + 2 * place(i);
      weight[i][0] = __ldg(from), weight[i][1] = __ldg(from + 1);
    }
  uint4* const slots = a.box[a.rank] + row * Slots;
  const auto start = clock64();
#pragma unroll 1
  for (int last = 0; last < 2; ++last) {
    while (true) {
      unsigned pending = 0;
#pragma unroll
      for (int i = 0; i < Own; ++i) value[i] = get(slots + place(there(i) ? i : 0));
#pragma unroll
      for (int i = 0; i < Own; ++i) pending |= missing(value[i]);
      if (!pending || !last) break;
      if (clock64() - start > 46000000000ll) {
        atomicCAS(a.status, 0u, 20u);
#pragma unroll
        for (int i = 0; i < Own; ++i) value[i] = make_uint4(0, 0, 0, 0);
        break;
      }
    }
    if (last) {
#pragma unroll
      for (int i = 0; i < Own; ++i)
        if (there(i)) send(slots + place(i), make_uint4(Empty, Empty, Empty, Empty));
      reinterpret_cast<uint4*>(a.key + row * (Wide - Query))[t] = value[3];
    }
    float sum = 0.f, first = 0.f;
#pragma unroll
    for (int i = 0; i < 3; ++i) {
      if (i == 2) first = sum, sum = 0.f;
      if (!there(i)) continue;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 v = __half22float2(reinterpret_cast<const half2*>(&value[i])[j]);
        sum = __fadd_rn(__fadd_rn(sum, __fmul_rn(v.x, v.x)), __fmul_rn(v.y, v.y));
      }
    }
#pragma unroll 1
    for (int step = 16; step; step /= 2) {
      first = __fadd_rn(first, __shfl_xor_sync(0xffffffffu, first, step));
      sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffffu, sum, step));
    }
    if (t % 32 == 0) s.sum[t / 32] = __fadd_rn(first, sum);
    meet(1, Normers);
    float mean, scale;
    asm("div.full.f32 %0,%1,%2;" : "=f"(mean) : "f"(__fadd_rn(s.sum[0], s.sum[1])), "f"(float(Query)));
    asm("rsqrt.approx.ftz.f32 %0,%1;" : "=f"(scale) : "f"(__fadd_rn(mean, 1.0e-20f)));
#pragma unroll
    for (int i = 0; i < 3; ++i)
      if (there(i)) {
        const uint4 w = value[i], by[2] = {weight[i][0], weight[i][1]};
        half2 out[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float2 v = __half22float2(reinterpret_cast<const half2*>(&w)[j]), n = reinterpret_cast<const float2*>(by)[j];
          out[j] = __floats2half2_rn(__fmul_rn(__fmul_rn(scale, v.x), n.x), __fmul_rn(__fmul_rn(scale, v.y), n.y));
        }
        if (last) reinterpret_cast<uint4*>(a.query + row * Query)[place(i)] = *reinterpret_cast<const uint4*>(out);
      }
  }
}

__global__ void __launch_bounds__(Threads) slim_split8_kernel(const __grid_constant__ Args a) {
  extern __shared__ __align__(16) uint8_t shared[];
  if (blockIdx.x < Senders)
    multiply(a, *reinterpret_cast<Hall*>(shared));
  else
    collect(a, *reinterpret_cast<Row*>(shared), blockIdx.x - Senders);
}

__global__ void __launch_bounds__(Threads) project8_all(const __grid_constant__ Args a) {
  extern __shared__ __align__(16) uint8_t shared[];
  multiply<true>(a, *reinterpret_cast<Hall*>(shared));
}
__global__ void gather8_all(const __grid_constant__ Args a) {
  __shared__ Row s;
  collect(a, s, blockIdx.x);
}
}  // namespace

static honeypot::Kernels ready(sizeof(Hall), slim_split8_kernel, project8_all), gathered(gather8_all);

template<class Door>
static void inputs(Args& a, const Door* d) {
  a.status = static_cast<unsigned*>(d->status);
  a.x = static_cast<const uint4*>(d->hidden);
  a.s[0].codes = static_cast<const uint4*>(d->qa);
  a.s[0].scale = static_cast<const uint4*>(d->qa_scale);
  a.s[1].codes = static_cast<const uint4*>(d->kv);
  a.s[1].scale = static_cast<const uint4*>(d->kv_scale);
  a.s[1].tile0 = Query / 32;
  a.norm = static_cast<const float*>(d->norm);
  a.query = static_cast<half*>(d->low);
  a.key = static_cast<half*>(d->raw);
}
int32_t attention_eight_solo(const attention_eight_solo_t* d, void* queue) {
  Args a{};
  a.rows = d->rows;
  a.box[0] = static_cast<uint4*>(d->work);
  inputs(a, d);
  if (int e = honeypot::launch(__func__, project8_all, Cards * Senders, Threads, a, queue)) return e;
  return honeypot::launch(__func__, gather8_all, Rows, Normers, a, queue);
}
int32_t attention_eight_split(const attention_eight_split_t* d, void* queue) {
  if (unsigned(d->rank) >= Cards) return honeypot::refuse(__func__, "rank outside the four-card board");
  Args a{};
  a.rank = d->rank;
  a.rows = d->rows;
  a.box[0] = static_cast<uint4*>(d->box0);
  a.box[1] = static_cast<uint4*>(d->box1);
  a.box[2] = static_cast<uint4*>(d->box2);
  a.box[3] = static_cast<uint4*>(d->box3);
  inputs(a, d);
  return honeypot::launch_together(__func__, slim_split8_kernel, Senders + Rows, Threads, a, queue);
}
