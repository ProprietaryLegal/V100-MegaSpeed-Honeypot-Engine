// SPDX-License-Identifier: Apache-2.0
// PLI Labs' twelve-card build e1bc3acc3a2a355b, v41keys6/keys6.cu. Changed for Honeypot.
// VLLM_V41_KEYS6: what a layer that owns keys stores of a round's six rows, in two launches: its compressed rows and
// its index keys, packed, and for a layer of one key for two tokens the unfinished pair.
//
// It stands for eighteen: x to FP32 twice, wkv and wgate (cuBLAS, each with its sum of splits), _begin, _pool_c2, wk,
// _short_rms, two turns by the group's position, _insert_packed and _insert_c. The same bytes: every sum keeps its
// order, found from the library's answers on one card:
//
//   wkv, wgate   FP32: K 5120 in 20 splits of 256; a split has four chains, chain c the places 8c .. 8c + 7 of every
//                32, one FMA after the other; (c0 + c1) + (c2 + c3); the splits in line
//   wkv alone    a layer of one key a token, FP16: 20 splits of 256, each a chain of tensor-core steps of 4; the splits
//                in line in FP32 (under the server's setting; without it each is rounded to FP16 first)
//   wk           K 512, FP32: lane c has the places c + 16 i; i 0..15 and i 16..31 a chain each, then their sum; the
//                sixteen lanes in line
//   the norms    Triton's sum of 512 or 128 squares over four warps
//
// keys6_multiply: wkv and wgate hold BF16 values, so they are read as such, 10.5 MB in place of 21.
// keys6_store: eight blocks a row. Each makes the row's 512 compressed values and sixteen of its key's 128; one of them
// keeps the unfinished pair, one packs the compressed row, and the one that finishes last norms, turns and packs the key.
// No block waits for another.
#include "../common/door.hpp"
#include "../include/attention_doors.h"
#include <cooperative_groups.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "latent_chain.cuh"

namespace {
constexpr int Rows = 6, Deep = 5120, Wide = 512, Key = 128, Turn = 64;
constexpr int Splits = 20, Part = Deep / Splits, Chains = 4, Run = 8, Rounds = Part / (Chains * Run);
constexpr int Halves = 2, Half = Splits / Halves, Outputs = 16, Lanes = 8, Each = Outputs / Lanes;  // a block of keys6_multiply
constexpr int PairThreads = Half * Chains * Lanes, Ahead = 6, FuseAhead = 3;
constexpr int Room = Rows * Half * Part + Splits * Outputs * Rows;  // FP32 values of its shared memory
constexpr int FuseRoom = (Rows * Half * Part) / 2 + Splits * Outputs * Rows;  // half-staged x + FP32 sums (38,400 B)
constexpr int FuseRoom8 = (8 * Half * Part) / 2 + Splits * Outputs * 8;        // 8-row two-tile form (51,200 B dynamic smem)
constexpr int Columns = 8, OneThreads = Splits * 8;  // a block of keys6_multiply_one
constexpr int Blocks = 8, Threads = 128, Mine = Key / Blocks;  // of keys6_store, a row's
constexpr int CompressedRow = 288, IndexRow = 68;

struct alignas(16) Work {
  float made[Rows][2 * Wide];  // wkv's rows, then wgate's
  half key[Rows][Key];         // wk's, before the norm
  int count[Rows];             // blocks of a row that have written theirs; 0 between launches
};
struct Multiply {
  int rows;
  const half* x;     // [6, 5120]
  const uint4* pack; // v41keys6_bind.pack_pair
  const half* one;   // [512, 5120], a layer of one key a token
  Work* work;
};
struct Store {
  int rows;
  Work* work;
  const int64_t* positions;    // [6]
  const uint8_t* valid;        // [6]
  const float *angles;         // [7, 64], the turn at each of the step's positions, then at the one before the first
  const float *norm, *key_norm;  // [512], [128]
  const float4* wk;            // v41keys6_bind.pack_key
  const float* partial;
  float* candidates;  // [2, 512], [7, 2, 512]; null for a layer of one key a token
  int64_t *metadata;           // [3]
  const int64_t* position;     // [1]
  uint8_t *index, *hot;  // [groups, 68], [groups, 288]
  half *compact, *turned;      // [6, 512], [6, 128]
  int ring, ratio;
  unsigned* status;
};

__global__ void __launch_bounds__(PairThreads) keys6_multiply(const __grid_constant__ Multiply a) {
  extern __shared__ __align__(16) float room[];
  float* const x = room;                                // [6][2560], a half of K at a time
  float* const sums = room + Rows * Half * Part;        // [20][8 lanes][2][6]
  const int tid = threadIdx.x, lane = tid & 31, split = tid >> 5, c = lane >> 3, o = lane & 7;
  const uint4* from = a.pack + blockIdx.x * (Halves * Rounds * Each * PairThreads) + tid;
  uint4 w[Ahead][Each];
#pragma unroll
  for (int i = 0; i < Ahead; ++i)
#pragma unroll
    for (int j = 0; j < Each; ++j) w[i][j] = __ldg(from + (i * Each + j) * PairThreads);
  float acc[Each][Rows];
#pragma unroll 1
  for (int step = 0; step < Halves * Rounds; ++step) {
    const int t = step % Rounds, half_of = step / Rounds;
    if (t == 0) {
      __syncthreads();
#pragma unroll
      for (int r = 0; r < Rows; ++r) {
        const uint4 v = __ldg(reinterpret_cast<const uint4*>(a.x + min(int(blockIdx.y) * Rows + r, a.rows - 1) * Deep + half_of * Half * Part) + tid);
        const half2* h = reinterpret_cast<const half2*>(&v);
        float4* to = reinterpret_cast<float4*>(x + r * Half * Part) + 2 * tid;
        const float2 p = __half22float2(h[0]), q = __half22float2(h[1]), s = __half22float2(h[2]), u = __half22float2(h[3]);
        to[0] = make_float4(p.x, p.y, q.x, q.y), to[1] = make_float4(s.x, s.y, u.x, u.y);
      }
      __syncthreads();
#pragma unroll
      for (int j = 0; j < Each; ++j)
#pragma unroll
        for (int r = 0; r < Rows; ++r) acc[j][r] = 0.f;
    }
    const float4* here = reinterpret_cast<const float4*>(x + split * Part + t * Chains * Run + c * Run);
#pragma unroll
    for (int part = 0; part < 2; ++part) {
      float4 v[Rows];
#pragma unroll
      for (int r = 0; r < Rows; ++r) v[r] = here[r * (Half * Part / 4) + part];
#pragma unroll
      for (int j = 0; j < Each; ++j) {
        const unsigned lo = part ? w[0][j].z : w[0][j].x, hi = part ? w[0][j].w : w[0][j].y;  // two BF16 a word
        const float b[4] = {__uint_as_float(lo << 16), __uint_as_float(lo & 0xffff0000u), __uint_as_float(hi << 16), __uint_as_float(hi & 0xffff0000u)};
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
          acc[j][r] = __fmaf_rn(v[r].x, b[0], acc[j][r]);
          acc[j][r] = __fmaf_rn(v[r].y, b[1], acc[j][r]);
          acc[j][r] = __fmaf_rn(v[r].z, b[2], acc[j][r]);
          acc[j][r] = __fmaf_rn(v[r].w, b[3], acc[j][r]);
        }
      }
    }
#pragma unroll
    for (int i = 1; i < Ahead; ++i)
#pragma unroll
      for (int j = 0; j < Each; ++j) w[i - 1][j] = w[i][j];
    if (const int next = step + Ahead; next < Halves * Rounds)
#pragma unroll
      for (int j = 0; j < Each; ++j) w[Ahead - 1][j] = __ldg(from + (next * Each + j) * PairThreads);
    if (t == Rounds - 1)
#pragma unroll
      for (int j = 0; j < Each; ++j)
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
          float v = acc[j][r];
          v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 8));
          v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 16));
          if (c == 0) sums[(((half_of * Half + split) * Lanes + o) * Each + j) * Rows + r] = v;
        }
  }
  __syncthreads();
  if (tid < Outputs * Rows) {
    float v = sums[tid];
#pragma unroll 1
    for (int s = 1; s < Splits; ++s) v = __fadd_rn(v, sums[s * Outputs * Rows + tid]);
    a.work[blockIdx.y].made[tid % Rows][blockIdx.x * Outputs + tid / Rows] = v;
  }
}

// Eight columns a block, a split for each eight threads.
__global__ void __launch_bounds__(OneThreads) keys6_multiply_one(const __grid_constant__ Multiply a) {
  __shared__ float part[Splits][Rows][Columns];
  const int lane = threadIdx.x & 31, split = (threadIdx.x >> 5) * 4 + ((lane >> 2) & 3);
  const int row = min((lane & 3) + 4 * (lane >> 4), Rows - 1), col = blockIdx.x * Columns + (lane & 3) + 4 * (lane >> 4);
  float c[8] = {};
  chain<Part>(c, a.x + min(int(blockIdx.y) * Rows + row, a.rows - 1) * Deep + split * Part, a.one + col * Deep + split * Part);
#pragma unroll
  for (int j = 0; j < 4; ++j)
    if (const int m = pair_row(lane, j); m < Rows) {
      float* to = &part[split][m][pair_col(lane, j)];
      to[0] = c[2 * j], to[1] = c[2 * j + 1];
    }
  __syncthreads();
  if (threadIdx.x < Rows * Columns) {
    const int m = threadIdx.x / Columns, n = threadIdx.x % Columns;
    float v = part[0][m][n];
#pragma unroll 1
    for (int s = 1; s < Splits; ++s) v = __fadd_rn(v, part[s][m][n]);
    a.work[blockIdx.y].made[m][blockIdx.x * Columns + n] = rounded(v);
  }
}

template <bool SubBlock = false>
__device__ __forceinline__ void sync128() {
  if constexpr (SubBlock)
    asm volatile("bar.sync 1, 128;" ::: "memory");
  else
    __syncthreads();
}

// Triton's sum over four warps (norm.py, deepseek_v41_compression.py): lanes in pairs 16 8 4 2 1 apart, then warps 0 + 2 and 1 + 3.
template <bool SubBlock = false>
__device__ __forceinline__ float sum_all(float v, float* room) {
#pragma unroll
  for (int d = 16; d; d /= 2) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, d));
  sync128<SubBlock>();
  if (threadIdx.x % 32 == 0) room[threadIdx.x / 32] = v;
  sync128<SubBlock>();
  v = __fadd_rn(__fadd_rn(room[0], room[2]), __fadd_rn(room[1], room[3]));
  sync128<SubBlock>();
  return v;
}
__device__ __forceinline__ float inverse_root(float sum, float over) {
  float mean, r;
  asm("div.full.f32 %0,%1,%2;" : "=f"(mean) : "f"(sum), "f"(over));
  asm("rsqrt.approx.ftz.f32 %0,%1;" : "=f"(r) : "f"(__fadd_rn(mean, 1.0e-20f)));
  return r;
}
__device__ __forceinline__ unsigned code(float x) {  // kv_pack._fp4_code
  const float a = fabsf(x);
  unsigned m = a > 0.25f ? 1 : 0;
  m = a >= 0.75f ? 2 : m;
  m = a > 1.25f ? 3 : m;
  m = a >= 1.75f ? 4 : m;
  m = a > 2.5f ? 5 : m;
  m = a >= 3.5f ? 6 : m;
  m = a > 5.f ? 7 : m;
  return ((__float_as_uint(x) >> 31) << 3) | m;
}
// The nearest E4M3 step of 0 < x <= 448, ties to even (fp8_software.fp32_to_fp8_e4m3fn_bits), and its value.
__device__ __forceinline__ unsigned e4m3(float x) {
  x = fminf(x, 448.f);
  if (x < 0x1p-6f) {
    int m;
    asm("cvt.rni.s32.f32 %0, %1;" : "=r"(m) : "f"(x * 512.f));
    return m;
  }
  const unsigned u = __float_as_uint(x), kept = u >> 20, rest = u & 0xfffffu;
  return kept + (rest > 0x80000u || (rest == 0x80000u && (kept & 1))) - (120u << 3);
}
__device__ __forceinline__ float e4m3_value(unsigned b) {
  return b < 8 ? float(b) * 0x1p-9f : __uint_as_float((b + (120u << 3)) << 20);
}
// Pair i of the last 64 columns, turned by the angle row.
__device__ __forceinline__ float2 turned(float2 v, const float* angle, int i) {
  const float cs = angle[i], sn = angle[Turn / 2 + i];
  return make_float2(rounded(__fsub_rn(__fmul_rn(v.x, cs), __fmul_rn(v.y, sn))), rounded(__fadd_rn(__fmul_rn(v.x, sn), __fmul_rn(v.y, cs))));
}

struct Row {
  float value[Wide];  // the compressed row, FP16 values
  union {
    float lane[Mine][16];
    struct {
      float sum[4];
      uint4 packed[CompressedRow / 16];
    };
    float key[Key];
  };
};

__global__ void reset_keys(attention_latent_reset_t a) {
  int t=blockIdx.x*Threads+threadIdx.x;
  const int issued=static_cast<const int*>(a.meta)[1];
  const bool good=unsigned(issued)<=unsigned(1048576-a.rows);
  if (!good && !t) atomicCAS(static_cast<unsigned*>(a.status),0u,14u);
  const int first=good?issued:0;
  if(t<a.rows) {
    static_cast<int64_t*>(a.positions)[t]=first+t;
    static_cast<uint8_t*>(a.valid)[t]=good;
    static_cast<Work*>(a.state)[t/Rows].count[t%Rows]=0;
  }
  if(t<2*Wide && a.partial) static_cast<float*>(a.partial)[t]=first%2?
    static_cast<const float*>(a.tails)[((first-1)%256)*2*Wide+t]:0.f;
  int r=t/32,k=t%32;
  if(r>a.rows) return;
  float f=powf(160000.f,-k/32.f)*(1.f-0.9375f*fminf(1.f,fmaxf(0.f,(k-15)*.1f)));
  float theta=(first+(r==a.rows?-1:r))*f;
  float* angle=static_cast<float*>(a.angles)+64*r;
  sincosf(theta,angle+32+k,angle+k);
}

template<bool Mixed, bool SubBlock = false>
__device__ __forceinline__ void keys6_store_body(const Store& a, Row& s, int& last) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, t = blockIdx.x / Blocks, part = blockIdx.x % Blocks;
  Work& tile = a.work[t / Rows];
  const int local = t % Rows;
  const int64_t start = a.positions[0], position = a.positions[t];
  const bool two = a.ratio == 2;
  // Each block handles just this row. Reject it before any index or
  // partial-pair address can be formed, including an overflow in start+t.
  if (Mixed && !a.valid[t]) return;
  if (a.valid[t] && (start < 0 || start >= 1048576 || position < 0 ||
      position >= 1048576 || position / a.ratio >= a.ring || position != start + t)) {
    if (!tid) atomicCAS(a.status, 0u, 15u);
    return;
  }
  const bool done = !two || (uint64_t(start) + t + 1) % 2 == 0;
  if (!Mixed && two && !t && part == 2 && !tid && start != 0 &&
      (start != *a.position || a.metadata[2] != 0)) atomicCAS(a.status, 0u, 15u);

  // The row's 512 values, four a thread as Triton deals them out.
  const float4 now = reinterpret_cast<const float4*>(tile.made[local])[tid];
  float v[4] = {now.x, now.y, now.z, now.w};
  if (two) {
    const float4 score = reinterpret_cast<const float4*>(tile.made[local] + Wide)[tid];
    const float* previous = t ? a.work[(t-1) / Rows].made[(t-1) % Rows] : a.partial;
    const float4 old = reinterpret_cast<const float4*>(previous)[tid];
    const float4 old_score = reinterpret_cast<const float4*>(previous + Wide)[tid];
    if (Mixed && part==0 && !done && t+256>=a.rows) {
      auto* tail=reinterpret_cast<float4*>(a.candidates)+(position%256)*(Wide/2)+tid;
      tail[0]=now;
      tail[Wide/4]=score;
    }
    if (!Mixed && part == 0) {  // the pair that this row would leave unfinished, and before the first row the one from last time
      float4* to = reinterpret_cast<float4*>(a.candidates) + (t + 1) * (2 * Wide / 4) + tid;
      const float4 zero = make_float4(0.f, 0.f, 0.f, 0.f);
      to[0] = done ? zero : now, to[Wide / 4] = done ? zero : score;
      if (t == 0) {
        to = reinterpret_cast<float4*>(a.candidates) + tid;
        to[0] = start == 0 ? zero : old, to[Wide / 4] = start == 0 ? zero : old_score;
      }
    }
    const float before[4] = {old.x, old.y, old.z, old.w}, sb[4] = {old_score.x, old_score.y, old_score.z, old_score.w}, sn[4] = {score.x, score.y, score.z, score.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float most = fmaxf(sb[i], sn[i]), p = expf(__fsub_rn(sb[i], most)), q = expf(__fsub_rn(sn[i], most)), all = __fadd_rn(p, q);
      v[i] = done ? rounded(__fadd_rn(__fmul_rn(__fdiv_rn(p, all), before[i]), __fmul_rn(__fdiv_rn(q, all), v[i]))) : 0.f;
    }
  }
  float squares = 0.f;
#pragma unroll
  for (int i = 0; i < 4; ++i) squares = __fadd_rn(squares, __fmul_rn(v[i], v[i]));
  const float root = inverse_root(sum_all<SubBlock>(squares, s.sum), float(Wide));
  const float4 by = reinterpret_cast<const float4*>(a.norm)[tid];
  const float n[4] = {by.x, by.y, by.z, by.w};
#pragma unroll
  for (int i = 0; i < 4; ++i) v[i] = rounded(__fmul_rn(__fmul_rn(v[i], root), n[i]));
  reinterpret_cast<float4*>(s.value)[tid] = make_float4(v[0], v[1], v[2], v[3]);
  const float* angle = a.angles + (two ? (t ? t - 1 : a.rows) : t) * Turn;
  const bool keep = a.valid[t] && position >= 0 && (position + 1) % a.ratio == 0;

  if (part == 1) {  // the compressed row, turned and packed
    if (tid >= (Wide - Turn) / 4) {
      const int i = 2 * (tid - (Wide - Turn) / 4);
      const float2 p = turned(make_float2(v[0], v[1]), angle, i), q = turned(make_float2(v[2], v[3]), angle, i + 1);
      v[0] = p.x, v[1] = p.y, v[2] = q.x, v[3] = q.y;
    }
    reinterpret_cast<uint2*>(a.compact + t * Wide)[tid] = make_uint2(
        __half_as_ushort(__float2half_rn(v[0])) | unsigned(__half_as_ushort(__float2half_rn(v[1]))) << 16,
        __half_as_ushort(__float2half_rn(v[2])) | unsigned(__half_as_ushort(__float2half_rn(v[3]))) << 16);
    float most = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    most = fmaxf(most, __shfl_xor_sync(0xffffffffu, most, 1));
    most = fmaxf(most, __shfl_xor_sync(0xffffffffu, most, 2));
    const unsigned step = e4m3(__fdiv_rn(fmaxf(most, 6.f * 0x1p-9f), 6.f));
    const float scale = e4m3_value(step);
    uint8_t* bytes = reinterpret_cast<uint8_t*>(s.packed);
    reinterpret_cast<uint16_t*>(bytes)[tid] = uint16_t(code(__fdiv_rn(v[0], scale)) | code(__fdiv_rn(v[1], scale)) << 4 | code(__fdiv_rn(v[2], scale)) << 8 | code(__fdiv_rn(v[3], scale)) << 12);
    if (tid % 4 == 0) bytes[Wide / 2 + tid / 4] = uint8_t(step);
    sync128<SubBlock>();
    if (Mixed && keep && tid < CompressedRow/4) {
      auto* to=reinterpret_cast<unsigned*>(a.hot+(position/a.ratio)*356);
      to[tid]=reinterpret_cast<unsigned*>(s.packed)[tid];
    }
    if (!Mixed && keep && tid < CompressedRow / 16) {
      const int64_t place = position / a.ratio;
      reinterpret_cast<uint4*>(a.hot + place * CompressedRow)[tid] = s.packed[tid];
    }
  }
  if (!Mixed && two && t == 0 && part == 2 && tid < 3) a.metadata[tid] = tid == 0 ? start : tid == 1 ? a.rows : 1;
  sync128<SubBlock>();

  // Sixteen of the key's 128: four a warp, a lane one chain of each.
  float acc[4] = {};
  const float4* weight = a.wk + (part * 4 + warp) * 512 + lane;
#pragma unroll 4
  for (int i = 0; i < 16; ++i) {
    const float x = s.value[(lane & 15) + 16 * i + 256 * (lane >> 4)];
    const float4 w = __ldg(weight + i * 32);
    acc[0] = __fmaf_rn(x, w.x, acc[0]), acc[1] = __fmaf_rn(x, w.y, acc[1]), acc[2] = __fmaf_rn(x, w.z, acc[2]), acc[3] = __fmaf_rn(x, w.w, acc[3]);
  }
  sync128<SubBlock>();
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float both = __fadd_rn(acc[j], __shfl_xor_sync(0xffffffffu, acc[j], 16));
    if (lane < 16) s.lane[warp * 4 + j][lane] = both;
  }
  sync128<SubBlock>();
  if (tid < Mine) {
    float all = s.lane[tid][0];
#pragma unroll 1
    for (int c = 1; c < 16; ++c) all = __fadd_rn(all, s.lane[tid][c]);
    tile.key[local][part * Mine + tid] = __float2half_rn(all);
  }
  sync128<SubBlock>();
  if (tid == 0) {
    __threadfence();
    last = atomicAdd(&tile.count[local], 1) == Blocks - 1;
    __threadfence();
  }
  sync128<SubBlock>();
  if (!last) return;

  // Whoever comes last finishes the row's key.
  if (tid == 0) tile.count[local] = 0;
  float k = __half2float(__ushort_as_half(static_cast<const volatile uint16_t*>(reinterpret_cast<const uint16_t*>(tile.key[local]))[tid]));
  const float key_root = inverse_root(sum_all<SubBlock>(__fmul_rn(k, k), s.sum), float(Key));
  k = rounded(__fmul_rn(__fmul_rn(key_root, k), a.key_norm[tid]));
  if (tid >= Key - Turn) {
    const float other = __shfl_xor_sync(0xffffffffu, k, 1);
    const float2 p = turned(tid & 1 ? make_float2(other, k) : make_float2(k, other), angle, (tid - (Key - Turn)) / 2);
    k = tid & 1 ? p.y : p.x;
  }
  a.turned[t * Key + tid] = __float2half_rn(k);
  if (!keep) return;
  float most = fabsf(k);
#pragma unroll
  for (int d = 16; d; d /= 2) most = fmaxf(most, __shfl_xor_sync(0xffffffffu, most, d));
  const unsigned bits = __float_as_uint(__fmul_rn(fmaxf(most, 0x1.8p-124f), float(1.0 / 6.0)));  // kv_pack._ceil_power_two_bits
  const unsigned exponent = (bits >> 23) + ((bits & 0x7fffffu) != 0);
  unsigned word = code(__fdiv_rn(k, __uint_as_float(exponent << 23))) << (4 * (tid & 7));
#pragma unroll
  for (int d = 4; d; d /= 2) word |= __shfl_xor_sync(0xffffffffu, word, d);
  unsigned* to = reinterpret_cast<unsigned*>(a.index + position / a.ratio * (Mixed?356:IndexRow));
  if ((tid & 7) == 0) to[tid >> 3] = word;
  if (lane == 0) reinterpret_cast<uint8_t*>(to + Key / 8)[warp] = uint8_t(exponent);
}

template<bool Mixed>
__global__ void __launch_bounds__(Threads) keys6_store(const __grid_constant__ Store a) {
  __shared__ __align__(16) Row s;
  __shared__ int last;
  keys6_store_body<Mixed, false>(a, s, last);
}

struct CompressArgs {
  int rows, groups, ratio;
  const int* meta;
  const half* hidden;
  const void* matrix;
  const float *norm, *key_norm;
  const float4* wk;
  float* tails;
  uint8_t* cache;
  Work* state;
  int64_t* positions;
  uint8_t* valid;
  float* angles;
  float* partial;
  half *compact, *turned;
  unsigned* status;
};

// Exact bit-for-bit match to CUDA 12.8 libdevice sincosf for |theta| < 2^32 (our |theta| <= 1,048,576),
// with zero local/stack memory (replaces libdevice's 28-byte Payne-Hanek __local_depot array when e < 32).
__device__ __forceinline__ void exact_sincosf(float theta, float* sptr, float* cptr) {
  int q = __float2int_rn(__fmul_rn(theta, __uint_as_float(0x3F22F983u)));
  const float j = __int2float_rn(q);
  float r = __fmaf_rn(j, __uint_as_float(0xBFC90FDAu), theta);
  r = __fmaf_rn(j, __uint_as_float(0xB3A22168u), r);
  r = __fmaf_rn(j, __uint_as_float(0xA7C234C5u), r);
  if (fabsf(theta) >= __uint_as_float(0x47CE4780u)) {  // >= 105615.0f
    const unsigned bits = __float_as_uint(theta);
    const unsigned e = ((bits >> 23) & 255u) - 128u;  // 15..19 for |theta| in [105615, 1048576], so (e >> 5) == 0
    const unsigned m = (bits << 8) | 0x80000000u;
    uint64_t t = uint64_t(0x3c439041u) * m;
    t = uint64_t(0xdb629599u) * m + (t >> 32);
    t = uint64_t(0xf534ddc0u) * m + (t >> 32);
    t = uint64_t(0xfc2757d1u) * m + (t >> 32);
    t = uint64_t(0x4e441529u) * m + (t >> 32);
    const unsigned p4 = unsigned(t);
    t = uint64_t(0xa2f9836eu) * m + (t >> 32);
    unsigned hi = unsigned(t >> 32);  // p6
    unsigned lo = unsigned(t);        // p5
    const unsigned sh = e & 31u;
    if (sh) {
      const unsigned rsh = 32u - sh;
      hi = (hi << sh) + (lo >> rsh);
      lo = (lo << sh) + (p4 >> rsh);
    }
    const unsigned sgn = bits & 0x80000000u;
    const unsigned frac_hi = (hi << 2) | (lo >> 30);
    const unsigned half_up = frac_hi >> 31;
    const int qi = int((hi >> 30) + half_up);
    q = sgn ? -qi : qi;
    const unsigned flip = half_up ? 0xffffffffu : 0u;
    const unsigned neg_r = half_up ? (sgn ^ 0x80000000u) : sgn;
    const uint64_t u = (uint64_t(frac_hi ^ flip) << 32) | uint64_t((lo << 2) ^ flip);
    const double d = __ll2double_rn(static_cast<long long>(u)) * __longlong_as_double(0x3BF921FB54442D19ll);
    const float rf = __double2float_rn(d);
    r = neg_r ? -rf : rf;
  }
  const float r2 = __fmul_rn(r, r);
  float c = __fmaf_rn(__uint_as_float(0x37CBAC00u), r2, __uint_as_float(0xBAB607EDu));
  c = __fmaf_rn(c, r2, __uint_as_float(0x3D2AAABBu));
  c = __fmaf_rn(c, r2, __uint_as_float(0xBEFFFFFFu));
  c = __fmaf_rn(c, r2, 1.0f);
  const float r3 = __fmaf_rn(r2, r, 0.0f);
  float s = __fmaf_rn(__uint_as_float(0xB94D4153u), r2, __uint_as_float(0x3C0885E4u));
  s = __fmaf_rn(s, r2, __uint_as_float(0xBE2AAAA8u));
  s = __fmaf_rn(s, r3, r);
  float os = (q & 1) ? c : s;
  float oc = (q & 1) ? s : c;
  if (q & 2) os = -os;
  if ((q + 1) & 2) oc = -oc;
  *sptr = os;
  *cptr = oc;
}

template <int BlockThreads>
__device__ __forceinline__ void reset_inline(const CompressArgs& a, int base_row) {
  const int tid = threadIdx.x;
  const int issued = a.meta[1];
  const bool good = unsigned(issued) <= unsigned(1048576 - a.rows);
  const int first = good ? issued : 0;
  if (base_row == 0) {
    if (!good && !tid) atomicCAS(a.status, 0u, 14u);
    if (tid < a.rows) {
      a.positions[tid] = first + tid;
      a.valid[tid] = uint8_t(good);
      a.state[tid / Rows].count[tid % Rows] = 0;
    }
    if (a.partial) {
#pragma unroll 1
      for (int i = tid; i < 2 * Wide; i += BlockThreads)
        a.partial[i] = first % 2 ? a.tails[((first - 1) % 256) * 2 * Wide + i] : 0.f;
    }
  }
  const int r = base_row + (tid >> 5), k = tid & 31;
  if (r <= a.rows) {
    const float f = powf(160000.f, -k / 32.f) * (1.f - 0.9375f * fminf(1.f, fmaxf(0.f, (k - 15) * .1f)));
    const float theta = (first + (r == a.rows ? -1 : r)) * f;
    float* const angle = a.angles + 64 * r;
    exact_sincosf(theta, angle + 32 + k, angle + k);
  }
}

__device__ __forceinline__ Store store_of(const CompressArgs& a) {
  return Store{a.rows, a.state, a.positions, a.valid, a.angles, a.norm, a.key_norm, a.wk,
               a.partial, a.tails, nullptr, nullptr, a.cache + CompressedRow, a.cache,
               a.compact, a.turned, a.groups, a.ratio, a.status};
}

template <int TileRows>
__device__ __forceinline__ void pair_gemm(int rows, const half* hidden, const void* matrix, Work* state, float* room) {
  const int tid = threadIdx.x;
  half* const x = reinterpret_cast<half*>(room);                  // [TileRows][2560] half
  float* const sums = room + (TileRows * Half * Part) / 2;        // [20][8][2][TileRows] float
  const int lane = tid & 31, split = tid >> 5, c = lane >> 3, o = lane & 7;
  const uint4* const from = static_cast<const uint4*>(matrix) + blockIdx.x * (Halves * Rounds * Each * PairThreads) + tid;
  // Load first half of x into smem BEFORE issuing HBM weight loads.
#pragma unroll
  for (int r = 0; r < TileRows; ++r)
    reinterpret_cast<uint4*>(x + r * Half * Part)[tid] =
        __ldg(reinterpret_cast<const uint4*>(hidden + min(r, rows - 1) * Deep) + tid);
  __syncthreads();
  uint4 w[FuseAhead][Each];
#pragma unroll
  for (int i = 0; i < FuseAhead; ++i)
#pragma unroll
    for (int j = 0; j < Each; ++j) w[i][j] = __ldcs(from + (i * Each + j) * PairThreads);
  float acc[Each][TileRows];
#pragma unroll 1
  for (int step = 0; step < Halves * Rounds; ++step) {
    const int t = step % Rounds, half_of = step / Rounds;
    if (t == 0) {
      if (half_of) {
        __syncthreads();
#pragma unroll
        for (int r = 0; r < TileRows; ++r)
          reinterpret_cast<uint4*>(x + r * Half * Part)[tid] =
              __ldg(reinterpret_cast<const uint4*>(hidden + min(r, rows - 1) * Deep + Half * Part) + tid);
        __syncthreads();
      }
#pragma unroll
      for (int j = 0; j < Each; ++j)
#pragma unroll
        for (int r = 0; r < TileRows; ++r) acc[j][r] = 0.f;
    }
    const uint2* const here = reinterpret_cast<const uint2*>(x + split * Part + t * Chains * Run + c * Run);
#pragma unroll
    for (int part = 0; part < 2; ++part) {
      float4 v[TileRows];
#pragma unroll
      for (int r = 0; r < TileRows; ++r) {
        const uint2 h = here[r * (Half * Part / 4) + part];
        const float2 p = __half22float2(*reinterpret_cast<const half2*>(&h.x));
        const float2 q = __half22float2(*reinterpret_cast<const half2*>(&h.y));
        v[r] = make_float4(p.x, p.y, q.x, q.y);
      }
#pragma unroll
      for (int j = 0; j < Each; ++j) {
        const unsigned lo = part ? w[0][j].z : w[0][j].x, hi = part ? w[0][j].w : w[0][j].y;
        const float b[4] = {__uint_as_float(lo << 16), __uint_as_float(lo & 0xffff0000u), __uint_as_float(hi << 16), __uint_as_float(hi & 0xffff0000u)};
#pragma unroll
        for (int r = 0; r < TileRows; ++r) {
          acc[j][r] = __fmaf_rn(v[r].x, b[0], acc[j][r]);
          acc[j][r] = __fmaf_rn(v[r].y, b[1], acc[j][r]);
          acc[j][r] = __fmaf_rn(v[r].z, b[2], acc[j][r]);
          acc[j][r] = __fmaf_rn(v[r].w, b[3], acc[j][r]);
        }
      }
    }
#pragma unroll
    for (int i = 1; i < FuseAhead; ++i)
#pragma unroll
      for (int j = 0; j < Each; ++j) w[i - 1][j] = w[i][j];
    if (const int next = step + FuseAhead; next < Halves * Rounds)
#pragma unroll
      for (int j = 0; j < Each; ++j) w[FuseAhead - 1][j] = __ldcs(from + (next * Each + j) * PairThreads);
    if (t == Rounds - 1)
#pragma unroll
      for (int j = 0; j < Each; ++j)
#pragma unroll
        for (int r = 0; r < TileRows; ++r) {
          float v = acc[j][r];
          v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 8));
          v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 16));
          if (c == 0) sums[(((half_of * Half + split) * Lanes + o) * Each + j) * TileRows + r] = v;
        }
  }
  __syncthreads();
  if (tid < Outputs * TileRows) {
    float v = sums[tid];
#pragma unroll 1
    for (int s = 1; s < Splits; ++s) v = __fadd_rn(v, sums[s * Outputs * TileRows + tid]);
    const int row = tid % TileRows;
    if (row < rows) state[row / Rows].made[row % Rows][blockIdx.x * Outputs + tid / TileRows] = v;
  }
}

template <int TileRows>
__device__ __forceinline__ void compress_pair_body(const CompressArgs& a, float* room, int& last) {
  const int tid = threadIdx.x;
  if (blockIdx.x < 2 * Wide / Outputs) {
    pair_gemm<TileRows>(a.rows, a.hidden, a.matrix, a.state, room);
  } else {
    reset_inline<PairThreads>(a, 0);
  }
  cooperative_groups::this_grid().sync();
  if (blockIdx.x < unsigned(a.rows * Blocks) && tid < Threads)
    keys6_store_body<true, true>(store_of(a), *reinterpret_cast<Row*>(room), last);
}

__global__ void __launch_bounds__(PairThreads, 1) compress_pair_kernel(const __grid_constant__ CompressArgs a) {
  __shared__ __align__(16) float room[FuseRoom];
  __shared__ int last;
  static_assert(sizeof(room) >= sizeof(Row));
  compress_pair_body<Rows>(a, room, last);
}

__global__ void __launch_bounds__(PairThreads, 1) compress_pair8_kernel(const __grid_constant__ CompressArgs a) {
  extern __shared__ __align__(16) float room[];
  __shared__ int last;
  compress_pair_body<8>(a, room, last);
}

template <int TileRows>
__device__ __forceinline__ void single_gemm(int rows, const half* hidden, const void* matrix, Work* state,
                                            float (&part)[Splits][TileRows][Columns]) {
  const int tid = threadIdx.x;
  const int lane = tid & 31, split = (tid >> 5) * 4 + ((lane >> 2) & 3);
  const int row = min((lane & 3) + 4 * (lane >> 4), TileRows - 1), col = blockIdx.x * Columns + (lane & 3) + 4 * (lane >> 4);
  float c[8] = {};
  chain_pipe<Part>(c, hidden + min(row, rows - 1) * Deep + split * Part,
                   static_cast<const half*>(matrix) + col * Deep + split * Part);
#pragma unroll
  for (int j = 0; j < 4; ++j)
    if (const int m = pair_row(lane, j); m < TileRows) {
      float* to = &part[split][m][pair_col(lane, j)];
      to[0] = c[2 * j], to[1] = c[2 * j + 1];
    }
  __syncthreads();
  if (tid < TileRows * Columns) {
    const int m = tid / Columns, n = tid % Columns;
    float v = part[0][m][n];
#pragma unroll 1
    for (int s = 1; s < Splits; ++s) v = __fadd_rn(v, part[s][m][n]);
    if (m < rows) state[m / Rows].made[m % Rows][blockIdx.x * Columns + n] = rounded(v);
  }
}

template <int TileRows>
__global__ void __launch_bounds__(OneThreads, 1) compress_single_kernel(const __grid_constant__ CompressArgs a) {
  __shared__ __align__(16) union {
    float part[Splits][TileRows][Columns];
    Row row;
  } sm;
  __shared__ int last;
  const int tid = threadIdx.x;
  if (blockIdx.x < Wide / Columns) {
    single_gemm<TileRows>(a.rows, a.hidden, a.matrix, a.state, sm.part);
  } else {
    reset_inline<OneThreads>(a, (int(blockIdx.x) - Wide / Columns) * (OneThreads / 32));
  }
  cooperative_groups::this_grid().sync();
  if (blockIdx.x < unsigned(a.rows * Blocks) && tid < Threads)
    keys6_store_body<true, true>(store_of(a), sm.row, last);
}

struct EightCompressArgs {
  int rows, chats, groups, ratio;
  int counts[4];
  int starts[4];
  const int* meta[4];
  const half* hidden;
  const void* matrix;
  const float *norm, *key_norm;
  const float4* wk;
  float* tails[4];
  uint8_t* cache[4];
  Work* state;
  int64_t* positions;
  uint8_t* valid;
  float* angles;   // [4][9][64]
  float* partial;  // [4][2][512], null for single
  half *compact, *turned;
  unsigned* status;
};

template <int BlockThreads>
__device__ __forceinline__ void reset_inline_chat(const EightCompressArgs& a, int c) {
  const int tid = threadIdx.x;
  const int rc = a.counts[c], first = a.starts[c];
  const int issued = a.meta[c][1];
  const bool good = unsigned(issued) <= unsigned(1048576 - rc);
  const int base = good ? issued : 0;
  if (!good && !tid) atomicCAS(a.status, 0u, 14u);
  if (tid < rc) {
    const int row = first + tid;
    a.positions[row] = base + tid;
    a.valid[row] = uint8_t(good);
    a.state[row / Rows].count[row % Rows] = 0;
  }
  if (a.partial) {
    float* const p = a.partial + c * 2 * Wide;
    const float* const tail = a.tails[c];
#pragma unroll 1
    for (int i = tid; i < 2 * Wide; i += BlockThreads)
      p[i] = (base % 2) ? tail[((base - 1) % 256) * 2 * Wide + i] : 0.f;
  }
  const int k = tid & 31, stride = BlockThreads >> 5;
  float* const angle_base = a.angles + c * 9 * Turn;
#pragma unroll 1
  for (int r = tid >> 5; r <= rc; r += stride) {
    const float f = powf(160000.f, -k / 32.f) * (1.f - 0.9375f * fminf(1.f, fmaxf(0.f, (k - 15) * .1f)));
    const float theta = (base + (r == rc ? -1 : r)) * f;
    float* const angle = angle_base + Turn * r;
    exact_sincosf(theta, angle + 32 + k, angle + k);
  }
}

__device__ __forceinline__ void keys8_store_body(const EightCompressArgs& a, Row& s, int& last) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, t = blockIdx.x / Blocks, part = blockIdx.x % Blocks;
  const int c = int(t >= a.starts[1]) + int(t >= a.starts[2]) + int(t >= a.starts[3]);
  const int first = a.starts[c], rc = a.counts[c], lt = t - first;
  Work& tile = a.state[t / Rows];
  const int local = t % Rows;
  const int64_t start = a.positions[first], position = a.positions[t];
  const bool two = a.ratio == 2;
  if (!a.valid[t]) return;
  if (start < 0 || start >= 1048576 || position < 0 ||
      position >= 1048576 || position / a.ratio >= a.groups || position != start + lt) {
    if (!tid) atomicCAS(a.status, 0u, 15u);
    return;
  }
  const bool done = !two || (uint64_t(start) + lt + 1) % 2 == 0;
  const float4 now = reinterpret_cast<const float4*>(tile.made[local])[tid];
  float v[4] = {now.x, now.y, now.z, now.w};
  if (two) {
    const float4 score = reinterpret_cast<const float4*>(tile.made[local] + Wide)[tid];
    const float* previous = lt ? a.state[(t - 1) / Rows].made[(t - 1) % Rows] : (a.partial + c * 2 * Wide);
    const float4 old = reinterpret_cast<const float4*>(previous)[tid];
    const float4 old_score = reinterpret_cast<const float4*>(previous + Wide)[tid];
    if (part == 0 && !done && lt + 256 >= rc) {
      auto* tail = reinterpret_cast<float4*>(a.tails[c]) + (position % 256) * (Wide / 2) + tid;
      tail[0] = now;
      tail[Wide / 4] = score;
    }
    const float before[4] = {old.x, old.y, old.z, old.w}, sb[4] = {old_score.x, old_score.y, old_score.z, old_score.w}, sn[4] = {score.x, score.y, score.z, score.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float most = fmaxf(sb[i], sn[i]), p = expf(__fsub_rn(sb[i], most)), q = expf(__fsub_rn(sn[i], most)), all = __fadd_rn(p, q);
      v[i] = done ? rounded(__fadd_rn(__fmul_rn(__fdiv_rn(p, all), before[i]), __fmul_rn(__fdiv_rn(q, all), v[i]))) : 0.f;
    }
  }
  float squares = 0.f;
#pragma unroll
  for (int i = 0; i < 4; ++i) squares = __fadd_rn(squares, __fmul_rn(v[i], v[i]));
  const float root = inverse_root(sum_all<true>(squares, s.sum), float(Wide));
  const float4 by = reinterpret_cast<const float4*>(a.norm)[tid];
  const float n[4] = {by.x, by.y, by.z, by.w};
#pragma unroll
  for (int i = 0; i < 4; ++i) v[i] = rounded(__fmul_rn(__fmul_rn(v[i], root), n[i]));
  reinterpret_cast<float4*>(s.value)[tid] = make_float4(v[0], v[1], v[2], v[3]);
  const float* angle = a.angles + (c * 9 + (two ? (lt ? lt - 1 : rc) : lt)) * Turn;
  const bool keep = a.valid[t] && position >= 0 && (position + 1) % a.ratio == 0;

  if (part == 1) {
    if (tid >= (Wide - Turn) / 4) {
      const int i = 2 * (tid - (Wide - Turn) / 4);
      const float2 p = turned(make_float2(v[0], v[1]), angle, i), q = turned(make_float2(v[2], v[3]), angle, i + 1);
      v[0] = p.x, v[1] = p.y, v[2] = q.x, v[3] = q.y;
    }
    reinterpret_cast<uint2*>(a.compact + t * Wide)[tid] = make_uint2(
        __half_as_ushort(__float2half_rn(v[0])) | unsigned(__half_as_ushort(__float2half_rn(v[1]))) << 16,
        __half_as_ushort(__float2half_rn(v[2])) | unsigned(__half_as_ushort(__float2half_rn(v[3]))) << 16);
    float most = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    most = fmaxf(most, __shfl_xor_sync(0xffffffffu, most, 1));
    most = fmaxf(most, __shfl_xor_sync(0xffffffffu, most, 2));
    const unsigned step = e4m3(__fdiv_rn(fmaxf(most, 6.f * 0x1p-9f), 6.f));
    const float scale = e4m3_value(step);
    uint8_t* bytes = reinterpret_cast<uint8_t*>(s.packed);
    reinterpret_cast<uint16_t*>(bytes)[tid] = uint16_t(code(__fdiv_rn(v[0], scale)) | code(__fdiv_rn(v[1], scale)) << 4 | code(__fdiv_rn(v[2], scale)) << 8 | code(__fdiv_rn(v[3], scale)) << 12);
    if (tid % 4 == 0) bytes[Wide / 2 + tid / 4] = uint8_t(step);
    sync128<true>();
    if (keep && tid < CompressedRow / 4) {
      auto* to = reinterpret_cast<unsigned*>(a.cache[c] + (position / a.ratio) * 356);
      to[tid] = reinterpret_cast<unsigned*>(s.packed)[tid];
    }
  }
  sync128<true>();

  float acc[4] = {};
  const float4* weight = a.wk + (part * 4 + warp) * 512 + lane;
#pragma unroll 4
  for (int i = 0; i < 16; ++i) {
    const float x = s.value[(lane & 15) + 16 * i + 256 * (lane >> 4)];
    const float4 w = __ldg(weight + i * 32);
    acc[0] = __fmaf_rn(x, w.x, acc[0]), acc[1] = __fmaf_rn(x, w.y, acc[1]), acc[2] = __fmaf_rn(x, w.z, acc[2]), acc[3] = __fmaf_rn(x, w.w, acc[3]);
  }
  sync128<true>();
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float both = __fadd_rn(acc[j], __shfl_xor_sync(0xffffffffu, acc[j], 16));
    if (lane < 16) s.lane[warp * 4 + j][lane] = both;
  }
  sync128<true>();
  if (tid < Mine) {
    float all = s.lane[tid][0];
#pragma unroll 1
    for (int c_idx = 1; c_idx < 16; ++c_idx) all = __fadd_rn(all, s.lane[tid][c_idx]);
    tile.key[local][part * Mine + tid] = __float2half_rn(all);
  }
  sync128<true>();
  if (tid == 0) {
    __threadfence();
    last = atomicAdd(&tile.count[local], 1) == Blocks - 1;
    __threadfence();
  }
  sync128<true>();
  if (!last) return;

  if (tid == 0) tile.count[local] = 0;
  float k = __half2float(__ushort_as_half(static_cast<const volatile uint16_t*>(reinterpret_cast<const uint16_t*>(tile.key[local]))[tid]));
  const float key_root = inverse_root(sum_all<true>(__fmul_rn(k, k), s.sum), float(Key));
  k = rounded(__fmul_rn(__fmul_rn(key_root, k), a.key_norm[tid]));
  if (tid >= Key - Turn) {
    const float other = __shfl_xor_sync(0xffffffffu, k, 1);
    const float2 p = turned(tid & 1 ? make_float2(other, k) : make_float2(k, other), angle, (tid - (Key - Turn)) / 2);
    k = tid & 1 ? p.y : p.x;
  }
  a.turned[t * Key + tid] = __float2half_rn(k);
  if (!keep) return;
  float most = fabsf(k);
#pragma unroll
  for (int d = 16; d; d /= 2) most = fmaxf(most, __shfl_xor_sync(0xffffffffu, most, d));
  const unsigned bits = __float_as_uint(__fmul_rn(fmaxf(most, 0x1.8p-124f), float(1.0 / 6.0)));
  const unsigned exponent = (bits >> 23) + ((bits & 0x7fffffu) != 0);
  unsigned word = code(__fdiv_rn(k, __uint_as_float(exponent << 23))) << (4 * (tid & 7));
#pragma unroll
  for (int d = 4; d; d /= 2) word |= __shfl_xor_sync(0xffffffffu, word, d);
  unsigned* to = reinterpret_cast<unsigned*>(a.cache[c] + CompressedRow + (position / a.ratio) * 356);
  if ((tid & 7) == 0) to[tid >> 3] = word;
  if (lane == 0) reinterpret_cast<uint8_t*>(to + Key / 8)[warp] = uint8_t(exponent);
}

template <int TileRows>
__device__ __forceinline__ void eight_compress_pair_body(const EightCompressArgs& a, float* room, int& last) {
  const int tid = threadIdx.x;
  if (blockIdx.x < 2 * Wide / Outputs) {
    pair_gemm<TileRows>(a.rows, a.hidden, a.matrix, a.state, room);
  } else {
    reset_inline_chat<PairThreads>(a, int(blockIdx.x) - 2 * Wide / Outputs);
  }
  cooperative_groups::this_grid().sync();
  if (blockIdx.x < unsigned(a.rows * Blocks) && tid < Threads)
    keys8_store_body(a, *reinterpret_cast<Row*>(room), last);
}

__global__ void __launch_bounds__(PairThreads, 1) eight_compress_pair_kernel(const __grid_constant__ EightCompressArgs a) {
  __shared__ __align__(16) float room[FuseRoom];
  __shared__ int last;
  static_assert(sizeof(room) >= sizeof(Row));
  eight_compress_pair_body<Rows>(a, room, last);
}

__global__ void __launch_bounds__(PairThreads, 1) eight_compress_pair8_kernel(const __grid_constant__ EightCompressArgs a) {
  extern __shared__ __align__(16) float room[];
  __shared__ int last;
  eight_compress_pair_body<8>(a, room, last);
}

template <int TileRows>
__global__ void __launch_bounds__(OneThreads, 1) eight_compress_single_kernel(const __grid_constant__ EightCompressArgs a) {
  __shared__ __align__(16) union {
    float part[Splits][TileRows][Columns];
    Row row;
  } sm;
  __shared__ int last;
  const int tid = threadIdx.x;
  if (blockIdx.x < Wide / Columns) {
    single_gemm<TileRows>(a.rows, a.hidden, a.matrix, a.state, sm.part);
  } else {
    reset_inline_chat<OneThreads>(a, int(blockIdx.x) - Wide / Columns);
  }
  cooperative_groups::this_grid().sync();
  if (blockIdx.x < unsigned(a.rows * Blocks) && tid < Threads)
    keys8_store_body(a, sm.row, last);
}
}  // namespace

static_assert(sizeof(Work) == 26144);
static honeypot::Kernels paired(Room * int(sizeof(float)), keys6_multiply);
static honeypot::Kernels paired8(FuseRoom8 * int(sizeof(float)), compress_pair8_kernel, eight_compress_pair8_kernel);
static honeypot::Kernels ready(keys6_multiply_one, keys6_store<false>, keys6_store<true>, reset_keys,
                               compress_pair_kernel, compress_single_kernel<Rows>, compress_single_kernel<8>,
                               eight_compress_pair_kernel, eight_compress_single_kernel<Rows>, eight_compress_single_kernel<8>);

int32_t attention_latent_pair(const attention_latent_pair_t* d, void* queue) {
  const Multiply a{d->rows, static_cast<const half*>(d->hidden), static_cast<const uint4*>(d->matrix),
                   nullptr, static_cast<Work*>(d->state)};
  return honeypot::launch(__func__, keys6_multiply, dim3(2 * Wide / Outputs, (d->rows+5)/6), PairThreads, a, queue);
}

int32_t attention_latent_single(const attention_latent_single_t* d, void* queue) {
  const Multiply a{d->rows, static_cast<const half*>(d->hidden), nullptr, static_cast<const half*>(d->matrix),
                   static_cast<Work*>(d->state)};
  return honeypot::launch(__func__, keys6_multiply_one, dim3(Wide / Columns, (d->rows+5)/6), OneThreads, a, queue);
}

int32_t attention_latent_store(const attention_latent_store_t* d, void* queue) {
  if ((d->ratio != 1 && d->ratio != 2) || d->groups < 1 || d->groups > 1048576)
    return honeypot::refuse(__func__, "invalid compressor shape");
  const bool pair = d->ratio == 2;
  if (pair != bool(d->partial) || pair != bool(d->candidates) || pair != bool(d->metadata) || pair != bool(d->start))
    return honeypot::refuse(__func__, "only paired keys require all four partial-pair spans");
  const Store a{d->rows, static_cast<Work*>(d->state), static_cast<const int64_t*>(d->positions),
                static_cast<const uint8_t*>(d->valid), static_cast<const float*>(d->angles),
                static_cast<const float*>(d->norm), static_cast<const float*>(d->key_norm),
                static_cast<const float4*>(d->wk), static_cast<const float*>(d->partial),
                static_cast<float*>(d->candidates), static_cast<int64_t*>(d->metadata),
                static_cast<const int64_t*>(d->start), static_cast<uint8_t*>(d->index),
                static_cast<uint8_t*>(d->cache), static_cast<half*>(d->compact),
                static_cast<half*>(d->turned), d->groups, d->ratio, static_cast<unsigned*>(d->status)};
  return honeypot::launch(__func__, keys6_store<false>, d->rows * Blocks, Threads, a, queue);
}

int32_t attention_latent_reset(const attention_latent_reset_t* d,void* q) {
  if(bool(d->partial)!=bool(d->tails)) return honeypot::refuse(__func__,"incomplete pair state");
  int blocks=(d->rows+4)/4;
  return honeypot::launch(__func__,reset_keys,blocks<8?8:blocks,Threads,*d,q);
}

int32_t attention_latent_append(const attention_latent_append_t* d,void* q) {
  if((d->ratio==2)!=bool(d->partial)||bool(d->partial)!=bool(d->tails))
    return honeypot::refuse(__func__,"pair state required for ratio two only");
  auto* cache=static_cast<uint8_t*>(d->cache);
  const Store a{d->rows, static_cast<Work*>(d->state), static_cast<const int64_t*>(d->positions),
                static_cast<const uint8_t*>(d->valid), static_cast<const float*>(d->angles),
                static_cast<const float*>(d->norm), static_cast<const float*>(d->key_norm),
                static_cast<const float4*>(d->wk), static_cast<const float*>(d->partial),
                static_cast<float*>(d->tails), nullptr, nullptr, cache+CompressedRow, cache,
                static_cast<half*>(d->compact), static_cast<half*>(d->turned), d->groups,d->ratio,static_cast<unsigned*>(d->status)};
  return honeypot::launch(__func__,keys6_store<true>,d->rows*Blocks,Threads,a,q);
}

int32_t attention_latent_compress_pair(const attention_latent_compress_pair_t* d, void* q) {
  if (d->rows < 1 || d->rows > 8 || d->groups < 1 || d->groups > 1048576)
    return honeypot::refuse(__func__, "invalid paired round compressor shape");
  const CompressArgs a{d->rows, d->groups, 2, static_cast<const int*>(d->meta),
                       static_cast<const half*>(d->hidden), d->matrix,
                       static_cast<const float*>(d->norm), static_cast<const float*>(d->key_norm),
                       static_cast<const float4*>(d->wk), static_cast<float*>(d->tails),
                       static_cast<uint8_t*>(d->cache), static_cast<Work*>(d->state),
                       static_cast<int64_t*>(d->positions), static_cast<uint8_t*>(d->valid),
                       static_cast<float*>(d->angles), static_cast<float*>(d->partial),
                       static_cast<half*>(d->compact), static_cast<half*>(d->turned),
                       static_cast<unsigned*>(d->status)};
  auto kernel = d->rows <= Rows ? compress_pair_kernel : compress_pair8_kernel;
  return honeypot::launch_together(__func__, kernel, 2 * Wide / Outputs + 1, PairThreads, a, q);
}

int32_t attention_latent_compress_single(const attention_latent_compress_single_t* d, void* q) {
  if (d->rows < 1 || d->rows > 8 || d->groups < 1 || d->groups > 1048576)
    return honeypot::refuse(__func__, "invalid single round compressor shape");
  const CompressArgs a{d->rows, d->groups, 1, static_cast<const int*>(d->meta),
                       static_cast<const half*>(d->hidden), d->matrix,
                       static_cast<const float*>(d->norm), static_cast<const float*>(d->key_norm),
                       static_cast<const float4*>(d->wk), nullptr,
                       static_cast<uint8_t*>(d->cache), static_cast<Work*>(d->state),
                       static_cast<int64_t*>(d->positions), static_cast<uint8_t*>(d->valid),
                       static_cast<float*>(d->angles), nullptr,
                       static_cast<half*>(d->compact), static_cast<half*>(d->turned),
                       static_cast<unsigned*>(d->status)};
  auto kernel = d->rows <= Rows ? compress_single_kernel<Rows> : compress_single_kernel<8>;
  return honeypot::launch_together(__func__, kernel, Wide / Columns + 2, OneThreads, a, q);
}

namespace {
bool fill_eight_chats(const char* who, int rows, const int counts[4], const void* const metas[4],
                      void* const tails[4], void* const caches[4], bool pair, EightCompressArgs& a) {
  int chats = 0, sum = 0;
  bool ended = false;
  for (int c = 0; c < 4; ++c) {
    a.counts[c] = counts[c];
    a.starts[c] = sum;
    a.meta[c] = static_cast<const int*>(metas[c]);
    a.tails[c] = pair ? static_cast<float*>(tails[c]) : nullptr;
    a.cache[c] = static_cast<uint8_t*>(caches[c]);
    if (counts[c] < 0) return false;
    if (counts[c] == 0) {
      ended = true;
      continue;
    }
    if (ended) return false;
    if (!metas[c] || !caches[c] || (pair && !tails[c])) return false;
    sum += counts[c];
    ++chats;
  }
  if (chats < 1 || sum != rows) return false;
  a.chats = chats;
  (void)who;
  return true;
}
}  // namespace

int32_t attention_eight_compress_pair(const attention_eight_compress_pair_t* d, void* q) {
  if (d->rows < 1 || d->rows > 8 || d->groups < 1 || d->groups > 1048576)
    return honeypot::refuse(__func__, "invalid multi-chat paired compressor shape");
  EightCompressArgs a{};
  a.rows = d->rows;
  a.groups = d->groups;
  a.ratio = 2;
  const void* metas[4] = {d->meta0, d->meta1, d->meta2, d->meta3};
  void* tails[4] = {d->tails0, d->tails1, d->tails2, d->tails3};
  void* caches[4] = {d->cache0, d->cache1, d->cache2, d->cache3};
  if (!fill_eight_chats(__func__, d->rows, d->counts, metas, tails, caches, true, a))
    return honeypot::refuse(__func__, "invalid multi-chat paired counts or chat pointers");
  a.hidden = static_cast<const half*>(d->hidden);
  a.matrix = d->matrix;
  a.norm = static_cast<const float*>(d->norm);
  a.key_norm = static_cast<const float*>(d->key_norm);
  a.wk = static_cast<const float4*>(d->wk);
  a.state = static_cast<Work*>(d->state);
  a.positions = static_cast<int64_t*>(d->positions);
  a.valid = static_cast<uint8_t*>(d->valid);
  a.angles = static_cast<float*>(d->angles);
  a.partial = static_cast<float*>(d->partial);
  a.compact = static_cast<half*>(d->compact);
  a.turned = static_cast<half*>(d->turned);
  a.status = static_cast<unsigned*>(d->status);
  auto kernel = d->rows <= Rows ? eight_compress_pair_kernel : eight_compress_pair8_kernel;
  return honeypot::launch_together(__func__, kernel, 2 * Wide / Outputs + a.chats, PairThreads, a, q);
}

int32_t attention_eight_compress_single(const attention_eight_compress_single_t* d, void* q) {
  if (d->rows < 1 || d->rows > 8 || d->groups < 1 || d->groups > 1048576)
    return honeypot::refuse(__func__, "invalid multi-chat single compressor shape");
  EightCompressArgs a{};
  a.rows = d->rows;
  a.groups = d->groups;
  a.ratio = 1;
  const void* metas[4] = {d->meta0, d->meta1, d->meta2, d->meta3};
  void* tails[4] = {nullptr, nullptr, nullptr, nullptr};
  void* caches[4] = {d->cache0, d->cache1, d->cache2, d->cache3};
  if (!fill_eight_chats(__func__, d->rows, d->counts, metas, tails, caches, false, a))
    return honeypot::refuse(__func__, "invalid multi-chat single counts or chat pointers");
  a.hidden = static_cast<const half*>(d->hidden);
  a.matrix = d->matrix;
  a.norm = static_cast<const float*>(d->norm);
  a.key_norm = static_cast<const float*>(d->key_norm);
  a.wk = static_cast<const float4*>(d->wk);
  a.state = static_cast<Work*>(d->state);
  a.positions = static_cast<int64_t*>(d->positions);
  a.valid = static_cast<uint8_t*>(d->valid);
  a.angles = static_cast<float*>(d->angles);
  a.partial = nullptr;
  a.compact = static_cast<half*>(d->compact);
  a.turned = static_cast<half*>(d->turned);
  a.status = static_cast<unsigned*>(d->status);
  auto kernel = d->rows <= Rows ? eight_compress_single_kernel<Rows> : eight_compress_single_kernel<8>;
  return honeypot::launch_together(__func__, kernel, Wide / Columns + a.chats, OneThreads, a, q);
}
