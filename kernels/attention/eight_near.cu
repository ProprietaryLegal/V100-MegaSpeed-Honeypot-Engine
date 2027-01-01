// SPDX-License-Identifier: Apache-2.0
// Window-only attention (layers 0 and 1) for up to eight rows of up to four chats in one launch (from latent_near.cu).
// Eight blocks per row (<= 64 blocks), no inter-block waits, identical sums and rounding to latent_near.
#include "../common/door.hpp"
#include "../include/attention_doors.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace {
constexpr int Rows = 6, Heads = 16, Dim = 512, Keys = 128, Turn = 64, MaxChats = 4;
constexpr int Halves = 2, Half = Heads / Halves, Parts = 4, Out = Dim / Parts;
constexpr int Threads = 256, Warps = Threads / 32, Work = 4, Team = Dim / 4, Passes = Rows / (Threads / Team);
constexpr int Chains = 4, Steps = Keys / Chains, Heads4 = 4, Cols4 = 4;
constexpr int Ahead = 8;
constexpr int Pieces = Dim / 8;
constexpr float Scale = 0.04419417382415922f;
constexpr float ToLog2 = 1.4426950216293335f;

struct Chat {
  half* before;
  const int64_t* positions;
  const bool* valid;
  const float* angles;
  int rows;
  int first;
};

struct Args {
  const half* q;
  const half* low;
  const float* norm;
  const float* sink;
  half* out;
  unsigned* status;
  int rows;
  Chat chat[MaxChats];
};

__device__ __forceinline__ void row_col(float (&c)[8], uint32_t ax, uint32_t ay, uint32_t bx, uint32_t by) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7]) : "r"(ax), "r"(ay), "r"(bx), "r"(by));
}
__device__ __forceinline__ int frag_row(int lane, int i) { return (lane & 1) + (i & 2) + (lane >> 4) * 4; }
__device__ __forceinline__ int frag_col(int lane, int i) { return ((lane >> 2) & 3) * 8 + (lane & 2) + (i >> 2) * 4 + (i & 1); }
__device__ __forceinline__ half2 as_half2(uint32_t v) { return *reinterpret_cast<const half2*>(&v); }
__device__ __forceinline__ uint32_t as_bits(half2 h) { return *reinterpret_cast<const uint32_t*>(&h); }

__device__ __forceinline__ float expo(float a) {
  float z;
  asm("ex2.approx.ftz.f32 %0,%1;" : "=f"(z) : "f"(__fmul_rn(a, ToLog2)));
  return z;
}
__device__ __forceinline__ float inverse(float a) {
  float z;
  asm("rcp.approx.ftz.f32 %0,%1;" : "=f"(z) : "f"(a));
  return z;
}
__device__ __forceinline__ float root_of(float a) {
  float z;
  asm("rsqrt.approx.ftz.f32 %0,%1;" : "=f"(z) : "f"(a));
  return z;
}
__device__ __forceinline__ float add(float a, float b) { return __fadd_rn(a, b); }

__device__ __forceinline__ float trip(float x, int lowest) {
  const float a = fabsf(x);
  const int e = max(__float_as_int(a) & 0x7f800000, lowest);
  const float bias = __int_as_float(e + (20 << 23));
  return copysignf(__fsub_rn(__fadd_rn(a, bias), bias), x);
}

enum { Turns = 1, Back = 2, Rounds = 4 };
__device__ __attribute__((noinline)) uint2 finish(uint2 v, const float2* angle, int how) {
  if (how & Turns) {
    const float2 c = __ldg(angle), f = __half22float2(as_half2(v.x)), g = __half22float2(as_half2(v.y));
    float2 s = __ldg(angle + Turn / 4);
    if (how & Back) s = make_float2(__fsub_rn(0.f, s.x), __fsub_rn(0.f, s.y));
    v.x = as_bits(__floats2half2_rn(__fsub_rn(__fmul_rn(f.x, c.x), __fmul_rn(f.y, s.x)), __fadd_rn(__fmul_rn(f.x, s.x), __fmul_rn(f.y, c.x))));
    v.y = as_bits(__floats2half2_rn(__fsub_rn(__fmul_rn(g.x, c.y), __fmul_rn(g.y, s.y)), __fadd_rn(__fmul_rn(g.x, s.y), __fmul_rn(g.y, c.y))));
  }
  if (!(how & Rounds)) return v;
  const float2 f = __half22float2(as_half2(v.x)), g = __half22float2(as_half2(v.y));
  float most = fmaxf(fmaxf(fabsf(f.x), fabsf(f.y)), fmaxf(fabsf(g.x), fabsf(g.y)));
#pragma unroll
  for (int d = 16; d; d >>= 1) most = fmaxf(most, __shfl_xor_sync(~0u, most, d));
  const int lowest = ((__float_as_int(__fmul_rn(fmaxf(most, 1.0e-4f), 1.0f / 448.0f)) + 0x7fffff) & 0x7f800000) - (6 << 23);
  return make_uint2(as_bits(__floats2half2_rn(trip(f.x, lowest), trip(f.y, lowest))), as_bits(__floats2half2_rn(trip(g.x, lowest), trip(g.y, lowest))));
}

__device__ __forceinline__ float over(float x) {
#pragma unroll
  for (int i = 16; i; i >>= 1) x = add(x, __shfl_xor_sync(~0u, x, i));
  return x;
}

constexpr int K = 1024, RoomAt = 0, ProbAt = 4 * K, MadeAt = 8 * K, WindowAt = 15 * K, Line = Keys + 1, SharedBytes = WindowAt + Line * Out * 2;
static_assert(Half * Dim * 2 == MadeAt && Half * Keys * 4 == ProbAt && ProbAt + Half * Keys * 2 <= MadeAt && Chains * Half * Out * 4 <= Line * Out * 2);
static_assert(MadeAt + (Rows + 1) * Dim * 2 == WindowAt && SharedBytes + 256 <= 48 * K);

template <class T>
__device__ __forceinline__ T* in(uint8_t* shared, int at) { return reinterpret_cast<T*>(shared + at); }

__global__ void __launch_bounds__(Threads, 1) eight_near_kernel(const __grid_constant__ Args a) {
  if (!blockIdx.x && a.rows < 8) {
    uint4* const tail = reinterpret_cast<uint4*>(a.out + size_t(a.rows) * Heads * Dim);
    const int n = (8 - a.rows) * (Heads * Dim / 8);
    for (int i = threadIdx.x; i < n; i += Threads) tail[i] = make_uint4(0, 0, 0, 0);
  }
  extern __shared__ __align__(16) uint8_t shared[];
  __shared__ bool kept[Keys];
  __shared__ float sums[Passes][Warps];
  uint4* const room = in<uint4>(shared, RoomAt);
  uint2* const made = in<uint2>(shared, MadeAt);
  uint4* const window = in<uint4>(shared, WindowAt);
  float* const score = in<float>(shared, RoomAt);
  half* const prob = in<half>(shared, ProbAt);
  float4* const partial = in<float4>(shared, WindowAt);

  const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
  const int round_row = blockIdx.x / (Halves * Parts), head0 = blockIdx.x / Parts % Halves * Half, part = blockIdx.x % Parts;
  const int at = t % Team, second = t / Team;
  const int r = (lane & 3) + (lane >> 4) * 4, group = (lane >> 2) & 3;
  const int mine = warp * 32 + group * 8 + r;
  const bool work = warp < Work;

  int c = 0;
#pragma unroll
  for (int k = 1; k < MaxChats; ++k)
    if (a.chat[k].rows > 0 && round_row >= a.chat[k].first) c = k;
  const Chat& ch = a.chat[c];
  const int chat_rows = ch.rows;
  const int first = ch.first;
  const int row = round_row - first;
  const int passes = (chat_rows + 1) >> 1;

  const float2* const angles = reinterpret_cast<const float2*>(ch.angles);
  const int64_t start = ch.positions[0], here = ch.positions[row];
  const bool good = uint64_t(here) < 1048576 && uint64_t(start) < 1048576 && here == start + row;
  if (ch.valid[row] && !good && !t) atomicCAS(a.status, 0u, 14u);
  const int pos = good ? int(here) - (work ? Keys - 1 - mine : 0) : -1;
  const int own = good ? pos - int(start) : -1;
  half* lies = ch.valid[row] && pos >= 0 ? ch.before + (pos & 255) * Dim : nullptr;
  const bool fresh = lies && own >= 0 && own < chat_rows;
  const uint4* const far = work && !fresh ? reinterpret_cast<const uint4*>(lies) : nullptr;
  uint4 key[Ahead];
  if (far)
#pragma unroll
    for (int i = 0; i < Ahead; ++i) key[i] = __ldg(far + i);
  {
    const uint4* query = reinterpret_cast<const uint4*>(a.q) + (round_row * Heads + head0 + (t & 7)) * Pieces + (t >> 3);
    const uint2* low = reinterpret_cast<const uint2*>(a.low + size_t(first) * Dim) + second * Team + at;
    const uint4 q0 = __ldg(query), q1 = __ldg(query + 32);
    uint2 raw[Passes];
#pragma unroll
    for (int p = 0; p < Passes; ++p) {
      const int j = 2 * p + second;
      raw[p] = j < chat_rows ? __ldg(low + 2 * p * Team) : make_uint2(0, 0);
    }
    room[t] = q0, room[Threads + t] = q1;
#pragma unroll
    for (int p = 0; p < Passes; ++p)
      if (2 * p + second < chat_rows) made[(2 * p + second) * Team + at] = raw[p];
  }
  const float4 by = __ldg(reinterpret_cast<const float4*>(a.norm) + at);
#pragma unroll 1
  for (int p = 0; p < passes; ++p) {
    const int j = 2 * p + second;
    uint2* const to = made + j * Team + at;
    const float2 f = j < chat_rows ? __half22float2(as_half2(to->x)) : make_float2(0.f, 0.f);
    const float2 g = j < chat_rows ? __half22float2(as_half2(to->y)) : make_float2(0.f, 0.f);
    const float sum = over(add(add(add(__fmul_rn(f.x, f.x), __fmul_rn(f.y, f.y)), __fmul_rn(g.x, g.x)), __fmul_rn(g.y, g.y)));
    if (!lane) sums[p][warp] = sum;
    __syncthreads();
    if (j < chat_rows) {
      const float* s = sums[p] + second * 4;
      const float root = root_of(add(__fmul_rn(add(add(s[0], s[2]), add(s[1], s[3])), 1.f / Dim), 1.0e-20f));
      const uint2 normed = make_uint2(as_bits(__floats2half2_rn(__fmul_rn(__fmul_rn(f.x, root), by.x), __fmul_rn(__fmul_rn(f.y, root), by.y))),
                                      as_bits(__floats2half2_rn(__fmul_rn(__fmul_rn(g.x, root), by.z), __fmul_rn(__fmul_rn(g.y, root), by.w))));
      const int pair = at - (Team - Turn / 4);
      *to = finish(normed, angles + j * (Turn / 2) + pair, pair >= 0 ? Turns | Rounds : Rounds);
    }
  }
  if (t < Half * Turn / 4) {
    uint2* q = reinterpret_cast<uint2*>(room + (Pieces - Turn / 8 + (t >> 4)) * Half + ((t >> 1) & 7)) + (t & 1);
    *q = finish(*q, angles + row * (Turn / 2) + (t >> 4) * 2 + (t & 1), Turns);
    made[Rows * Team + t] = make_uint2(0, 0);
  }
  __syncthreads();

  float c_acc[8] = {};
  if (work) {
    kept[mine] = lies;
    const uint4* const from = far ? far : reinterpret_cast<const uint4*>(made + (lies ? own : Rows) * Team);
    if (!far)
#pragma unroll
      for (int i = 0; i < Ahead; ++i) key[i] = from[i];
    uint4* column = window + mine - part * (Out / 8) * Line;
#pragma unroll 1
    for (int s = 0; s < Pieces; s += Ahead, column += Ahead * Line) {
      const bool keeps = s / (Out / 8) == part;
#pragma unroll
      for (int i = 0; i < Ahead; ++i) {
        const uint4 x = room[(s + i) * Half + r], k = key[i];
        row_col(c_acc, x.x, x.y, k.x, k.y);
        row_col(c_acc, x.z, x.w, k.z, k.w);
        if (keeps) column[i * Line] = k;
        if (s + Ahead < Pieces) key[i] = from[s + Ahead + i];
      }
    }
  } else if (blockIdx.x % (Halves * Parts) == 0 && t < Threads / 2 + Pieces && lies) {
    reinterpret_cast<uint4*>(lies)[at] = reinterpret_cast<const uint4*>(made + row * Team)[at];
  }
  __syncthreads();
  if (work) {
#pragma unroll
    for (int i = 0; i < 8; i += 2) *reinterpret_cast<float2*>(score + frag_row(lane, i) * Keys + warp * 32 + frag_col(lane, i)) = make_float2(c_acc[i], c_acc[i + 1]);
  }
  __syncthreads();
  {
    const float sink = __ldg(a.sink + head0 + warp);
    float e[4], sum[4], peak = sink;
    const int own_key = lane;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const int k = p * 32 + own_key;
      e[p] = kept[k] ? __fmul_rn(Scale, score[warp * Keys + k]) : -INFINITY;
      peak = fmaxf(peak, e[p]);
    }
#pragma unroll
    for (int d = 16; d; d >>= 1) peak = fmaxf(peak, __shfl_xor_sync(~0u, peak, d));
#pragma unroll
    for (int p = 0; p < 4; ++p) e[p] = expo(__fsub_rn(e[p], peak)), sum[p] = over(e[p]);
    const float share = inverse(add(add(add(sum[0], sum[2]), add(sum[1], sum[3])), expo(__fsub_rn(sink, peak))));
#pragma unroll
    for (int p = 0; p < 4; ++p) prob[(p * 32 + own_key) * Half + warp] = __float2half_rn(__fmul_rn(e[p], share));
  }
  __syncthreads();
  const int chain = warp >> 1, four = warp & 1;
  float sum4[Heads4][Cols4] = {};
  {
    const uint2* w = reinterpret_cast<const uint2*>(prob) + chain * Steps * 2 + four;
    const uint2* column = reinterpret_cast<const uint2*>(window + (lane >> 1) * Line + chain * Steps) + (lane & 1);
#pragma unroll 2
    for (int k = 0; k < Steps; ++k, w += 2, column += 2) {
      const uint2 x = *w, v = *column;
      const float2 p0 = __half22float2(as_half2(x.x)), p1 = __half22float2(as_half2(x.y)), v0 = __half22float2(as_half2(v.x)), v1 = __half22float2(as_half2(v.y));
      const float p[Heads4] = {p0.x, p0.y, p1.x, p1.y}, y[Cols4] = {v0.x, v0.y, v1.x, v1.y};
#pragma unroll
      for (int h = 0; h < Heads4; ++h)
#pragma unroll
        for (int i = 0; i < Cols4; ++i) sum4[h][i] = fmaf(p[h], y[i], sum4[h][i]);
    }
  }
  __syncthreads();
#pragma unroll
  for (int h = 0; h < Heads4; ++h) partial[((chain * 2 + four) * Heads4 + h) * (Out / 4) + lane] = make_float4(sum4[h][0], sum4[h][1], sum4[h][2], sum4[h][3]);
  __syncthreads();
  float4 whole = partial[warp * (Out / 4) + lane];
#pragma unroll
  for (int b = 1; b < Chains; ++b) {
    const float4 v = partial[(b * Half + warp) * (Out / 4) + lane];
    whole = make_float4(add(whole.x, v.x), add(whole.y, v.y), add(whole.z, v.z), add(whole.w, v.w));
  }
  const int pair = part * Out / 4 + lane - (Team - Turn / 4);
  reinterpret_cast<uint2*>(a.out + (size_t(round_row) * Heads + head0 + warp) * Dim + part * Out)[lane] =
      finish(make_uint2(as_bits(__floats2half2_rn(whole.x, whole.y)), as_bits(__floats2half2_rn(whole.z, whole.w))), angles + row * (Turn / 2) + pair,
             pair >= 0 ? Turns | Back | Rounds : Rounds);
}
}  // namespace

static honeypot::Kernels ready(SharedBytes, eight_near_kernel);

int32_t attention_eight_near(const attention_eight_near_t* d, void* queue) {
  if (d->rows < 1 || d->rows > 8) return honeypot::refuse(__func__, "rows must be 1..8");

  void* const rings[MaxChats] = {d->ring0, d->ring1, d->ring2, d->ring3};
  const void* const positions[MaxChats] = {d->positions0, d->positions1, d->positions2, d->positions3};
  const void* const valids[MaxChats] = {d->valid0, d->valid1, d->valid2, d->valid3};
  const void* const angles[MaxChats] = {d->angles0, d->angles1, d->angles2, d->angles3};

  Args a{};
  a.q = static_cast<const half*>(d->query);
  a.low = static_cast<const half*>(d->raw);
  a.norm = static_cast<const float*>(d->norm);
  a.sink = static_cast<const float*>(d->sink);
  a.out = static_cast<half*>(d->output);
  a.status = static_cast<unsigned*>(d->status);
  a.rows = d->rows;

  int sum = 0;
  bool ended = false;
  for (int c = 0; c < MaxChats; ++c) {
    const int n = d->counts[c];
    if (n < 0 || n > Rows) return honeypot::refuse(__func__, "chat row count must be 0..6");
    if (n == 0) {
      if (c == 0) return honeypot::refuse(__func__, "first chat must have at least one row");
      ended = true;
      continue;
    }
    if (ended) return honeypot::refuse(__func__, "nonzero chat count after zero");
    if (!rings[c] || !positions[c] || !valids[c] || !angles[c])
      return honeypot::refuse(__func__, "missing per-chat pointer for active chat");
    a.chat[c].before = static_cast<half*>(rings[c]);
    a.chat[c].positions = static_cast<const int64_t*>(positions[c]);
    a.chat[c].valid = static_cast<const bool*>(valids[c]);
    a.chat[c].angles = static_cast<const float*>(angles[c]);
    a.chat[c].rows = n;
    a.chat[c].first = sum;
    sum += n;
  }
  if (sum != d->rows) return honeypot::refuse(__func__, "sum of chat counts must equal rows");

  return honeypot::launch(__func__, eight_near_kernel, d->rows * Halves * Parts, Threads, a, queue);
}
