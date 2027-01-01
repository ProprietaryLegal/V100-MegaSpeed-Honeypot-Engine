// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Second half of a resident DeepSeek layer for a multi-chat round of up to eight rows, in one launch.
// Same arithmetic, reduction order, and bit-exact outputs as experts/six.cu (widened from Rows=6/Routes=36 to Rows=8/Routes=48).
#include "../common/balance.cuh"
#include "../common/count.cuh"
#include "../common/door.hpp"
#include "../common/five.cuh"
#include "../common/tensor.cuh"
#include "../common/warp.cuh"
#include "../include/experts_doors.h"
#include "placed.cuh"
#ifdef HONEYPOT_CREW_EIGHT
#include "crew_exl3.cuh"
#endif

#include <climits>

namespace {
using namespace honeypot;
#ifdef HONEYPOT_CREW_EIGHT
using Args = experts_crew_eight_t;
#else
using Args = experts_eight_moe_t;
#endif
constexpr int Rows = 8, Picks = 6, Routes = Rows * Picks, Experts = 384;
constexpr int Hidden = 5120, Middle = 576, Panel = 32;
constexpr int Crew = 160, Threads = 256, Warps = Threads / 32;
constexpr int Ups = 2 * Middle / Panel, Downs = Hidden / Panel / Warps;

template <class T>
__device__ __forceinline__ const T* at(const void* p) {
  return static_cast<const T*>(p);
}

struct alignas(16) Job {
  int16_t expert;
  uint8_t first, rows;
  uint32_t row, pick;  // 8 x 4-bit fields fit up to 8 rows per expert
  int32_t jobs;
  __device__ __forceinline__ int row_of(int i) const { return row >> 4 * min(i, rows - 1) & 15; }
  __device__ __forceinline__ int route_of(int i) const { return (row >> 4 * i & 15) * Picks + (pick >> 4 * i & 15); }
};
static_assert(sizeof(Job) == 16);

struct Parts {
  float2 of[Warps][Rows][16];
  __device__ __forceinline__ static int turned(int row, int pair) { return pair ^ ((row & 1) * 2); }
  __device__ __forceinline__ void put(int part, const Tile& t, int rows) {
    const int lane = threadIdx.x & 31;
    const float2 v[4] = {{t.v0, t.v1}, {t.v2, t.v3}, {t.v4, t.v5}, {t.v6, t.v7}};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int row = (lane & 1) + 2 * (i & 1) + (lane >> 4) * 4, pair = (lane & 12) + (lane & 2) / 2 + (i >> 1) * 2;
      if (row < rows) of[part][row][turned(row, pair)] = v[i];
    }
  }
  __device__ __forceinline__ float2 sum(int row, int pair) const {
    float2 v{};
#pragma unroll
    for (int k = 0; k < Warps; ++k) {
      const float2 q = of[k][row][turned(row, pair)];
      v.x += q.x, v.y += q.y;
    }
    return v;
  }
};

struct Hall {
  union {
    alignas(16) half2 in[Rows][Middle / 2];
    Parts parts;
  };
  Job jobs[1 + Routes];
  int task;
#ifdef HONEYPOT_CREW_EIGHT
  int exl_jobs, exl_ups;
#endif
};

__device__ __forceinline__ void store_once(void* to, float2 v) {
#ifdef HONEYPOT_CREW_EIGHT
  __stcs(static_cast<unsigned*>(to), as_bits(__floats2half2_rn(v.x, v.y)));
#else
  *static_cast<unsigned*>(to) = as_bits(__floats2half2_rn(v.x, v.y));
#endif
}

__device__ __forceinline__ void eight_nibbles(uint32_t codes, uint32_t* out) {
  const uint32_t evens = ((codes << 4) & 0x80808080u) | ((codes << 1) & 0x0e0e0e0eu), odds = (codes & 0x80808080u) | ((codes >> 3) & 0x0e0e0e0eu);
  out[0] = __byte_perm(evens, 0, 0x2404), out[1] = __byte_perm(odds, 0, 0x2404);
  out[2] = __byte_perm(evens, 0, 0x3414), out[3] = __byte_perm(odds, 0, 0x3414);
}

__device__ __forceinline__ void sixteen(Tile& sum, uint4 a, uint4 b, uint2 codes, half2 scale) {
  uint32_t w[8];
  eight_nibbles(codes.x, w), eight_nibbles(codes.y, w + 4);
#pragma unroll
  for (int i = 0; i < 8; ++i) w[i] = as_bits(__hmul2(as_halves(w[i]), scale));
  sum.add_row_column(make_uint2(a.x, a.y), make_uint2(w[0], w[1]));
  sum.add_row_column(make_uint2(a.z, a.w), make_uint2(w[2], w[3]));
  sum.add_row_column(make_uint2(b.x, b.y), make_uint2(w[4], w[5]));
  sum.add_row_column(make_uint2(b.z, b.w), make_uint2(w[6], w[7]));
}
__device__ __forceinline__ void thirty_two(Tile& sum, const uint4 (&in)[4], const uint32_t (&w)[16]) {
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    sum.add_row_column(make_uint2(in[j].x, in[j].y), make_uint2(w[4 * j], w[4 * j + 1]));
    sum.add_row_column(make_uint2(in[j].z, in[j].w), make_uint2(w[4 * j + 2], w[4 * j + 3]));
  }
}

__device__ __forceinline__ int self() {
  int t;
  asm volatile("mov.u32 %0, %%tid.x;" : "=r"(t));
  return t;
}
__device__ __forceinline__ int line_of(int lane) { return (lane & 3) + (lane >> 4) * 4; }

__device__ __forceinline__ Tile routed_up(const Args& a, const Job& job, int tile) {
  constexpr int Groups = Hidden / 16;
  const int t = self(), lane = t & 31, warp = t >> 5;
  const uint2* codes;
  const uint2* scales;
#ifdef HONEYPOT_CREW_EIGHT
  const int place = placed::slot(a, job.expert);
  placed::planes<false>(a, place >= 0 ? place : 0, codes, scales);
  const int n = tile;
#else
  const int n = job.expert * Ups + tile;
  codes = at<uint2>(a.up);
  scales = at<uint2>(a.up_scale);
#endif
  codes += (n * Groups + warp * 40) * 32 + lane;
  const uint4* x = at<uint4>(a.hidden) + job.row_of(line_of(lane)) * (Hidden / 8) + warp * 80;
  Tile sum;
  sum.clear();
  const uint2 word = __ldcs(scales + (n * placed::GateStretches + warp) * 32 + lane);
  const placed::Scales twenty(word, 0);
#pragma unroll 4
  for (int j = 0; j < 20; ++j) {
    uint2 v[2];
    uint4 in[4];
#pragma unroll
    for (int i = 0; i < 2; ++i) v[i] = __ldcs(codes + j * 64 + i * 32);
#pragma unroll
    for (int i = 0; i < 4; ++i) in[i] = x[4 * j + i];
    const half2 sc = as_halves(twenty[j]);
    sixteen(sum, in[0], in[1], v[0], sc);
    sixteen(sum, in[2], in[3], v[1], sc);
  }
  return sum;
}

struct Halves {
  Tile lower, upper;
};
__device__ __forceinline__ Halves shared_up(const Args& a, int tile) {
  constexpr int Groups = Hidden / 128, Half = Groups / 2, Own = Groups / Warps;
  const int t = self(), lane = t & 31, warp = t >> 5, second = tile >= Ups / 2;
  const five::Plane plane{at<uint4>(second ? a.codes1 : a.codes0), at<uint4>(second ? a.high1 : a.high0), at<uint4>(second ? a.scale1 : a.scale0)};
  const uint4* x = at<uint4>(a.hidden) + min(line_of(lane), a.rows - 1) * (Hidden / 8);
  const int from = (tile - second * (Ups / 2)) * Groups, lower = warp < 4 ? 3 : 2;
  const auto group_of = [&](int k) { return k < lower ? warp + 8 * k : Half + 7 - warp + 8 * (k - lower); };
  uint4 code[2], high{}, scale{}, next[2]{}, next_high{}, next_scale{};
  const auto ask = [&](int half) {
    const int group = from + group_of(half / 2);
#pragma unroll
    for (int i = 0; i < 2; ++i) next[i] = __ldcs(plane.codes + (group * 4 + (half & 1) * 2 + i) * 32 + lane);
    if (!(half & 1)) next_high = __ldcs(plane.high + group * 32 + lane), next_scale = __ldcs(plane.scale + group * 32 + lane);
  };
  Tile sum, below;
  sum.clear(), below.clear();
  ask(0);
#pragma unroll 1
  for (int half = 0; half < 2 * Own; ++half) {
    if (half == 2 * lower) below = sum, sum.clear();
    code[0] = next[0], code[1] = next[1];
    if (half & 1) high.x = high.z, high.y = high.w, scale.x = scale.z, scale.y = scale.w;
    else high = next_high, scale = next_scale;
    if (half + 1 < 2 * Own) ask(half + 1);
    const uint4* place = x + group_of(half / 2) * 16 + (half & 1) * 8;
#pragma unroll
    for (int step = 0; step < 2; ++step) {
      uint4 in[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) in[j] = place[4 * step + j];
      uint32_t w[16];
      five::unpack(code[step], step ? high.y : high.x, step ? scale.y : scale.x, w);
      thirty_two(sum, in, w);
    }
  }
  return {below, sum};
}

__device__ __forceinline__ float activated(float g, float u) {
  g = g > 10.f ? 10.f : g;
  u = u > 10.f ? 10.f : u;
  u = u < -10.f ? -10.f : u;
  return __fmul_rn(__fdiv_rn(g, __fadd_rn(1.f, expf(-g))), u);
}

struct Inputs {
  static constexpr int Pairs = Middle / 2, Rest = Pairs - Threads;  // 288 - 256 = 32; 256 / 32 = 8 warps = 8 rows!
  half2 gate[1 + Rows]{}, up[1 + Rows]{};
  __device__ __forceinline__ static int row_of(int k) { return k ? k - 1 : threadIdx.x / Rest; }
  __device__ __forceinline__ static int pair_of(int k) { return k ? threadIdx.x : Threads + threadIdx.x % Rest; }
  __device__ __forceinline__ void ask(const half2* from, int rows) {
#pragma unroll
    for (int k = 0; k <= Rows; ++k)
      if (row_of(k) < rows) {
        const half2* one = from + row_of(k) * Middle + pair_of(k);
        gate[k] = one[0], up[k] = one[Pairs];
      }
  }
  __device__ __forceinline__ void put(half2 (&in)[Rows][Pairs], int rows) {
#pragma unroll 1
    for (int k = 0; k <= rows; ++k) {
      const float2 g = __half22float2(gate[0]), u = __half22float2(up[0]);
      if (row_of(k) < rows) in[row_of(k)][pair_of(k)] = __floats2half2_rn(activated(g.x, u.x), activated(g.y, u.y));
#pragma unroll
      for (int i = 1; i <= Rows; ++i) gate[i - 1] = gate[i], up[i - 1] = up[i];
    }
  }
};

struct RoutedDown {
  static constexpr int Groups = Middle / 16, Steps = 5;
  const uint2* codes;
  uint2 word;
  struct Five {
    uint2 code[Steps];
  } held[2];
  __device__ __forceinline__ Five asked(int begin) const {
    Five f{};
    const uint2* from = codes + begin * 32;
    f.code[0] = __ldcs(from);
    if (begin + 1 < Groups) {
#pragma unroll
      for (int i = 1; i < Steps; ++i) f.code[i] = __ldcs(from + i * 32);
    }
    return f;
  }
  __device__ __forceinline__ void ask(const Args& a, int expert, int tile) {
    const uint2* scales;
#ifdef HONEYPOT_CREW_EIGHT
    const int place = placed::slot(a, expert);
    placed::planes<true>(a, place >= 0 ? place : 0, codes, scales);
    const int lane = threadIdx.x & 31, n = tile;
#else
    codes = at<uint2>(a.down);
    scales = at<uint2>(a.down_scale);
    const int lane = threadIdx.x & 31, n = expert * (Hidden / Panel) + tile;
#endif
    codes += n * Groups * 32 + lane;
    word = __ldcs(scales + n * 32 + lane);
    held[0] = asked(0), held[1] = asked(Steps);
  }
  __device__ __forceinline__ Tile sum(const uint4* in) {
    Tile sum;
    sum.clear();
#pragma unroll 1
    for (int begin = 0; begin < Groups; begin += Steps) {
      const placed::Scales scale(word, begin / 2);
      const half2 first = as_halves(scale[0]), second = as_halves(scale[1]), third = as_halves(scale[2]);
      const auto step = [&](Tile& t, int i, half2 scale) { sixteen(t, in[2 * (begin + i)], in[2 * (begin + i) + 1], held[0].code[i], scale); };
      const bool odd = begin % 2;
      Tile part;
      part.clear();
      step(part, 0, first);
      if (begin + 1 < Groups) step(part, 1, odd ? second : first), step(part, 2, second), step(part, 3, odd ? third : second), step(part, 4, third);
      sum.add(part);
      held[0] = held[1];
      if (begin + 2 * Steps < Groups) held[1] = asked(begin + 2 * Steps);
    }
    return sum;
  }
};

struct Codes {
  uint32_t word[5];
  float step, offset;
  __device__ __forceinline__ float weight(int place) const {
    uint32_t bits;
    if (place < 30) {
      const int from = 2 + 5 * (place % 6), left = 19 - from;
      bits = (left >= 0 ? word[place / 6] << (left >= 0 ? left : 0) : word[place / 6] >> (left < 0 ? -left : 0)) & 0xf80000u;
    } else if (place == 30) {
      bits = (word[0] & 3) << 19 | (word[1] & 3) << 21 | (word[2] & 1) << 23;
    } else {
      bits = (word[2] & 2) << 18 | (word[3] & 3) << 20 | (word[4] & 3) << 22;
    }
    return __fmaf_rn(__uint_as_float(bits), step, offset);
  }
};

struct SharedDown {
  static constexpr int Groups = Middle / 32, Ahead = 3;
  const uint4* low;
  const float2* step;
  const uint32_t* top;
  Codes held[Ahead];
  __device__ __forceinline__ Codes asked(int group) const {
    const uint4 l = __ldcs(low + group * 32);
    const float2 s = __ldcs(step + group * 32);
    return {{l.x, l.y, l.z, l.w, __ldcs(top + group * 32)}, s.x, s.y};
  }
  __device__ __forceinline__ void ask(const Args& a, int tile) {
    const int place = tile * Groups * 32 + (threadIdx.x & 31);
    low = at<uint4>(a.low) + place, step = at<float2>(a.step) + place, top = at<uint32_t>(a.top) + place;
#pragma unroll
    for (int i = 0; i < Ahead; ++i) held[i] = asked(i);
  }
  __device__ __forceinline__ Tile sum(const uint4* in) {
    Tile sum;
    sum.clear();
#pragma unroll 1
    for (int group = 0; group < Groups; ++group) {
      uint32_t w[16];
#pragma unroll
      for (int k = 0; k < 16; ++k) w[k] = as_bits(__floats2half2_rn(held[0].weight(2 * k), held[0].weight(2 * k + 1)));
#pragma unroll
      for (int i = 1; i < Ahead; ++i) held[i - 1] = held[i];
      if (group + Ahead < Groups) held[Ahead - 1] = asked(group + Ahead);
      const uint4* four = in + 4 * group;
      thirty_two(sum, {four[0], four[1], four[2], four[3]}, w);
    }
    return sum;
  }
};

constexpr unsigned Fault = 21;
constexpr int Fifths = 5, Set = 128, Sets = Threads / Set, Scored = Experts * Fifths / Crew, Line = Hidden / 8;
constexpr int Choosers = Rows, Thirds = 3, Own = Experts / Thirds / 32;
constexpr int Choices = Crew, Late = Choices + Choosers, SharedUps = Late + 1, Chosen = SharedUps + Ups;
constexpr int Ahead = 2;
static_assert(Scored == 12 && Fifths * Set * 8 == Hidden && Warps >= Thirds && Warps >= Rows && Chosen == 205);
enum { Ups0 = 1, Scores = 1 + 1 + Routes, Choice, Plan, Through, Counts };
static_assert(Counts <= 64);

__device__ __forceinline__ void until_pause(const unsigned* count, unsigned wanted, void* status, unsigned fault) {
  uint64_t end = 0;
  for (unsigned looks = 1;; ++looks) {
    unsigned there;
    asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(there) : "l"(count) : "memory");
    if (there >= wanted) {
      asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(there) : "l"(count) : "memory");
      return;
    }
    __nanosleep(32);
    if (looks & 63) continue;
    uint64_t now;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
    if (!end) end = now + Patience;
    if (now > end) {
      atomicCAS(static_cast<unsigned*>(status), 0u, fault);
      return;
    }
  }
}

__device__ __forceinline__ float score_of(float g) {
  float s = g;
  if (!(g > 20.f)) {
    float ex;
    asm("ex2.approx.f32 %0,%1;" : "=f"(ex) : "f"(__fmul_rn(fminf(g, 20.f), __uint_as_float(0x3fb8aa3bu))));
    s = logf(__fadd_rn(1.f, ex));
  }
  asm("sqrt.approx.ftz.f32 %0,%1;" : "=f"(s) : "f"(s));
  return s;
}

// Eight rows of a warp's chains, joined 16 8 4 2 1 apart. Lane 4 (row / 4) + 8 (row / 2 % 2) + 16 (row % 2) gets `row`.
__device__ __forceinline__ float joined(const float (&d)[Rows], int lane) {
  float s[Rows / 2];
#pragma unroll
  for (int k = 0; k < Rows / 2; ++k) {
    const float keep = lane & 16 ? d[2 * k + 1] : d[2 * k], give = lane & 16 ? d[2 * k] : d[2 * k + 1];
    s[k] = __fadd_rn(keep, __shfl_xor_sync(~0u, give, 16));
  }
  const float low = __fadd_rn(lane & 8 ? s[1] : s[0], __shfl_xor_sync(~0u, lane & 8 ? s[0] : s[1], 8));
  const float high = __fadd_rn(lane & 8 ? s[3] : s[2], __shfl_xor_sync(~0u, lane & 8 ? s[2] : s[3], 8));
  float t = __fadd_rn(lane & 4 ? high : low, __shfl_xor_sync(~0u, lane & 4 ? low : high, 4));
  t = __fadd_rn(t, __shfl_xor_sync(~0u, t, 2));
  return __fadd_rn(t, __shfl_xor_sync(~0u, t, 1));
}

struct Found {
  int order, expert;
};
union Before {
  float sums[Scored][Rows][Set / 32];
  struct {
    float score[Experts];
    Found list[Thirds][Picks];
    float best[Picks];
    int expert[Picks];
    bool last;
  } choosing;
  struct {
    int key[Routes], sorted[Routes];
  } plan;
};
static_assert(sizeof(Before) <= sizeof(Parts));

__device__ __forceinline__ void score(const Args& a, float (&sums)[Scored][Rows][Set / 32], int task) {
  constexpr int Per = Scored / Sets, Chain = 8;
  const int t = threadIdx.x, lane = t & 31, set = t / Set, place = t % Set, fifth = task / (Crew / Fifths), first = task % (Crew / Fifths) * Scored;
  const uint4* from = at<uint4>(a.hidden) + fifth * Set + place;
  const uint4* w = at<uint4>(a.router) + (first + set) * Line + fifth * Set + place;
  uint4 v[Rows], b[Ahead];
#pragma unroll
  for (int r = 0; r < Rows; ++r) v[r] = from[min(r, a.rows - 1) * Line];
#pragma unroll
  for (int e = 0; e < Ahead; ++e) b[e] = __ldcs(w + e * Sets * Line);
  float value[Rows][Chain];
#pragma unroll
  for (int r = 0; r < Rows; ++r)
#pragma unroll
    for (int i = 0; i < Chain; ++i) value[r][i] = __half2float(reinterpret_cast<const half*>(&v[r])[i]);
  const int row = lane >> 4 | (lane >> 3 & 1) << 1 | (lane >> 2 & 1) << 2;
  const bool keeps = !(lane & 3);
#pragma unroll 1
  for (int e = 0; e < Per; ++e) {
    const uint4 weight4 = b[0];
#pragma unroll
    for (int i = 0; i + 1 < Ahead; ++i) b[i] = b[i + 1];
    if (e + Ahead < Per) b[Ahead - 1] = __ldcs(w + (e + Ahead) * Sets * Line);
    float dot[Rows] = {};
#pragma unroll
    for (int i = 0; i < Chain; ++i) {
      const unsigned two = reinterpret_cast<const unsigned*>(&weight4)[i / 2];
      const float weight = __uint_as_float(i & 1 ? two & 0xffff0000u : two << 16);
#pragma unroll
      for (int r = 0; r < Rows; ++r) dot[r] = fmaf(value[r][i], weight, dot[r]);
    }
    const float sum = joined(dot, lane);
    if (keeps) sums[set + e * Sets][row][place >> 5] = sum;
  }
  __syncthreads();
  if (const int slot = t / Rows, r = t % Rows; slot < Scored) {
    const float4 q = *reinterpret_cast<const float4*>(sums[slot][r]);
    static_cast<float*>(a.scores)[(fifth * Rows + r) * Experts + first + slot] = __fadd_rn(__fadd_rn(q.x, q.z), __fadd_rn(q.y, q.w));
  }
}

__device__ __forceinline__ void choose_one(const Args& a, decltype(Before::choosing)& in, int row) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int first = warp * (Experts / Thirds) + lane * Own;
  if (warp < Thirds) {
    const float4 bias = *reinterpret_cast<const float4*>(at<float>(a.bias) + first);
    float4 part[Fifths];
#pragma unroll
    for (int f = 0; f < Fifths; ++f) part[f] = *reinterpret_cast<const float4*>(at<float>(a.scores) + (f * Rows + row) * Experts + first);
    int order[Own], at_[Own];
#pragma unroll
    for (int i = 0; i < Own; ++i) {
      float total = 0.f;
#pragma unroll
      for (int f = 0; f < Fifths; ++f) total = __fadd_rn(total, reinterpret_cast<const float*>(&part[f])[i]);
      const float s = score_of(total);
      const int o = __float_as_int(__fadd_rn(s, reinterpret_cast<const float*>(&bias)[i]));
      order[i] = o >= 0 ? o : o ^ INT_MAX, at_[i] = first + i;
      in.score[first + i] = s;
    }
#pragma unroll
    for (int step = 0; step < Own; ++step)
#pragma unroll
      for (int i = step & 1; i + 1 < Own; i += 2) {
        const bool up = order[i + 1] > order[i];
        const int o = order[i], p = at_[i];
        order[i] = up ? order[i + 1] : o, at_[i] = up ? at_[i + 1] : p;
        order[i + 1] = up ? o : order[i + 1], at_[i + 1] = up ? p : at_[i + 1];
      }
#pragma unroll 1
    for (int j = 0; j < Picks; ++j) {
      int most = order[0];
#pragma unroll
      for (int d = 16; d; d /= 2) most = max(most, __shfl_xor_sync(~0u, most, d));
      const int who = __ffs(__ballot_sync(~0u, order[0] == most)) - 1;
      const int expert = __shfl_sync(~0u, at_[0], who);
      if (!lane) in.list[warp][j] = {most, expert};
      const bool mine = lane == who;
#pragma unroll
      for (int i = 0; i + 1 < Own; ++i) order[i] = mine ? order[i + 1] : order[i], at_[i] = mine ? at_[i + 1] : at_[i];
      order[Own - 1] = mine ? INT_MIN : order[Own - 1];
    }
  }
  __syncthreads();
  if (warp < Thirds && lane < Picks) {
    const Found own = in.list[warp][lane];
    int place = lane;
#pragma unroll
    for (int other = 1; other < Thirds; ++other) {
      const int p = (warp + other) % Thirds, tie = p < warp;
#pragma unroll
      for (int j = 0; j < Picks; ++j) {
        const int o = in.list[p][j].order;
        place += o > own.order || (tie && o == own.order);
      }
    }
    if (place < Picks) in.best[place] = in.score[own.expert], in.expert[place] = own.expert;
  }
  __syncthreads();
  if (!warp && lane < Picks) {
    const float* c = in.best;
    const float total = __fadd_rn(__fadd_rn(__fadd_rn(c[0], c[4]), c[2]), __fadd_rn(__fadd_rn(c[1], c[5]), c[3]));
    const float mine = c[lane], below = __fadd_rn(total, 1e-20f);
    float part;
    asm("div.full.f32 %0,%1,%2;" : "=f"(part) : "f"(mine), "f"(below));
    static_cast<float*>(a.weights)[row * Picks + lane] = __fmul_rn(part, 1.5f);
    static_cast<int*>(a.ids)[row * Picks + lane] = in.expert[lane];
  }
  __syncthreads();
}

__device__ __forceinline__ void plan(const Args& a, decltype(Before::plan)& in) {
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
  int routes = a.rows * Picks;
#ifdef HONEYPOT_CREW_EIGHT
  const int id = t < routes ? static_cast<const volatile int*>(a.ids)[t] : Experts;
  const bool bad_id = t < routes && static_cast<unsigned>(id) >= static_cast<unsigned>(Experts);
  if (bad_id) atomicCAS(static_cast<unsigned*>(a.status), 0u, crew_exl3::FaultBadExpert);
  const bool skip = t < routes && (bad_id || placed::slot(a, id) < 0);
  if (t < Routes) in.key[t] = ((t >= routes || skip ? Experts : id) << 6) + t;
  routes -= __syncthreads_count(skip);
#else
  if (t < Routes) in.key[t] = ((t < routes ? static_cast<const volatile int*>(a.ids)[t] : Experts) << 6) + t;
#endif
  __syncthreads();
  const int k = in.key[lane], h = lane < Routes - 32 ? in.key[32 + lane] : INT_MAX;
#pragma unroll
  for (int i = 0; i < Routes; i += Warps) {
    const int v = in.key[min(i + warp, Routes - 1)];
    const int place = __popc(__ballot_sync(~0u, k < v)) + __popc(__ballot_sync(~0u, h < v));
    if (!lane) in.sorted[place] = v;
  }
  __syncthreads();
  if (t < 64) {
    const auto begins = [&](int p) { return p < routes && (!p || in.sorted[p - 1] >> 6 != in.sorted[p] >> 6); };
    const unsigned low = __ballot_sync(~0u, begins(lane)), high = __ballot_sync(~0u, begins(lane + 32));
    const uint64_t begin = uint64_t(high) << 32 | low;
    const auto is_multi = [&](int p) {
      if (!(begin >> p & 1)) return false;
      const uint64_t b = begin >> p >> 1;
      return (b ? __ffsll(b) : routes - p) > 1;
    };
    const uint64_t multi = uint64_t(__ballot_sync(~0u, is_multi(lane + 32))) << 32 | __ballot_sync(~0u, is_multi(lane));
    const uint64_t single = begin & ~multi;
    const int n_multi = __popcll(multi);
    Job job{};
    job.jobs = 1 + __popcll(begin);
    if (begin >> t & 1) {
      const uint64_t behind = begin >> t >> 1;
      job.expert = in.sorted[t] >> 6, job.first = t, job.rows = behind ? __ffsll(behind) : routes - t;
#pragma unroll 1
      for (int i = 0; i < job.rows; ++i) {
        const int route = in.sorted[t + i] & 63;
        job.row |= route / Picks << 4 * i, job.pick |= route % Picks << 4 * i;
      }
      const int slot = (multi >> t & 1) ? (1 + __popcll(multi & ((uint64_t(1) << t) - 1)))
                                        : (1 + n_multi + __popcll(single & ((uint64_t(1) << t) - 1)));
      static_cast<Job*>(a.jobs)[slot] = job;
    }
    if (!t) job = {0, Routes, uint8_t(a.rows), 0x76543210u, 0, 1 + __popcll(begin)}, *static_cast<Job*>(a.jobs) = job;
  }
  __syncthreads();
#ifdef HONEYPOT_CREW_EIGHT
  crew_exl3::plan_exl3<Rows>(a, &in);
#endif
}

__global__ void __launch_bounds__(Threads, Crew / 80) moe8(const __grid_constant__ Args a) {
  __shared__ Hall hall;
  Before& before = *reinterpret_cast<Before*>(&hall.parts);
  const int t = threadIdx.x, lane = t & 31;
  unsigned* const work = static_cast<unsigned*>(a.work);
  int task = blockIdx.x;
  unsigned next = 0;
  const auto take = [&] {
    if (!t) next = Crew + atomicAdd(work, 1u);
  };
  const auto turn = [&](int count) {
    __syncthreads();
    if (!t) {
      if (count) add_after(work + count);
      hall.task = next;
    }
    __syncthreads();
    task = hall.task;
  };
  half2* const middle = static_cast<half2*>(a.middle);

  take();
  score(a, before.sums, task);
  if (!t) hall.jobs[0] = {0, Routes, uint8_t(a.rows), 0x76543210u, 0, 0};
  turn(Scores);

  bool planned = false;
  int shdn = 0, ups = 0, all = 0;
  for (;;) {
    const bool routed = task >= Chosen;
    if (routed && !planned) {
      if (!t) until_pause(work + Plan, 1, a.status, Fault);
      __syncthreads();
      if (t <= Routes) hall.jobs[t] = at<Job>(a.jobs)[t];
#ifdef HONEYPOT_CREW_EIGHT
      if (!t) {
        const crew_exl3::HeaderOf<Rows>* const hdr = crew_exl3::room_of<Rows>(a).hdr;
        hall.exl_jobs = hdr->jobs;
        hall.exl_ups = hdr->up_tasks;
      }
#endif
      __syncthreads();
      const int jobs = hall.jobs[0].jobs - 1;
#ifdef HONEYPOT_CREW_EIGHT
      const int ej = hall.exl_jobs, eu = hall.exl_ups;
      ups = Chosen + ej * crew_exl3::PrePerJob + jobs * Ups + eu;
      shdn = ups;
      all = shdn + Downs + jobs * Downs + ej * crew_exl3::DownsPerJob;
      planned = true;
#else
      shdn = Chosen + jobs * Ups, ups = shdn + Downs, all = ups + jobs * Downs, planned = true;
#endif
    }
    if (routed && task >= all) break;
    take();
#ifdef HONEYPOT_CREW_EIGHT
    int crew_k = 0;
    bool crew_up = false, crew_shdn = false;
    if (routed) {
      const crew_exl3::RoomOf<Rows> room = crew_exl3::room_of<Rows>(a);
      const int ej = hall.exl_jobs, eu = hall.exl_ups;
      const int up_base = Chosen + ej * crew_exl3::PrePerJob;
      const int nat_up_base = up_base + eu;
      const int down_base = shdn + Downs;
      const int nat_down_base = down_base + ej * crew_exl3::DownsPerJob;
      int exl_kind = 0, exl_job = 0, exl_m = 0;
      if (task < up_base) {
        const int p = task - Chosen;
        exl_kind = 1, exl_job = p / crew_exl3::PrePerJob, exl_m = p % crew_exl3::PrePerJob;
      } else if (task < nat_up_base) {
        exl_kind = 3;
        crew_exl3::find_up_job(room.hdr->up_off, ej, task - up_base, exl_job, exl_m);
      } else if (task < shdn) {
        crew_up = true, crew_k = task - nat_up_base;
      } else if (task < down_base) {
        crew_shdn = true, crew_k = task - shdn;
      } else if (task < nat_down_base) {
        const int d = task - down_base;
        exl_kind = 4, exl_job = d / crew_exl3::DownsPerJob, exl_m = d % crew_exl3::DownsPerJob;
      } else {
        crew_up = false, crew_k = task - nat_down_base;
      }
      if (exl_kind) {
        if (exl_kind == 1) crew_exl3::run_pre<Rows>(a, room, exl_job, exl_m);
        else crew_exl3::run_product<Rows>(a, room, exl_job, exl_m, exl_kind == 4, *reinterpret_cast<float (*)[2][Rows][128]>(&hall.parts));
        turn(0);
        continue;
      }
    }
#endif
    int count = 0;
#ifdef HONEYPOT_CREW_EIGHT
    const bool is_shdn = crew_shdn;
#else
    const bool is_shdn = routed && task >= shdn && task < ups;
#endif
    if (task < Late) {
      const int row = task - Choices;
      if (row < a.rows) {
        if (!t) until(work + Scores, Crew, a.status, Fault);
        __syncthreads();
        choose_one(a, before.choosing, row);
        if (!t) before.choosing.last = count_up(work + Choice) == unsigned(a.rows - 1);
        __syncthreads();
        const bool last = before.choosing.last;
        if (last) plan(a, before.plan), count = Plan;
      }
    } else if (task == Late) {
      if (t < 32 * Rows) streams::coefficients(at<float>(a.sums), a.half, static_cast<float*>(a.pre), static_cast<float*>(a.mix), a.rows);
#ifdef HONEYPOT_CREW_EIGHT
    } else if (!routed || (!is_shdn && crew_up)) {
      const int k = routed ? crew_k : (task - SharedUps);
#else
    } else if (!routed || (!is_shdn && task < shdn)) {
      const int k = routed ? (task - Chosen) : (task - SharedUps);
#endif
      const int number = routed ? 1 + k / Ups : 0, tile = k % Ups;
      const Job job = hall.jobs[number];
      Halves sum{};
      if (routed) sum.lower = routed_up(a, job, tile);
      else sum = shared_up(a, tile);
      const int warp = t / 32, row = t / 16, pair = t % 16;
      float2 v{};
#pragma unroll 1
      for (int half = 0; half < (routed ? 1 : 2); ++half) {
        if (half) __syncthreads();
        hall.parts.put(half ? Warps - 1 - warp : warp, sum.lower, job.rows);
        sum.lower = sum.upper;
        __syncthreads();
        if (row >= job.rows) continue;
        const float2 q = hall.parts.sum(row, pair);
        v = half ? make_float2(v.x + q.x, v.y + q.y) : q;
      }
      if (row < job.rows) store_once(middle + (job.first + row) * Middle + tile * 16 + pair, v);
      count = Ups0 + number;
    } else {
      const bool do_routed = !is_shdn;
#ifdef HONEYPOT_CREW_EIGHT
      const int k = crew_k;
#else
      const int k = do_routed ? (task - ups) : (task - shdn);
#endif
      const int number = do_routed ? 1 + k / Downs : 0, tile = k % Downs * Warps + t / 32;
      if (!t) until(work + Ups0 + number, Ups, a.status, Fault);
      __syncthreads();
      const Job job = hall.jobs[number];
      Inputs inputs;
      inputs.ask(middle + job.first * Middle, job.rows);
      RoutedDown chosen{};
      SharedDown shared{};
      if (do_routed) chosen.ask(a, job.expert, tile);
      else shared.ask(a, tile);
      inputs.put(hall.in, job.rows);
      __syncthreads();
      const uint4* in = reinterpret_cast<const uint4*>(hall.in[min(line_of(lane), job.rows - 1)]);
      const Tile sum = do_routed ? chosen.sum(in) : shared.sum(in);
      const float2 v[4] = {{sum.v0, sum.v1}, {sum.v2, sum.v3}, {sum.v4, sum.v5}, {sum.v6, sum.v7}};
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int row = (lane & 1) + 2 * (i & 1) + (lane >> 4) * 4, pair = (lane & 12) + (lane & 2) / 2 + (i >> 1) * 2;
        half2* const to = do_routed ? static_cast<half2*>(a.routes) + job.route_of(row) * (Hidden / 2) : static_cast<half2*>(a.shared) + row * (Hidden / 2);
        if (row < job.rows) store_once(to + tile * 16 + pair, v[i]);
      }
    }
    turn(count);
  }
  if (!t && count_up(work + Through) == Crew - 1) {
#pragma unroll 1
    for (int i = 0; i < Counts; ++i) work[i] = 0;
  }
}

#ifdef HONEYPOT_CREW_EIGHT
honeypot::Kernels crew_eight_brought(moe8);
}  // namespace

int32_t experts_crew_eight(const experts_crew_eight_t* d, void* queue) { return honeypot::launch_together(__func__, moe8, Crew, Threads, *d, queue); }
#else
__global__ void __launch_bounds__(32 * Rows) balance8(experts_eight_balance_t a) {
  streams::coefficients(at<float>(a.sums), a.half, static_cast<float*>(a.pre), static_cast<float*>(a.mix), a.rows);
}

honeypot::Kernels brought(moe8, balance8);
}  // namespace

int32_t experts_eight_moe(const experts_eight_moe_t* d, void* queue) { return honeypot::launch_together(__func__, moe8, Crew, Threads, *d, queue); }
int32_t experts_eight_balance(const experts_eight_balance_t* d, void* queue) { return honeypot::launch(__func__, balance8, 1, 32 * Rows, *d, queue); }
#endif
