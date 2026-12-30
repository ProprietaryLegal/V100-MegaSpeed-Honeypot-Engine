// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// The second half of a DeepSeek layer for a round of up to six rows, in one launch: the router, the choice of six experts a row, the plan,
// who has which rows, then the chosen experts and the shared one, gate and up, the activation, the third matrix, not yet weighted; and
// beside them the coefficients of the exchange before it.
//
// From PLI Labs' twelve-card build e1bc3acc3a2a355b: v41unit6/choose6.cu for the router and the choice, with the same instructions for the
// exponential, the root and the division; v41astra/routing.cu (`build`), v41slimx/slim_experts.cu (`slim_up`) and v41act6/act6.cu, the last
// two adapted there from the grouped SM70 MoE and QPN code in vLLM, derived from dnv2003/v100-skinny (MIT, see NOTICE); for the shared
// expert v41lean6/lean6.cu and v41downq/{downq.cu,codes.cuh}, after sm70_turbomind/ops/gguf_dp4a_sm70.cu in PLI Labs engine 4784adc3. The
// same sums in the same order, so the same bytes. Changed: one launch instead of seven, fewer rows than six, an expert lies at its own
// number, a scale becomes a half in one step, so that no expert needs a factor of its own.
//
// Why one launch: alone the router reads 3.9 MB and then nothing until the experts are chosen and planned, some ten microseconds in every
// layer, and each launch begins with nothing on its way and ends with few blocks. Here 160 blocks of 256 threads stay on the card, two on
// each processor, and the shared expert, which every row has, is under way while the choice is made. They take tasks in this order:
//   0..159    scores: twelve experts over a fifth of the places
//   160..195  the shared expert's gate and up, a tile each
//   196..198  the choice for two rows each, when all scores are there; the last of the three makes the plan
//   199       the exchange's coefficients
//   200..219  the shared expert's third matrix, eight tiles each, when its gate and up are there
//   220..     the chosen experts' gates and ups, when the plan is there, then their third matrices, each when its gate and up are there
// A block takes the next number when it begins with the one before, and a task waits only for lower numbers: so nobody waits for ever.
//
// All weights are read once a round. `ld.global.cs` makes their lines the first to leave the second cache, so that the round's
// programs stay there. A line of the first cache is needed for each read on its way, and shared memory takes that room: so there is
// little of it here.
#include "../common/balance.cuh"
#include "../common/count.cuh"
#include "../common/door.hpp"
#include "../common/five.cuh"
#include "../common/tensor.cuh"
#include "../common/warp.cuh"
#include "../include/experts_doors.h"

#include "placed.cuh"
#ifdef HONEYPOT_KEEP_SIX
#include "host.cuh"
#endif
#include <climits>
#include <type_traits>

namespace {
using namespace honeypot;
constexpr int Rows = 6, Picks = 6, Routes = Rows * Picks, Experts = 384;
constexpr int Hidden = 5120, Middle = 576, Panel = 32;
constexpr int Crew = 160, Threads = 256, Warps = Threads / 32;
constexpr int Ups = 2 * Middle / Panel, Downs = Hidden / Panel / Warps;  // an expert's tasks: 36 of a tile each, 20 of eight tiles

template <class T>
__device__ __forceinline__ const T* at(const void* p) {
  return static_cast<const T*>(p);
}

// What there is to do for an expert. The first job is the shared one's, which has every row.
struct alignas(16) Job {
  int16_t expert;
  uint8_t first, rows;  // where its rows begin in `middle`, and how many they are
  uint32_t row, pick;   // four bits for each of them: which row of the round it is, and that row's which choice the expert was
  int32_t jobs;         // how many the round has
  __device__ __forceinline__ int row_of(int i) const { return row >> 4 * min(i, rows - 1) & 15; }
  __device__ __forceinline__ int route_of(int i) const { return (row >> 4 * i & 15) * Picks + (pick >> 4 * i & 15); }
};
static_assert(sizeof(Job) == 16);

// The eight warps' parts of a tile, two columns in a number. Neighbouring rows turn their columns by four, so that the threads that
// read them together ask eight banks and not four.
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
  // All of them, added in their order.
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

// A block's shared memory: what its warps give each other, and the jobs.
struct Hall {
  union {
    alignas(16) half2 in[Rows][Middle / 2];
    Parts parts;
  };
  Job jobs[1 + Routes];
  int task;
};

__device__ __forceinline__ void store_once(void* to, float2 v) { __stcs(static_cast<unsigned*>(to), as_bits(__floats2half2_rn(v.x, v.y))); }

// Eight codes of E2M1 as the high bytes of eight halves, before their scale.
__device__ __forceinline__ void eight(uint32_t codes, uint32_t* out) {
  const uint32_t evens = ((codes << 4) & 0x80808080u) | ((codes << 1) & 0x0e0e0e0eu), odds = (codes & 0x80808080u) | ((codes >> 3) & 0x0e0e0e0eu);
  out[0] = __byte_perm(evens, 0, 0x2404), out[1] = __byte_perm(odds, 0, 0x2404);
  out[2] = __byte_perm(evens, 0, 0x3414), out[3] = __byte_perm(odds, 0, 0x3414);
}

// A scale of E8M0, 2^(b - 127), as a half and for what `eight` gives, which is too small by 2^14. From b = 99 to 128 it is exact, and
// the packer refuses others.
__device__ __forceinline__ half2 scale_of(uint32_t b) {
  const half s = __ushort_as_half(static_cast<unsigned short>((b - 98u) << 10));
  return __halves2half2(s, s);
}

// Sixteen steps of the sum over the width: four times the tensor cores' four.
__device__ __forceinline__ void sixteen(Tile& sum, uint4 a, uint4 b, uint2 codes, half2 scale) {
  uint32_t w[8];
  eight(codes.x, w), eight(codes.y, w + 4);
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

// The thread's own number, read again: what hangs on it is then worked out where it is used and not kept through all tasks, for which there
// are no registers.
__device__ __forceinline__ int self() {
  int t;
  asm volatile("mov.u32 %0, %%tid.x;" : "=r"(t));
  return t;
}

// Which line of a tile's left side a lane feeds.
__device__ __forceinline__ int line_of(int lane) { return (lane & 3) + (lane >> 4) * 4; }

// A warp's part of a tile of a chosen expert's gate and up, one matrix of 1,152 columns: 640 of the 5,120 places.
__device__ __forceinline__ Tile routed_up(const auto& a, const Job& job, int tile) {
  constexpr int Groups = Hidden / 16;
  const int t = self(), lane = t & 31, warp = t >> 5;
  const uint2* codes = at<uint2>(a.up);
  const uint8_t* scales = at<uint8_t>(a.up_scale);
  int expert = job.expert;
  uint8_t* save = nullptr;
  if constexpr (std::is_same_v<decltype(a), const experts_placed_six_t&>) {
    const int id = placed::slot(a, expert);
    if (id >= 0) placed::planes<false>(a, codes, scales), expert = id;
    else save = placed::carry(a, job.first);
  }
#ifdef HONEYPOT_KEEP_SIX
  if constexpr (std::is_same_v<decltype(a), const experts_host_six_t&>) {
    placed::planes<false>(a, codes, scales);
    expert = placed::slot(a, expert);
  }
#endif
  const int n = expert * Ups + tile;
  codes += (n * Groups + warp * 40) * 32 + lane;
  scales += (n * (Groups / 2) + warp * 20) * 32 + lane;
  const uint4* x = at<uint4>(a.hidden) + job.row_of(line_of(lane)) * (Hidden / 8) + warp * 80;
  Tile sum;
  sum.clear();
#pragma unroll 4
  for (int j = 0; j < 20; ++j) {
    const uint8_t scale = __ldcs(scales + j * 32);
    uint2 v[2];
    uint4 in[4];
#pragma unroll
    for (int i = 0; i < 2; ++i) v[i] = __ldcs(codes + j * 64 + i * 32);
    if constexpr (std::is_same_v<decltype(a), const experts_placed_six_t&>) {
      if (save) placed::retain<placed::Gate>(save, tile * Groups + warp * 40 + j * 2, lane, v, scale);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) in[i] = x[4 * j + i];
    const half2 s = scale_of(scale);
#pragma unroll
    for (int i = 0; i < 2; ++i) sixteen(sum, in[2 * i], in[2 * i + 1], v[i], s);
  }
  return sum;
}

// A warp's part of a tile of the shared expert's gate or up, in five bits. Either half of the width has eight chains, and a chain has every
// eighth group of 128 places; the halves are added last. A warp has a chain of the lower half, then one of the upper, the chains of the
// upper from behind: five groups for each warp.
struct Halves {
  Tile lower, upper;
};
__device__ __forceinline__ Halves shared_up(const auto& a, int tile) {
  constexpr int Groups = Hidden / 128, Half = Groups / 2, Own = Groups / Warps;
  const int t = self(), lane = t & 31, warp = t >> 5, second = tile >= Ups / 2;
  const five::Plane plane{at<uint4>(second ? a.codes1 : a.codes0), at<uint4>(second ? a.high1 : a.high0), at<uint4>(second ? a.scale1 : a.scale0)};
  const uint4* x = at<uint4>(a.hidden) + min(line_of(lane), a.rows - 1) * (Hidden / 8);
  const int from = (tile - second * (Ups / 2)) * Groups, lower = warp < 4 ? 3 : 2;
  const auto group_of = [&](int k) { return k < lower ? warp + 8 * k : Half + 7 - warp + 8 * (k - lower); };
  // Half a group is on its way while one is multiplied; whole ones would need more registers than there are.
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

// The 576 inputs of a third matrix's rows, made by its block from what the gates and ups have left. They are asked for before the weights,
// because loads come back in their order, and are ready before the first weights are. Of a row's 288 pairs a thread has its own; the last 32
// have a warp a row, and these come first.
struct Inputs {
  static constexpr int Pairs = Middle / 2, Rest = Pairs - Threads;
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

// A chosen expert's third matrix, a tile for a warp. The order: the steps in eight sums of five, the last with a single step,
// then these one after the other. One text serves all eight. A sum's weights are asked for while the one before it is made.
struct RoutedDown {
  static constexpr int Groups = Middle / 16, Steps = 5;
  const uint2* codes;
  const uint8_t* scales;
#ifdef HONEYPOT_KEEP_SIX
  uint8_t* save;
  int base;
#endif
  struct Five {
    uint2 code[Steps];
    uint32_t scale[Steps / 2 + 1];  // each is two steps', and every other sum begins with the second of the two
  } held[2];
  __device__ __forceinline__ Five asked(int begin) const {
    Five f{};
    const uint2* from = codes + begin * 32;
    const uint8_t* scale = scales + begin / 2 * 32;
    f.code[0] = __ldcs(from), f.scale[0] = __ldcs(scale);
    if (begin + 1 < Groups) {
#pragma unroll
      for (int i = 1; i < Steps; ++i) f.code[i] = __ldcs(from + i * 32);
#pragma unroll
      for (int i = 1; i <= Steps / 2; ++i) f.scale[i] = __ldcs(scale + i * 32);
    }
#ifdef HONEYPOT_KEEP_SIX
    if (save) placed::retain_down(save, base + begin, threadIdx.x & 31, f.code, f.scale, begin + 1 < Groups);
#endif
    return f;
  }
#ifdef HONEYPOT_KEEP_SIX
  __device__ __forceinline__ void ask(const auto& a, int expert, int tile, int first) {
#else
  __device__ __forceinline__ void ask(const auto& a, int expert, int tile) {
#endif
    codes = at<uint2>(a.down);
    scales = at<uint8_t>(a.down_scale);
    if constexpr (std::is_same_v<decltype(a), const experts_placed_six_t&>) {
      const int id = placed::slot(a, expert);
      if (id >= 0) placed::planes<true>(a, codes, scales), expert = id;
#ifdef HONEYPOT_KEEP_SIX
      else save = placed::carry(a, first) + placed::GateBytes, base = tile * Groups;
#endif
    }
#ifdef HONEYPOT_KEEP_SIX
    if constexpr (std::is_same_v<decltype(a), const experts_host_six_t&>) {
      placed::planes<true>(a, codes, scales);
      expert = placed::slot(a, expert);
    }
#endif
    const int lane = threadIdx.x & 31, n = expert * (Hidden / Panel) + tile;
    codes += n * Groups * 32 + lane;
    scales += n * (Groups / 2) * 32 + lane;
    held[0] = asked(0), held[1] = asked(Steps);
  }
  __device__ __forceinline__ Tile sum(const uint4* in) {
    Tile sum;
    sum.clear();
#pragma unroll 1
    for (int begin = 0; begin < Groups; begin += Steps) {
      const half2 first = scale_of(held[0].scale[0]), second = scale_of(held[0].scale[1]), third = scale_of(held[0].scale[2]);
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

// Five bits that become FP32 before they are halves: step x 2^130 and offset lie in FP32. Places 6 w to 6 w + 5 are in word w from bit 2
// on, five bits each; places 30 and 31 in the words' lowest two bits. A code at bits 19 to 23 of a float IS the number code x 2^-130 (up to
// 2^-125 floats are evenly spaced), so one fused multiply-add gives code x step + offset, rounded once.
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

// The shared expert's third matrix, a tile for a warp: one chain over the 576 places, three groups of 32 on their way.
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
  __device__ __forceinline__ void ask(const auto& a, int tile) {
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

constexpr unsigned Fault = 21;  // of a wait that does not end

constexpr int Fifths = 5, Set = 128, Sets = Threads / Set, Scored = Experts * Fifths / Crew, Line = Hidden / 8;  // Set: the threads of a fifth of an expert's places
constexpr int Pair = 2, Choosers = Rows / Pair, Thirds = 3, Own = Experts / Thirds / 32;                          // a chooser's rows; a row's warps; a lane's experts
constexpr int SharedUps = Crew, Choices = SharedUps + Ups, Late = Choices + Choosers, SharedDowns = Late + 1, Chosen = SharedDowns + Downs;
constexpr int Ahead = 2;  // so many experts' weights a thread has asked for and not used
static_assert(Scored == 12 && Fifths * Set * 8 == Hidden && Warps >= Pair * Thirds && Warps >= Rows && Chosen == 220);
// The counts in `work`: the next task, the gates and ups of each job that are done, and then:
enum { Ups0 = 1, Scores = 1 + 1 + Routes, Choice, Plan, Through, Counts };
static_assert(Counts <= 64);

// sqrt(softplus(g)) as the router's program makes it.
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

// Six rows of a warp's chains, joined 16 8 4 2 1 apart. Two rows at a time a lane keeps the one that its number names, so that eight
// shuffles do for thirty. Lane 4 (row / 4) + 8 (row / 2 % 2) + 16 (row % 2) has the sum of `row`.
__device__ __forceinline__ float joined(const float (&d)[Rows], int lane) {
  float s[Rows / 2];
#pragma unroll
  for (int k = 0; k < Rows / 2; ++k) {
    const float keep = lane & 16 ? d[2 * k + 1] : d[2 * k], give = lane & 16 ? d[2 * k] : d[2 * k + 1];
    s[k] = __fadd_rn(keep, __shfl_xor_sync(~0u, give, 16));
  }
  const float keep = lane & 8 ? s[1] : s[0], give = lane & 8 ? s[0] : s[1];
  const float low = __fadd_rn(keep, __shfl_xor_sync(~0u, give, 8)), high = __fadd_rn(s[2], __shfl_xor_sync(~0u, s[2], 8));
  float t = __fadd_rn(lane & 4 ? high : low, __shfl_xor_sync(~0u, lane & 4 ? low : high, 4));
  t = __fadd_rn(t, __shfl_xor_sync(~0u, t, 2));
  return __fadd_rn(t, __shfl_xor_sync(~0u, t, 1));
}

struct Found {
  int order, expert;
};
// What a block has in its shared memory while it does one of the steps before the experts.
union Before {
  float sums[Scored][Rows][Set / 32];
  struct {
    float score[Pair][Experts];
    Found list[Pair][Thirds][Picks];  // a warp's best six, the best first
    float best[Pair][Picks];          // a row's
    int expert[Pair][Picks];
    bool last;
  } choosing;
  struct {
    int key[Routes], sorted[Routes];
  } plan;
};
static_assert(sizeof(Before) <= sizeof(Parts));

// A fifth of twelve experts' sums for all rows. A thread has a chain of eight places, and six experts one after the other. It asks for the
// weights of the expert after the next one only when it begins with one: with all of them asked for at once the program's own next lines
// would wait behind 4 MB of weights.
__device__ __forceinline__ void score(const auto& a, float (&sums)[Scored][Rows][Set / 32], int task) {
  constexpr int Per = Scored / Sets, Chain = 8;
  const int t = threadIdx.x, lane = t & 31, set = t / Set, place = t % Set, fifth = task / (Crew / Fifths), first = task % (Crew / Fifths) * Scored;
  const uint4* from = at<uint4>(a.hidden) + fifth * Set + place;
  const uint4* w = at<uint4>(a.router) + (first + set) * Line + fifth * Set + place;
  uint4 v[Rows], b[Ahead];
#pragma unroll
  for (int r = 0; r < Rows; ++r) v[r] = from[min(r, a.rows - 1) * Line];  // a missing row is the last one again
#pragma unroll
  for (int e = 0; e < Ahead; ++e) b[e] = __ldcs(w + e * Sets * Line);
  float value[Rows][Chain];
#pragma unroll
  for (int r = 0; r < Rows; ++r)
#pragma unroll
    for (int i = 0; i < Chain; ++i) value[r][i] = __half2float(reinterpret_cast<const half*>(&v[r])[i]);
  const int row = lane >> 4 | (lane >> 3 & 1) << 1 | (lane >> 2 & 1) << 2;  // the row whose sum this lane ends with; 6 and 7 are 4 and 5 again
  const bool keeps = !(lane & 3) && row < Rows;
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

// The six best of 384 for two rows, and their weights; on a tie the lowest expert. A warp has a third of a row's experts, a lane four.
__device__ __forceinline__ void choose(const auto& a, decltype(Before::choosing)& in, int from) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, row = warp / Thirds, third = warp % Thirds;
  const int first = third * (Experts / Thirds) + lane * Own;
  if (warp < Pair * Thirds) {
    const float4 bias = *reinterpret_cast<const float4*>(at<float>(a.bias) + first);
    float4 part[Fifths];
#pragma unroll
    for (int f = 0; f < Fifths; ++f) part[f] = *reinterpret_cast<const float4*>(at<float>(a.scores) + (f * Rows + from + row) * Experts + first);
    int order[Own], at_[Own];
#pragma unroll
    for (int i = 0; i < Own; ++i) {
      float total = 0.f;
#pragma unroll
      for (int f = 0; f < Fifths; ++f) total = __fadd_rn(total, reinterpret_cast<const float*>(&part[f])[i]);
      const float s = score_of(total);
      const int o = __float_as_int(__fadd_rn(s, reinterpret_cast<const float*>(&bias)[i]));
      order[i] = o >= 0 ? o : o ^ INT_MAX, at_[i] = first + i;
      in.score[row][first + i] = s;
    }
    // A lane's four in line; only neighbours change places, and only for a larger one, so that of two alike the lower stays first.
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
      const int who = __ffs(__ballot_sync(~0u, order[0] == most)) - 1;  // the lowest lane has the lowest experts
      const int expert = __shfl_sync(~0u, at_[0], who);
      if (!lane) in.list[row][third][j] = {most, expert};
      const bool mine = lane == who;
#pragma unroll
      for (int i = 0; i + 1 < Own; ++i) order[i] = mine ? order[i + 1] : order[i], at_[i] = mine ? at_[i + 1] : at_[i];
      order[Own - 1] = mine ? INT_MIN : order[Own - 1];
    }
  }
  __syncthreads();
  // A lane has one of its warp's six; its place in the row is its own place and those in the row's other two lists before it.
  if (warp < Pair * Thirds && lane < Picks) {
    const Found own = in.list[row][third][lane];
    int place = lane;
#pragma unroll
    for (int other = 1; other < Thirds; ++other) {
      const int p = (third + other) % Thirds, tie = p < third;
#pragma unroll
      for (int j = 0; j < Picks; ++j) {
        const int o = in.list[row][p][j].order;
        place += o > own.order || (tie && o == own.order);
      }
    }
    if (place < Picks) in.best[row][place] = in.score[row][own.expert], in.expert[row][place] = own.expert;
  }
  __syncthreads();
  if (warp < Pair * Thirds && !third && lane < Picks) {
    const float* c = in.best[row];
    const float total = __fadd_rn(__fadd_rn(__fadd_rn(c[0], c[4]), c[2]), __fadd_rn(__fadd_rn(c[1], c[5]), c[3]));
    const float mine = c[lane], below = __fadd_rn(total, 1e-20f);
    float part;
    asm("div.full.f32 %0,%1,%2;" : "=f"(part) : "f"(mine), "f"(below));
    if (from + row < a.rows) {
      static_cast<float*>(a.weights)[(from + row) * Picks + lane] = __fmul_rn(part, 1.5f);
      static_cast<int*>(a.ids)[(from + row) * Picks + lane] = in.expert[row][lane];
    }
  }
  __syncthreads();
}

// Who has which rows: a stable sort of the routes by expert. A route's place is the number of smaller keys; those that a short round has
// not got lie behind all others.
__device__ __forceinline__ void plan(const auto& a, decltype(Before::plan)& in) {
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
  int routes = a.rows * Picks;
#ifdef HONEYPOT_KEEP_SIX
  if constexpr (std::is_same_v<decltype(a), const experts_host_six_t&>) {
    int id = t < routes ? static_cast<const volatile int*>(a.ids)[t] : Experts;
    const bool miss = t < routes && host_experts::chosen(a, id);
    if (t < Routes) in.key[t] = ((miss ? Experts : id) << 6) + t;
    const int missing = __syncthreads_count(miss);
    routes -= missing;
    if (!t) static_cast<unsigned*>(a.selected)[Experts] = missing;
    if (missing && a.mail) host_experts::send(a, a.weights, 0, a.rows);
  } else
#endif
  if (t < Routes) in.key[t] = ((t < routes ? static_cast<const volatile int*>(a.ids)[t] : Experts) << 6) + t;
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
      static_cast<Job*>(a.jobs)[1 + __popcll(begin & ((uint64_t(1) << t) - 1))] = job;
    }
    if (!t) job.expert = 0, job.first = Routes, job.rows = a.rows, job.row = 0x543210, job.pick = 0, *static_cast<Job*>(a.jobs) = job;
  }
  __syncthreads();
}

template<class A>
__global__ void __launch_bounds__(Threads, Crew / 80) moe(const __grid_constant__ A a) {
  __shared__ Hall hall;
  Before& before = *reinterpret_cast<Before*>(&hall.parts);
  const int t = threadIdx.x, lane = t & 31;
  unsigned* const work = static_cast<unsigned*>(a.work);
  int task = blockIdx.x;
  unsigned next = 0;
  const auto take = [&] {  // asked for when a task begins, wanted when it is done
    if (!t) next = Crew + atomicAdd(work, 1u);
  };
  const auto turn = [&](int count) {  // count: the one that this task adds to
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
  if (!t) hall.jobs[0] = {0, Routes, uint8_t(a.rows), 0x543210, 0, 0};
  turn(Scores);
  // The shared expert's tasks and the chosen ones' go through the same text: a processor keeps 128 KB of it, and a layer's programs together
  // are not to take more.
  bool planned = false;
  int ups = 0, all = 0;  // where the chosen experts' gates and ups end, and everything; known with the plan
  for (;;) {
    const bool routed = task >= Chosen;
    if (routed && !planned) {
      if (!t) until(work + Plan, 1, a.status, Fault);
      __syncthreads();
      if (t <= Routes) hall.jobs[t] = at<Job>(a.jobs)[t];
      __syncthreads();
      const int jobs = hall.jobs[0].jobs - 1;
      ups = Chosen + jobs * Ups, all = ups + jobs * Downs, planned = true;
    }
    if (routed && task >= all) break;
    take();
    int count = 0;
    if (routed ? task < ups : task < Choices) {
      const int k = task - (routed ? Chosen : SharedUps), number = routed ? 1 + k / Ups : 0, tile = k % Ups;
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
    } else if (task < Late) {
      if (!t) until(work + Scores, Crew, a.status, Fault);
      __syncthreads();
      choose(a, before.choosing, (task - Choices) * Pair);
      if (!t) before.choosing.last = count_up(work + Choice) == Choosers - 1;
      __syncthreads();
      const bool last = before.choosing.last;
      if (last) plan(a, before.plan), count = Plan;
    } else if (task == Late) {
      if (t < 32 * Rows) streams::coefficients(at<float>(a.sums), a.half, static_cast<float*>(a.pre), static_cast<float*>(a.mix), a.rows);
    } else {  // a third matrix, when all its gates and ups are there
      const int k = task - (routed ? ups : SharedDowns), number = routed ? 1 + k / Downs : 0, tile = k % Downs * Warps + t / 32;
      if (!t) until(work + Ups0 + number, Ups, a.status, Fault);
      __syncthreads();
      const Job job = hall.jobs[number];
      Inputs inputs;
      inputs.ask(middle + job.first * Middle, job.rows);
      RoutedDown chosen{};
      SharedDown shared{};
#ifdef HONEYPOT_KEEP_SIX
      if (routed) chosen.ask(a, job.expert, tile, job.first);
#else
      if (routed) chosen.ask(a, job.expert, tile);
#endif
      else shared.ask(a, tile);
      inputs.put(hall.in, job.rows);
      __syncthreads();
      const uint4* in = reinterpret_cast<const uint4*>(hall.in[min(line_of(lane), job.rows - 1)]);
      const Tile sum = routed ? chosen.sum(in) : shared.sum(in);
      const float2 v[4] = {{sum.v0, sum.v1}, {sum.v2, sum.v3}, {sum.v4, sum.v5}, {sum.v6, sum.v7}};
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int row = (lane & 1) + 2 * (i & 1) + (lane >> 4) * 4, pair = (lane & 12) + (lane & 2) / 2 + (i >> 1) * 2;
        half2* const to = routed ? static_cast<half2*>(a.routes) + job.route_of(row) * (Hidden / 2) : static_cast<half2*>(a.shared) + row * (Hidden / 2);
        if (row < job.rows) store_once(to + tile * 16 + pair, v[i]);
      }
    }
    turn(count);
  }
  if (!t && count_up(work + Through) == Crew - 1)  // the last one leaves the counts as they were
#pragma unroll 1
    for (int i = 0; i < Counts; ++i) work[i] = 0;
}

#ifdef HONEYPOT_KEEP_SIX
}  // namespace
#include "placed_six.cuh"
#else
__global__ void __launch_bounds__(32 * Rows) balance(experts_six_balance_t a) {
  streams::coefficients(at<float>(a.sums), a.half, static_cast<float*>(a.pre), static_cast<float*>(a.mix), a.rows);
}

honeypot::Kernels brought(moe<experts_six_moe_t>, balance);
}  // namespace

int32_t experts_six_moe(const experts_six_moe_t* d, void* queue) { return honeypot::launch_together(__func__, moe<experts_six_moe_t>, Crew, Threads, *d, queue); }
int32_t experts_six_balance(const experts_six_balance_t* d, void* queue) { return honeypot::launch(__func__, balance, 1, 32 * Rows, *d, queue); }
#endif
